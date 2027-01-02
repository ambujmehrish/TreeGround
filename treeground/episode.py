import copy
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from treeground import masks as M

GEOMETRIES = ("flat", "lorentz")
EPS = 1e-6
COVER = 0.5
MIN_REMOVE_SCALE = 0.05


def cells(rles: list, gts: list, grid: tuple[int, int] | None = None) -> dict[str, torch.Tensor]:
    # the image cut by every pool mask and the target: pixels with the same memberships form one cell, so the IoU
    # of any combination of pool masks with the target is exact over cells. masks (n, A) bool, gt (A,) bool,
    # size (A,) share of the image. With grid, the share of every cell's pixels that falls on each image token.
    pool = np.stack([M.decode(r) for r in rles])
    h, w = pool.shape[1:]
    pool = pool.reshape(len(rles), -1).astype(bool)
    gt = np.zeros(pool.shape[1], bool)
    for r in gts:
        gt |= M.decode(r).reshape(-1).astype(bool)
    rows = np.concatenate([pool, gt[None]])
    key = np.random.default_rng(0).random(len(rows)) + 1.0
    sig = key @ rows
    keep = sig > 0
    _, first, inv, count = np.unique(sig[keep], return_index=True, return_inverse=True, return_counts=True)
    rep = rows[:, keep][:, first]
    out = {"masks": torch.from_numpy(rep[:-1]), "gt": torch.from_numpy(rep[-1]),
           "size": torch.from_numpy((count / pool.shape[1]).astype(np.float32))}
    if grid is None:
        return out
    gh, gw = grid
    token = ((np.arange(h) * gh // h)[:, None] * gw + np.arange(w) * gw // w).reshape(-1)
    pair, pixels = np.unique(inv.reshape(-1) * (gh * gw) + token[keep], return_counts=True)
    cell = pair // (gh * gw)
    return {**out, "token_cell": torch.from_numpy(cell), "token": torch.from_numpy(pair % (gh * gw)),
            "token_share": torch.from_numpy((pixels / count[cell]).astype(np.float32))}


def cell_features(cell: dict, tokens: torch.Tensor) -> torch.Tensor:
    # (A, d) mean token feature over the pixels of every cell
    out = tokens.new_zeros(len(cell["size"]), tokens.shape[1])
    return out.index_add(0, cell["token_cell"], tokens[cell["token"]] * cell["token_share"][:, None])


class State:
    def __init__(self, n: int, a: int, device):
        self.added = torch.zeros(a, device=device)
        self.removed = torch.zeros(a, device=device)
        self.used = torch.zeros(n, dtype=torch.bool, device=device)

    def answer(self) -> torch.Tensor:
        return self.added * (1 - self.removed)

    def apply(self, masks: torch.Tensor, i: int, remove: bool) -> None:
        self.used[i] = True
        if remove:
            self.removed = torch.maximum(self.removed, masks[i])
        else:
            self.added = torch.maximum(self.added, masks[i])


def iou(inter: torch.Tensor, area: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    # an empty answer to an empty target scores 1
    union = area + g - inter
    return torch.where(union > EPS, inter / union.clamp(min=EPS), torch.ones_like(union))


@torch.no_grad()
def action_values(masks: torch.Tensor, size: torch.Tensor, gt: torch.Tensor, st: State) -> dict[str, torch.Tensor]:
    # exact IoU gain of adding and of removing every node at this state, and the target-free state features:
    # the share of a node the answer already covers, and the share of the answer inside a node
    ans, wg = st.answer(), size * gt
    free = (1 - st.added) * (1 - st.removed)
    g, ci, ca = wg.sum(), (ans * wg).sum(), (ans * size).sum()
    overlap = masks @ (ans * size)
    cur = iou(ci, ca, g)
    add = iou(masks @ (free * wg) + ci, masks @ (free * size) + ca, g) - cur
    rem = iou(ci - masks @ (ans * wg), ca - overlap, g) - cur
    return {"iou": cur, "add": add, "remove": rem, "add_ok": ~st.used, "remove_ok": ~st.used & (overlap > EPS),
            "covered": overlap / (masks @ size).clamp(min=EPS), "inside": overlap / ca.clamp(min=EPS)}


def pool_labels(rles: list, gts: list) -> torch.Tensor | None:
    # D56, the candidate labels of Objev (arXiv 2612.04416, App. A): a mask is positive when its IoU with a target
    # is at least 0.5; a target no single mask reaches is labelled with its greedy union if that union reaches 0.5.
    # None when a target is covered neither way: the question is dropped from this loss.
    labels = torch.zeros(len(rles), dtype=torch.bool)
    if not gts:
        return labels
    ious = torch.from_numpy(np.asarray(M.iou(rles, gts))).reshape(len(rles), len(gts)) >= COVER
    labels |= ious.any(1)
    for j in torch.nonzero(~ious.any(0)).flatten().tolist():
        cell = {k: v.float() for k, v in cells(rles, [gts[j]]).items()}
        st = State(len(rles), cell["masks"].shape[1], "cpu")
        vals = action_values(cell["masks"], cell["size"], cell["gt"], st)
        while bool(vals["add_ok"].any()):
            gain, i = vals["add"].masked_fill(~vals["add_ok"], -math.inf).max(0)
            if float(gain) <= 0:
                break
            st.apply(cell["masks"], int(i), False)
            vals = action_values(cell["masks"], cell["size"], cell["gt"], st)
        if float(vals["iou"]) < COVER:
            return None
        labels |= st.used
    return labels


def union_ious(scores: torch.Tensor, cell: dict, thresholds: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # IoU and size of the union of the candidates whose probability reaches each threshold
    chosen = torch.sigmoid(scores.float())[None] >= thresholds[:, None]
    answer = (chosen.float() @ cell["masks"] > 0).float()
    wg = cell["size"] * cell["gt"]
    return iou(answer @ wg, answer @ cell["size"], wg.sum()), chosen.sum(1)


class PoolSelector(nn.Module):
    # one independent yes / no per candidate, started from the checkpoint's selection head
    def __init__(self, selector):
        super().__init__()
        self.head = copy.deepcopy(selector)

    def forward(self, probe: torch.Tensor, states: torch.Tensor) -> torch.Tensor:
        h = self.head
        return h.scores(h.queries(probe), h.nodes(states))


def clip_norm(x: torch.Tensor, r: float) -> torch.Tensor:
    return x * (r / x.norm(dim=-1, keepdim=True).clamp(min=EPS)).clamp(max=1.0)


def hyperboloid(v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    r = v.norm(dim=-1, keepdim=True).clamp(min=EPS)
    return torch.cosh(r), torch.sinh(r) * v / r


def distance(geometry: str, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    # u (d,) query point, v (n, d) node points; both are tangent vectors at the origin in the Lorentz arm
    if geometry == "flat":
        return (v - u).pow(2).sum(-1).add(EPS).sqrt()
    u0, us = hyperboloid(u)
    v0, vs = hyperboloid(v)
    return torch.acosh((u0 * v0[:, 0] - vs @ us).clamp(min=1 + 1e-7))


def moved(geometry: str, u: torch.Tensor, delta: torch.Tensor, max_radius: float) -> torch.Tensor:
    # the point reached from u along delta: a sum in the flat arm; in the Lorentz arm delta is transported from
    # the origin to u, followed along its geodesic, and the result is read back as a tangent vector at the origin
    if geometry == "flat":
        return u + delta
    x0, xs = hyperboloid(u)
    a = (xs * delta).sum(-1, keepdim=True) / (1 + x0)
    t0, ts = a * (1 + x0), delta + a * xs
    norm = delta.norm(dim=-1, keepdim=True).clamp(min=EPS)
    y0 = torch.cosh(norm) * x0 + torch.sinh(norm) * t0 / norm
    ys = torch.cosh(norm) * xs + torch.sinh(norm) * ts / norm
    r = torch.acosh(y0.clamp(min=1 + 1e-7))
    return clip_norm(r * ys / ys.norm(dim=-1, keepdim=True).clamp(min=EPS), max_radius)


class EpisodePolicy(nn.Module):
    def __init__(self, selector, d_model: int, geometry: str, hidden: int, max_radius: float, remove: bool):
        super().__init__()
        if geometry not in GEOMETRIES:
            raise ValueError(f"unknown geometry {geometry!r}")
        self.geometry, self.max_radius, self.remove = geometry, float(max_radius), remove
        self.node = copy.deepcopy(selector.g)
        self.want = copy.deepcopy(selector.f)
        self.avoid = copy.deepcopy(selector.f)
        dim = self.node.net[-1].out_features
        self.radius = nn.Linear(d_model, 2)
        self.move = nn.Sequential(nn.Linear(3 * dim + 2, hidden), nn.GELU(), nn.Linear(hidden, 2 * dim))
        for layer in (self.radius, self.move[-1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        self.log_scale = nn.Parameter(torch.zeros(2))
        self.log_temp = nn.Parameter(torch.zeros(()))
        self.state_weight = nn.Parameter(torch.zeros(2))

    def begin(self, probe: torch.Tensor, states: torch.Tensor, cell: dict) -> dict:
        u, w, v = self.points(probe, states)
        return {"start": u, "u": u, "w": w, "v": v, "tau": self.radii(probe)}

    def action_scores(self, ctx: dict, vals: dict, st: State) -> tuple[torch.Tensor, torch.Tensor]:
        return self.scores(ctx["u"], ctx["w"], ctx["v"], ctx["tau"], vals)

    def advance(self, ctx: dict, i: int, remove: bool) -> None:
        ctx["u"], ctx["w"] = self.step(ctx["u"], ctx["w"], ctx["v"][i], remove)

    def set_start(self, tau: float, temp: float) -> None:
        self.radius.bias.copy_(torch.tensor([tau, tau - 3 * temp]))

    def points(self, probe: torch.Tensor, states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        probe, states = probe.float(), states.float()
        q, v = self.log_scale[0].exp(), self.log_scale[1].exp()
        out = [self.want(probe) * q, self.avoid(probe) * q, self.node(states) * v]
        return tuple(clip_norm(x.double(), self.max_radius) for x in out)

    def radii(self, probe: torch.Tensor) -> torch.Tensor:
        return self.radius(probe.float()).double()

    def scores(self, u: torch.Tensor, w: torch.Tensor, v: torch.Tensor, tau: torch.Tensor, vals: dict
               ) -> tuple[torch.Tensor, torch.Tensor]:
        # (2n,) scores of add then remove, and their validity; stop has score 0
        t = self.log_temp.exp()
        add = (tau[0] - distance(self.geometry, u, v)) / t + self.state_weight[0] * vals["covered"]
        rem = (tau[1] - distance(self.geometry, w, v)) / t + self.state_weight[1] * vals["inside"]
        ok = torch.cat([vals["add_ok"], vals["remove_ok"] if self.remove else torch.zeros_like(vals["remove_ok"])])
        return torch.cat([add, rem]), ok

    def step(self, u: torch.Tensor, w: torch.Tensor, node: torch.Tensor, remove: bool
             ) -> tuple[torch.Tensor, torch.Tensor]:
        kind = torch.tensor([0.0, 1.0] if remove else [1.0, 0.0], device=u.device)
        delta = self.move(torch.cat([u, w, node, kind]).float()).double()
        du, dw = delta.chunk(2)
        return moved(self.geometry, u, du, self.max_radius), moved(self.geometry, w, dw, self.max_radius)


def region_mean(masks: torch.Tensor, weight: torch.Tensor, feats: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    area = masks @ weight
    return masks @ (weight[:, None] * feats) / area.clamp(min=EPS)[:, None], area


class RegionPolicy(nn.Module):
    # D57: an edit is scored by the pixels it changes. A node's point is shifted by the image feature of the changed
    # region minus that of the whole mask, and compared with a fixed query point; adds score above and removes below
    # a stop line read from the query and the current answer. On an empty answer the shift and the line are zero.
    def __init__(self, selector, d_model: int, geometry: str, hidden: int, max_radius: float, remove: bool):
        super().__init__()
        if geometry not in GEOMETRIES:
            raise ValueError(f"unknown geometry {geometry!r}")
        self.geometry, self.max_radius, self.remove = geometry, float(max_radius), remove
        self.node = copy.deepcopy(selector.g)
        self.want = copy.deepcopy(selector.f)
        dim = self.node.net[-1].out_features
        self.radius = nn.Linear(d_model, 1)
        self.shift = nn.Linear(d_model, dim, bias=False)
        self.answer = nn.Linear(d_model, dim, bias=False)
        self.line = nn.Sequential(nn.Linear(2 * dim + 1, hidden), nn.GELU(), nn.Linear(hidden, 1))
        for p in (self.radius.weight, self.radius.bias, self.shift.weight, self.line[-1].weight, self.line[-1].bias):
            nn.init.zeros_(p)
        self.log_scale = nn.Parameter(torch.zeros(2))
        self.log_temp = nn.Parameter(torch.zeros(()))
        self.state_weight = nn.Parameter(torch.zeros(2))     # covered share (add), share of the answer cut (remove)
        self.remove_bias = nn.Parameter(torch.zeros(()))
        self.log_remove = nn.Parameter(torch.zeros(()))      # scale of the line minus belonging score of a remove

    def points(self, probe: torch.Tensor, states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        u = clip_norm((self.want(probe.float()) * self.log_scale[0].exp()).double(), self.max_radius)
        v = (self.node(states.float()) * self.log_scale[1].exp()).double()
        return u, u, clip_norm(v, self.max_radius)

    def begin(self, probe: torch.Tensor, states: torch.Tensor, cell: dict) -> dict:
        tokens = F.layer_norm(cell["image"].float(), cell["image"].shape[-1:])
        shift = cell_features(cell, self.shift(tokens))
        u = self.points(probe, states)[0]
        return {"u": u, "start": u, "v": (self.node(states.float()) * self.log_scale[1].exp()).double(),
                "tau": self.radius(probe.float())[0].double(), "masks": cell["masks"], "size": cell["size"],
                "shift": shift, "whole": region_mean(cell["masks"], cell["size"], shift)[0],
                "answer": cell_features(cell, self.answer(tokens))}

    def belongs(self, ctx: dict, weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # score of the pixels of every mask that weight keeps, and their area
        mean, area = region_mean(ctx["masks"], weight, ctx["shift"])
        delta = torch.where((area > EPS)[:, None], mean - ctx["whole"], torch.zeros_like(mean))
        v = clip_norm(ctx["v"] + delta.double(), self.max_radius)
        return (ctx["tau"] - distance(self.geometry, ctx["u"], v)) / self.log_temp.exp(), area

    def stop_line(self, ctx: dict, answer: torch.Tensor) -> torch.Tensor:
        weight = answer * ctx["size"]
        area = weight.sum()
        if float(area) <= EPS:
            return ctx["tau"].new_zeros(())
        mean = weight @ ctx["answer"] / area
        return self.line(torch.cat([ctx["u"].float(), mean, area[None]]))[0].double()

    def action_scores(self, ctx: dict, vals: dict, st: State) -> tuple[torch.Tensor, torch.Tensor]:
        # an add that changes no pixel is not an action
        line = self.stop_line(ctx, st.answer())
        new, area = self.belongs(ctx, (1 - st.added) * (1 - st.removed) * ctx["size"])
        add = new - line + self.state_weight[0] * vals["covered"]
        cut, _ = self.belongs(ctx, st.answer() * ctx["size"])
        rem = (self.log_remove.exp() * (line - cut) + self.state_weight[1] * vals["inside"] + self.remove_bias)
        ok = torch.cat([vals["add_ok"] & (area > EPS),
                        vals["remove_ok"] if self.remove else torch.zeros_like(vals["remove_ok"])])
        return torch.cat([add, rem]), ok

    def advance(self, ctx: dict, i: int, remove: bool) -> None:
        pass

    def set_start(self, tau: float, temp: float) -> None:
        self.radius.bias.fill_(tau)


POLICIES = {"point": EpisodePolicy, "region": RegionPolicy}


def build_policy(e: dict, selector, d_model: int) -> nn.Module:
    return POLICIES[e.get("scoring", "point")](selector, d_model, e["geometry"], int(e["hidden"]),
                                               float(e["max_radius"]), bool(e["remove"]))


def logits(scores: torch.Tensor, ok: torch.Tensor) -> torch.Tensor:
    return torch.cat([scores.masked_fill(~ok, -math.inf), scores.new_zeros(1)])


def squared_fit(scores: torch.Tensor, gains: torch.Tensor, ok: torch.Tensor, lam: float) -> torch.Tensor:
    err = (scores - gains / lam)[ok]
    return err.pow(2).mean() if len(err) else scores.new_zeros(())


def ce_fit(scores: torch.Tensor, gains: torch.Tensor, ok: torch.Tensor, lam: float) -> torch.Tensor:
    stop = scores.new_zeros(1)
    target = torch.softmax(torch.cat([gains[ok] / lam, stop]), 0)
    return -(target * torch.log_softmax(torch.cat([scores[ok], stop]), 0)).sum()


FITS = {"squared": squared_fit, "ce": ce_fit}


def rollout(policy: nn.Module, probe: torch.Tensor, states: torch.Tensor, cell: dict, cap: int, mode: str,
            lam: float | None = None, expert: float = 0.0, fit_loss: str = "squared") -> dict:
    # one episode. mode "greedy" takes the best-scored action; "mixed" takes it too, except with probability
    # expert the action of largest exact gain (stop if none is positive); "sample" draws among the actions scored
    # above stop, and stop. With lam, the stage A loss is accumulated at each visited state: "squared", the error
    # between every valid action's score and its exact gain / lam; "ce", the cross-entropy between the policy and
    # the target proportional to exp(exact gain / lam), stop at gain 0.
    masks, size, gt = cell["masks"], cell["size"], cell["gt"]
    n = len(masks)
    ctx = policy.begin(probe, states, cell)
    st = State(n, masks.shape[1], masks.device)
    logp, fit, actions, trace = [], [], [], []
    for _ in range(cap + 1):
        vals = action_values(masks, size, gt, st)
        scores, ok = policy.action_scores(ctx, vals, st)
        lg = logits(scores, ok)
        p_stop = float(torch.softmax(lg.detach(), 0)[-1])
        gains = torch.cat([vals["add"], vals["remove"]]).double()
        if lam is not None:
            fit.append(FITS[fit_loss](scores, gains, ok, lam))
        best = float(gains[ok].max()) if bool(ok.any()) else 0.0
        if len(actions) == cap:
            trace.append({"p_stop": p_stop, "best_gain": best, "stop": True, "gain": 0.0})
            break
        if mode == "sample":
            lg = lg.masked_fill(torch.cat([scores.detach() <= 0, scores.new_zeros(1, dtype=torch.bool)]), -math.inf)
            a = int(torch.distributions.Categorical(logits=lg).sample())
        elif mode == "mixed" and float(torch.rand(())) < expert:
            a = int(gains.masked_fill(~ok, -math.inf).argmax()) if best > 0 else 2 * n
        else:
            a = int(lg.argmax())
        logp.append(torch.log_softmax(lg, 0)[a])
        stop = a == 2 * n
        trace.append({"p_stop": p_stop, "best_gain": best, "stop": stop, "gain": 0.0 if stop else float(gains[a])})
        if stop:
            break
        i, remove = a % n, a >= n
        actions.append((i, remove))
        st.apply(masks, i, remove)
        policy.advance(ctx, i, remove)
    final = float(action_values(masks, size, gt, st)["iou"])
    return {"iou": final, "actions": actions, "trace": trace,
            "logp": torch.stack(logp).sum() if logp else scores.new_zeros(()),
            "fit": torch.stack(fit).mean() if fit else None,
            "move": float((ctx["u"] - ctx["start"]).norm().detach())}


def stage_a_loss(policy: nn.Module, probe, states, cell: dict, cap: int, lam: float, expert: float,
                 fit_loss: str) -> tuple[torch.Tensor, dict]:
    ep = rollout(policy, probe, states, cell, cap, "mixed", lam, expert, fit_loss)
    return ep["fit"], ep


def stage_b_loss(policy: nn.Module, probe, states, cell: dict, cap: int, k: int) -> tuple[torch.Tensor, dict]:
    # REINFORCE on the final IoU of the episode, against the greedy episode as baseline
    with torch.no_grad():
        base = rollout(policy, probe, states, cell, cap, "greedy")
    eps = [rollout(policy, probe, states, cell, cap, "sample") for _ in range(k)]
    loss = -torch.stack([(e["iou"] - base["iou"]) * e["logp"] for e in eps]).mean()
    return loss, {**eps[0], "greedy_iou": base["iou"], "sampled_iou": float(np.mean([e["iou"] for e in eps]))}


@torch.no_grad()
def calibrate_second_step(policy: RegionPolicy, batches: list[tuple], lam: float) -> dict:
    # initial weights of the later-step terms, from the exact gains after the best first add of the same samples
    adds, removes = [], []
    for p, s, c in batches:
        st = State(len(s), c["masks"].shape[1], s.device)
        first = action_values(c["masks"], c["size"], c["gt"], st)["add"]
        if float(first.max()) <= 0:
            continue
        st.apply(c["masks"], int(first.argmax()), False)
        vals = action_values(c["masks"], c["size"], c["gt"], st)
        ctx = policy.begin(p, s, c)
        new, area = policy.belongs(ctx, (1 - st.added) * c["size"])
        cut, _ = policy.belongs(ctx, st.answer() * c["size"])
        a, r = vals["add_ok"] & (area > EPS), vals["remove_ok"]
        adds.append(torch.stack([vals["covered"].double(), vals["add"].double() / lam - new], 1)[a])
        removes.append(torch.stack([-cut, vals["inside"].double(), torch.ones_like(cut),
                                    vals["remove"].double() / lam], 1)[r])
    if not adds or not len(torch.cat(adds)) or not len(torch.cat(removes)):
        return {"second_step_samples": 0}
    a, r = torch.cat(adds).cpu(), torch.cat(removes).cpu()
    covered = float((a[:, 0] * a[:, 1]).sum() / a[:, 0].pow(2).sum().clamp(min=EPS))
    scale = max(float(torch.linalg.lstsq(r[:, :3], r[:, 3:], driver="gelsd").solution[0]), MIN_REMOVE_SCALE)
    inside, bias = torch.linalg.lstsq(r[:, 1:3], r[:, 3:] - scale * r[:, :1], driver="gelsd").solution[:, 0].tolist()
    policy.state_weight.copy_(torch.tensor([covered, inside]))
    policy.log_remove.fill_(math.log(scale))
    policy.remove_bias.fill_(bias)
    return {"second_step_samples": len(adds), "covered_weight": covered, "remove_scale": scale,
            "inside_weight": inside, "remove_bias": bias}


def calibrate(policy: nn.Module, batches: list[tuple], lam: float) -> dict:
    # initial scales, temperature and add radius from real training samples: points rescaled to mean length 1,
    # then the least-squares line of exact first-step gain / lam on the query-node distance
    with torch.no_grad():
        policy.log_scale.copy_(-torch.log(torch.stack([
            torch.stack([policy.want(p.float()).norm() for p, _, _ in batches]).mean(),
            torch.cat([policy.node(s.float()).norm(dim=-1) for _, s, _ in batches]).mean()])))
        d, y = [], []
        for p, s, c in batches:
            u, _, v = policy.points(p, s)
            vals = action_values(c["masks"], c["size"], c["gt"], State(len(v), c["masks"].shape[1], v.device))
            d.append(distance(policy.geometry, u, v))
            y.append(vals["add"].double() / lam)
        d, y = torch.cat(d), torch.cat(y)
        slope = ((d - d.mean()) * (y - y.mean())).sum() / (d - d.mean()).pow(2).sum().clamp(min=EPS)
        fitted = bool(slope < -EPS)
        temp = float(-1 / slope) if fitted else float(d.std() * lam)
        tau = float(d.mean() + y.mean() * temp)
        policy.log_temp.fill_(math.log(temp))
        policy.set_start(tau, temp)
        corr = float(torch.corrcoef(torch.stack([d, y]))[0, 1])
    second = calibrate_second_step(policy, batches, lam) if isinstance(policy, RegionPolicy) else {}
    return {**second, "fitted": fitted, "temperature": temp, "add_radius": tau, "distance_gain_correlation": corr,
            "samples": len(batches), "scales": policy.log_scale.exp().tolist()}
