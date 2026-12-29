import math

import numpy as np
import torch
import torch.nn as nn
from pycocotools import mask as mu

from treeground import masks as M

# D53: composed answers over a fixed pool. An answer is (i, op, j): node i alone (stop), i joined with j, or i minus
# j. The IoU of every answer with the target follows from pairwise overlaps (reward_tables); the policy factorises
# as pi1(i) pi2(op | i) pi3(j | i, op), so the expected IoU is an exact sum (values). pi1 is the selector's own
# softmax; pi2 starts at "stop"; pi3 moves from node i by a learned offset and prefers the nodes near the landing
# point. The two geometries share every parameter and differ in the move and the distance alone: flat space, or the
# hyperboloid of curvature -1 (exponential map at i of the transported offset, geodesic distance). Derivation:
# paper/icml/exact_policy_gradient_appendix.tex. The geometry runs in float64.

OPS = ("stop", "join", "sub")
GEOMETRIES = ("flat", "lorentz")
EPS = 1e-12


def iou_table(inter: np.ndarray, area: np.ndarray, g: int) -> np.ndarray:
    return (inter / np.maximum(area + g - inter, 1)).astype(np.float32)


def reward_tables(rles: list, gt: M.Rle) -> dict[str, np.ndarray]:
    # IoU with gt of every node (n,), every join (n, n) and every difference i minus j (n, n), from exact counts
    a, g = M.areas(rles), int(M.areas([gt])[0])
    t = M.intersections(rles, [gt])[:, 0]
    c = M.intersections(rles, rles)
    inside = [mu.merge([M._coco(r), M._coco(gt)], intersect=True) for r in rles]
    d = np.zeros_like(c)
    keep = np.flatnonzero(t > 0)
    if len(keep):
        d[keep] = M.intersections([inside[i] for i in keep], rles)
    return {"stop": iou_table(t, a, g), "join": iou_table(t[:, None] + t[None] - d, a[:, None] + a[None] - c, g),
            "sub": iou_table(t[:, None] - d, a[:, None] - c, g)}


def answer_mask(rles: list, i: int, op: int, j: int) -> np.ndarray:
    m = M.decode(rles[i])
    if OPS[op] == "join":
        return m | M.decode(rles[j])
    if OPS[op] == "sub":
        return m & ~M.decode(rles[j])
    return m


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    union = int((a | b).sum())
    return float((a & b).sum()) / union if union else 0.0


def clip_norm(x: torch.Tensor, r: float) -> torch.Tensor:
    return x * (r / x.norm(dim=-1, keepdim=True).clamp(min=EPS)).clamp(max=1.0)


def flat_distance(v: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    # v (n, d) points, delta (n, k, d) offsets at each point -> (n, k, n) distances from v_i + delta_ik to v_j
    c = v[:, None] + delta
    return ((c[:, :, None] - v[None, None]) ** 2).sum(-1).add(EPS).sqrt()


def lorentz_point(v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # exponential map at the origin of the hyperboloid: time and space components
    r = v.norm(dim=-1, keepdim=True).clamp(min=EPS)
    return torch.cosh(r), torch.sinh(r) * v / r


def lorentz_distance(v: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    # as flat_distance on the hyperboloid: delta is a tangent vector at the origin, parallel-transported to x_i,
    # followed along its geodesic from x_i; distances are geodesic
    x0, xs = lorentz_point(v)
    a = ((xs[:, None] * delta).sum(-1, keepdim=True)) / (1 + x0[:, None])
    u0, us = a * (1 + x0[:, None]), delta + a * xs[:, None]
    norm = delta.norm(dim=-1, keepdim=True).clamp(min=EPS)
    c0 = torch.cosh(norm) * x0[:, None] + torch.sinh(norm) * u0 / norm
    cs = torch.cosh(norm) * xs[:, None] + torch.sinh(norm) * us / norm
    z = c0 * x0[:, 0][None, None] - cs @ xs.T
    return torch.acosh(z.clamp(min=1 + 1e-7))


class AnswerPolicy(nn.Module):
    def __init__(self, d_model: int, geometry: str, dim: int, hidden: int, stop_bias: float, max_radius: float,
                 temp_init: float):
        super().__init__()
        if geometry not in GEOMETRIES:
            raise ValueError(f"unknown geometry {geometry!r}")
        self.geometry, self.dim, self.max_radius = geometry, dim, float(max_radius)
        self.node = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, dim))
        self.pair = nn.Sequential(nn.LayerNorm(2 * d_model), nn.Linear(2 * d_model, hidden), nn.GELU())
        self.op = nn.Linear(hidden, len(OPS))
        self.offset = nn.Linear(hidden, 2 * dim)
        self.log_temp = nn.Parameter(torch.tensor(math.log(temp_init)))
        with torch.no_grad():
            self.op.weight.zero_()
            self.op.bias.copy_(torch.tensor([stop_bias, 0.0, 0.0]))

    def points(self, states: torch.Tensor) -> torch.Tensor:
        return clip_norm(self.node(states.float()).double() / math.sqrt(self.dim), self.max_radius)

    def radius(self, states: torch.Tensor) -> torch.Tensor:
        return self.points(states).norm(dim=-1)

    def forward(self, probe: torch.Tensor, states: torch.Tensor, first: torch.Tensor
                ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # probe (d_model,), states (n, d_model), first (n,) selector logits -> log pi1 (n,), log pi2 (n, 3),
        # log pi3 (n, 2, n) over join and sub with j = i excluded
        n = len(states)
        h = self.pair(torch.cat([probe.float()[None].expand(n, -1), states.float()], -1))
        v = self.points(states)
        delta = clip_norm(self.offset(h).double().view(n, 2, self.dim) / math.sqrt(self.dim), self.max_radius)
        dist = flat_distance(v, delta) if self.geometry == "flat" else lorentz_distance(v, delta)
        z3 = -dist / self.log_temp.exp().clamp(0.01, 10.0)
        z3 = z3.masked_fill(torch.eye(n, dtype=torch.bool, device=z3.device)[:, None], float("-inf"))
        return (first.double().log_softmax(0), self.op(h).double().log_softmax(1), z3.log_softmax(2))


def values(lp1: torch.Tensor, lp2: torch.Tensor, lp3: torch.Tensor, r: dict[str, torch.Tensor]
           ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # Q (n, 3), V (n,) and the expected IoU J of the policy
    p3 = lp3.exp()
    q = torch.stack([r["stop"], (p3[:, 0] * r["join"]).sum(1), (p3[:, 1] * r["sub"]).sum(1)], 1)
    v = (lp2.exp() * q).sum(1)
    return q, v, (lp1.exp() * v).sum()


def sampled_loss(lp1: torch.Tensor, lp2: torch.Tensor, lp3: torch.Tensor, r: dict[str, torch.Tensor], k: int
                 ) -> torch.Tensor:
    # REINFORCE over k sampled answers; baseline: the IoU of the highest-scoring first node
    with torch.no_grad():
        i = torch.multinomial(lp1.exp().float(), k, replacement=True)
        o = torch.multinomial(lp2[i].exp().float(), 1)[:, 0]
        o2 = (o - 1).clamp(min=0)
        j = torch.multinomial(lp3[i, o2].exp().float(), 1)[:, 0]
        pair = torch.stack([r["join"], r["sub"]])[o2, i, j]
        reward = torch.where(o == 0, r["stop"][i], pair) - r["stop"][lp1.argmax()]
    logp = lp1[i] + lp2[i, o] + torch.where(o == 0, torch.zeros_like(reward), lp3[i, o2, j])
    return -(reward * logp).mean()


def greedy(lp1: torch.Tensor, lp2: torch.Tensor, lp3: torch.Tensor) -> tuple[int, int, int]:
    i = int(lp1.argmax())
    o = int(lp2[i].argmax())
    return i, o, (int(lp3[i, o - 1].argmax()) if o else -1)
