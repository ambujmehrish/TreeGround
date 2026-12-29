import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import s1_cache as S1C  # noqa: E402
import s2_train as S2T  # noqa: E402
import s3_pool as S3P  # noqa: E402
import ta_eval as TAE  # noqa: E402
import ta_train as TAT  # noqa: E402
import v2_train_eval as V2  # noqa: E402
from treeground import answer as AN  # noqa: E402
from treeground import lora as LR  # noqa: E402
from treeground import masks as M  # noqa: E402
from treeground import s2 as S2  # noqa: E402
from treeground import tree as T  # noqa: E402
from treeground import tree_attn as TA  # noqa: E402
from treeground.data import paco  # noqa: E402
from treeground.identity import manifest_inputs, open_proposals, open_queries, qwen_static  # noqa: E402
from treeground.run import (ProtocolError, canonical_hash, ensure_deviation_log, load_config,  # noqa: E402
                            require_approved, start_run, write_json)

# D53: composed answers trained on the expected IoU, continued from the trained pool checkpoint of the config's ta
# stage. Arms (ta_answer.arm): exact = the expectation summed over every answer; sampled = REINFORCE on the same
# policy and rewards; control = the checkpoint continued with its own loss alone. ta_answer.geometry (flat |
# lorentz) sets the second-node factor. Object and part queries with one target mask are trained on the answer
# objective in place of their selection terms, including those no single pool node covers (they carry no selection
# target and were left out of the pool caches' query lists); every other sample keeps the checkpoint's losses.
# The answer is read at the checkpoint's layer. Checkpoints are chosen on the PACO val subset by the mean IoU of
# the greedy answer (development only).

ARMS = ("control", "exact", "sampled")
TOL = 1e-4   # float32 reward tables against the float64 IoUs behind the cached targets
OVERRIDES = ("steps", "warmup_steps", "head_lr", "lora_lr", "soft_lr", "eval_every", "eval_images", "log_every")


def stage(cfg: dict) -> str:
    a = cfg["ta_answer"]
    geometry = "" if a["arm"] == "control" else f"_{a['geometry']}"
    return f"ta_answer_{a['arm']}{geometry}{a.get('stage_suffix', '')}"


def settings(cfg: dict) -> tuple[dict, dict]:
    a = cfg["ta_answer"]
    if a["arm"] not in ARMS:
        raise ProtocolError(f"unknown ta_answer.arm {a['arm']!r}")
    if a["arm"] != "control" and a["geometry"] not in AN.GEOMETRIES:
        raise ProtocolError(f"unknown ta_answer.geometry {a['geometry']!r}")
    c = {**TAT.stage_cfg(cfg, False), **{k: a[k] for k in OVERRIDES}}
    if not TAT.is_pool(c["variant"]):
        raise ProtocolError("composed answers need a pool_* checkpoint")
    return a, c


def target_index(cfg: dict, sources: list[str], mhash: str, rank: int, world: int) -> dict[str, list[dict]]:
    # image key -> the object / part / single-target referring queries of the training sources with their target
    # mask, from the same generator the pool caches were built from
    ident = {"manifest": mhash, "sources": sorted(sources)}
    path = Path(cfg["cache_root"]) / "full" / "answer_targets" / f"{canonical_hash(ident)[:16]}.pt"
    if rank == 0 and not path.exists():
        index: dict[str, list[dict]] = {}
        for source in sources:
            for key, _, queries, _ in S1C.items(cfg, source, 0, 1):
                rows = [{"qid": qid, "kind": kind, "text": text, "rle": gts[0]} for qid, kind, text, gts in queries
                        if gts is not None and len(gts) == 1 and kind in ("object", "part", "referring")]
                if rows:
                    index[key] = rows
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".tmp{os.getpid()}")
        torch.save({"identity": ident, "index": index}, tmp)
        tmp.replace(path)
    if world > 1:
        dist.barrier()
    return torch.load(path, map_location="cpu", weights_only=False)["index"]


def add_uncovered(items: list, index: dict[str, list[dict]]) -> int:
    added = 0
    for m in items:
        if m.absent:
            continue
        have = {q.qid for q in m.queries}
        for e in index.get(m.key, []):
            if e["qid"] not in have:
                m.queries.append(S2T.query_from_cache({"qid": e["qid"], "kind": e["kind"], "text": e["text"],
                                                       "steps": [], "path": None}))
                added += 1
    return added


def check_target(key: str, q: S2T.Query, node_iou: np.ndarray) -> None:
    # the target mask must reproduce the cached selection target of its query
    if q.steps and len(q.steps[0].pos):
        p = int(q.steps[0].pos[0])
        if node_iou[p] < 0.5 - TOL or node_iou[p] < node_iou.max() - TOL:
            raise ProtocolError(f"{key} {q.qid}: target mask disagrees with the cached positive node {p}")
    elif len(node_iou) and node_iou.max() >= 0.5 + TOL:
        raise ProtocolError(f"{key} {q.qid}: a query without a cached positive has a node with IoU >= 0.5")


class AnswerBatches(TAT.MicroBatches):
    def __init__(self, entries, items, src, targets: dict[str, M.Rle]):
        super().__init__(entries, items, src)
        self.targets = targets

    def __getitem__(self, j: int) -> dict:
        mb = super().__getitem__(j)
        for s in mb["samples"]:
            m = self.items[s["item"]]
            q = m.queries[s["query"]]
            s["reward"] = None
            if s["as_text"] or q.kind not in TAT.SINGLE_KINDS or q.qid not in self.targets or m.n < 2:
                continue
            r = AN.reward_tables(S2T.read_nodes(m.nodes)["rles"], self.targets[q.qid])
            check_target(m.key, q, r["stop"])
            s["reward"] = {k: torch.from_numpy(v) for k, v in r.items()}
        return mb


def policy_inputs(readout, out: TA.Output, seq: S2.Seq, b: int, nb: TA.Nodes, layer: int, device: str) -> tuple:
    probe = out.hidden[layer][b, seq.sel.to(device)].float()
    states = out.nodes[layer][b].float()
    return probe[0], states, readout.node_logits(layer, probe, states, nb)[0]


def answer_loss(policy, readout, out, mb: dict, layer: int, device: str, arm: str, k: int
                ) -> tuple[torch.Tensor, float, int]:
    losses, expected = [], []
    for b, s in enumerate(mb["samples"]):
        if s["reward"] is None:
            continue
        r = {name: v.to(device).double() for name, v in s["reward"].items()}
        lp = policy(*policy_inputs(readout, out, mb["seqs"][b], b, s["nodes"], layer, device))
        J = AN.values(*lp, r)[2]
        losses.append(-J if arm == "exact" else AN.sampled_loss(*lp, r, k))
        expected.append(float(J.detach()))
    if not losses:
        return torch.zeros((), device=device), 0.0, 0
    return torch.stack(losses).mean().float(), float(np.mean(expected)), len(losses)


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    return float(pd.Series(a).corr(pd.Series(b), method="spearman"))


@torch.no_grad()
def val_answers(model, readout, policy, src, metas, gts: dict, layer: int, device: str, world: int,
                batch_size: int) -> dict:
    model.eval()
    readout.eval()
    rows = []
    for m in metas:
        qs = [q for q in m.queries if q.kind in TAT.SINGLE_KINDS]
        if m.n == 0:
            rows += [{"qid": q.qid, "kind": q.kind, "iou": 0.0, "first_iou": 0.0, "best_iou": 0.0, "op": "stop",
                      "radius_depth": float("nan")} for q in qs]
            continue
        depth = T.from_parents(m.parents).depth[:m.n]
        for start in range(0, len(qs), batch_size):
            chunk = qs[start:start + batch_size]
            seqs, nb = src.image_item(m, chunk)
            batch = {k: v.to(device) for k, v in S2.collate(seqs, src.pad_id).items()}
            with S2.autocast(device):
                out = TAT.run_forward(model, readout, batch, [nb] * len(seqs))
            for b, q in enumerate(chunk):
                probe, states, first = policy_inputs(readout, out, seqs[b], b, nb, layer, device)
                i, o, j, rd = int(first.argmax()), 0, -1, float("nan")
                if policy is not None and m.n > 1:
                    i, o, j = AN.greedy(*policy(probe, states, first))
                    rd = spearman(policy.radius(states).cpu().numpy(), depth)
                iou = float(q.ious[i]) if o == 0 else AN.mask_iou(AN.answer_mask(m.rles, i, o, j),
                                                                    M.decode(gts[q.qid]))
                rows.append({"qid": q.qid, "kind": q.kind, "iou": iou, "first_iou": float(q.ious[i]),
                             "best_iou": float(q.ious.max()), "op": AN.OPS[o], "radius_depth": rd})
    model.train()
    readout.train()
    df = pd.DataFrame([r for part in S2T.gather(rows, world) for r in part])
    cov = df[df.best_iou >= 0.5]
    return {"mean_iou": float(df.iou.mean()), "success@0.5": float((df.iou >= 0.5).mean()),
            "first_mean_iou": float(df.first_iou.mean()), "first_success@0.5": float((df.first_iou >= 0.5).mean()),
            "selector_success": float((cov.first_iou >= 0.5).mean()) if len(cov) else 0.0,
            "ops": {k: float((df.op == k).mean()) for k in AN.OPS},
            "by_kind": {k: {"mean_iou": float(g.iou.mean()), "success@0.5": float((g.iou >= 0.5).mean())}
                        for k, g in df.groupby("kind")},
            "radius_depth_spearman": float(df.radius_depth.mean()) if df.radius_depth.notna().any() else None,
            "queries": int(len(df))}


def val_targets(cfg: dict, queries: pd.DataFrame, metas: list) -> dict[str, M.Rle]:
    annotated = paco.load(cfg["data"]["paco_lvis"], "val", {int(m.key.split(":")[1]) for m in metas})
    single = queries[(queries.split == "val") & queries.kind.isin(TAT.SINGLE_KINDS)]
    ann = {q.qid: json.loads(q.gt)[0] for q in single.itertuples()}
    out = {}
    for m in metas:
        rles = paco.gt_rles(annotated[int(m.key.split(":")[1])])
        out.update({q.qid: rles[ann[q.qid]] for q in m.queries if q.kind in TAT.SINGLE_KINDS})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    cfg = load_config(args.config)
    a, c = settings(cfg)
    rank, world, _ = S2T.dist_env()
    device = TAT.setup_device(cfg)
    if rank == 0:
        ensure_deviation_log(cfg)
    if world > 1:
        dist.barrier()
    require_approved(cfg, TAT.run_deviations(c) + ["D53"])
    TA.check_version()
    mrun, manifest, mhash, wl = manifest_inputs(cfg, False)
    static = qwen_static(cfg)
    props = open_proposals(cfg, False, manifest, mhash, capped=True)
    qcfg = TAT.query_cfg(cfg)
    qdir, queries = open_queries(qcfg, False, mhash, qwen_static(qcfg) if qcfg is not cfg else static)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    model, processor, extra, readout, meta, init_run = TAE.load_trained(cfg, c, device, static, False)
    layer = int(meta["layer"])
    model.train()
    readout.train()
    torch.manual_seed(c["seed"])
    policy = None
    if a["arm"] != "control":
        policy = AN.AnswerPolicy(meta["d_model"], a["geometry"], int(a["dim"]), int(a["hidden"]),
                                 float(a["stop_bias"]), float(a["max_radius"]), float(a["temp_init"])).to(device)
    lora_params = LR.trainable_parameters(model, extra["sel_emb"])
    soft_params = list(readout.soft.parameters()) if readout.soft is not None else []
    head_params = [p for p in readout.parameters() if all(p is not q for q in soft_params)]
    policy_params = list(policy.parameters()) if policy is not None else []
    params = lora_params + head_params + soft_params + policy_params
    if world > 1:
        for p in policy_params:
            dist.broadcast(p.data, 0)
    torch.manual_seed(c["seed"] * 1000 + rank)

    text_labels = set(queries[queries.kind == "text"].label)
    weights = S2T.source_weights(c)
    items, counts = [], {}
    for source in weights:
        metas, pc = TAT.pool_meta(cfg, source, False)
        items += metas
        counts.update(pc)
    targets = {}
    if policy is not None:
        index = target_index(cfg, list(weights), mhash, rank, world)
        counts["uncovered_queries_added"] = add_uncovered(items, index)
        targets = {e["qid"]: e["rle"] for rows in index.values() for e in rows}
        counts["answer_queries"] = sum(q.qid in targets and q.kind in TAT.SINGLE_KINDS
                                       for m in items for q in m.queries)
        if not counts["answer_queries"]:
            raise ProtocolError("no training query has a target mask for the answer objective")
    counts["trees_built_for_no_target_items"] = TAT.add_missing_trees(items, props, cfg["proposals"]["node_dedup"],
                                                                      device)
    text = S3P.TextInstances(cfg)
    vmetas = TAT.pool_val_meta(cfg, wl, props, queries, device, c["eval_images"], meta["seed"], rank, world, text)
    del text
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gts = val_targets(cfg, queries, vmetas)
    src = TAT.Source(cfg, False, manifest, mhash, processor, extra["sel_id"], text_labels, c["variant"], c["seed"])
    entries = S2T.plan(items, c, text_labels, world, rank)
    accum = c["batch_images"] // (world * c["micro_batch"])
    loader = torch.utils.data.DataLoader(AnswerBatches(entries, items, src, targets), batch_size=None, shuffle=False,
                                         num_workers=c["workers"], collate_fn=lambda x: x,
                                         prefetch_factor=4 if c["workers"] else None)
    groups = [{"params": head_params, "lr": c["head_lr"], "weight_decay": c["head_weight_decay"]},
              {"params": lora_params, "lr": c["lora_lr"], "weight_decay": c["lora_weight_decay"]}]
    if soft_params:
        groups.append({"params": soft_params, "lr": c["soft_lr"], "weight_decay": 0.0})
    if policy_params:
        groups.append({"params": policy_params, "lr": a["policy_lr"], "weight_decay": c["head_weight_decay"]})
    opt = torch.optim.AdamW(groups)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, V2.lr_lambda(c["warmup_steps"], c["steps"]))
    run = None
    if rank == 0:
        run = start_run(stage(cfg), cfg, False, {
            "manifest_run": str(mrun), "manifest_sha256": mhash, "queries": str(qdir), "init_run": str(init_run),
            "init_checkpoint": cfg["ta_eval"]["checkpoint"], "init_step": meta["step"], "layer": layer,
            "arm": a["arm"], "geometry": a.get("geometry"), "world_size": world, "accumulation": accum})
    run = Path(S2T.broadcast(str(run) if run else None, world))
    ckpt_meta = {**{k: v for k, v in meta.items() if k not in ("step", "val")}, "init_run": str(init_run),
                 "init_step": meta["step"], "answer": dict(a), "config_hash": canonical_hash({"ta": c, "answer": a})}

    rng = np.random.default_rng([c["seed"], rank])
    it = iter(loader)
    log, evals = [], []
    t0 = time.time()

    def evaluate_and_save(step: int, best: tuple) -> tuple:
        res = val_answers(model, readout, policy, src, vmetas, gts, layer, device, world, c["eval_batch"])
        if rank == 0:
            evals.append({"step": step, **res})
            print(f"eval step {step}: mean IoU {res['mean_iou']:.4f} success {res['success@0.5']:.4f} "
                  f"first-node mean IoU {res['first_mean_iou']:.4f} ops {res['ops']}", flush=True)
            if res["mean_iou"] > best[0]:
                best = (res["mean_iou"], step)
                state = TAT.checkpoint_state(model, extra, readout, {**ckpt_meta, "step": step, "val": res})
                state["policy"] = None if policy is None else {k: v.detach().cpu().clone()
                                                               for k, v in policy.state_dict().items()}
                torch.save(state, run / "best.pt")
            pd.DataFrame(log).to_csv(run / "train_curve.csv", index=False)
            write_json(run / "eval_curve.json", evals)
        return best

    best = evaluate_and_save(0, (-1.0, None))
    stored = meta["val"]["by_layer"][layer]["selector_success"]
    start = evals[0]["selector_success"] if rank == 0 else stored
    if c["eval_images"] == TAT.stage_cfg(cfg, False)["eval_images"] and abs(start - stored) > 0.005:
        raise ProtocolError(f"step-0 selector success {start:.4f} differs from the checkpoint's {stored:.4f}")
    for step in range(c["steps"]):
        stats = {k: 0 for k in S2T.STAT_KEYS}
        sums = torch.zeros(5, device=device)
        for _ in range(accum):
            mb = next(it)
            replaced = frozenset(b for b, s in enumerate(mb["samples"]) if s["reward"] is not None)
            l_sel, l_lm, out = TAT.micro_forward(model, extra, readout, mb, items, device, rng, c["gamma"], stats,
                                                 replaced)
            l_ans, expected, n_ans = torch.zeros((), device=device), 0.0, 0
            if policy is not None:
                l_ans, expected, n_ans = answer_loss(policy, readout, out, mb, layer, device, a["arm"],
                                                     int(a["samples"]))
            ((l_sel + l_lm + float(a["answer_weight"]) * l_ans) / accum).backward()
            sums += torch.tensor([float(l_sel), float(l_lm), float(l_ans), expected * n_ans, n_ans], device=device)
        S2T.sync_grads(params, world)
        grad_norm = torch.nn.utils.clip_grad_norm_(params, c["max_grad_norm"])
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        if world > 1:
            dist.all_reduce(sums)
        if rank == 0 and (step % c["log_every"] == 0 or step == c["steps"] - 1):
            micro = accum * world
            row = {"step": step, "l_sel": sums[0].item() / micro, "l_lm": sums[1].item() / micro,
                   "l_answer": sums[2].item() / micro, "expected_iou": sums[3].item() / max(sums[4].item(), 1),
                   "answer_samples": int(sums[4].item()), "grad_norm": float(grad_norm),
                   "seconds": time.time() - t0, **stats}
            print(f"step {step}/{c['steps']} L_sel {row['l_sel']:.4f} L_LM {row['l_lm']:.4f} "
                  f"L_ans {row['l_answer']:.4f} E[IoU] {row['expected_iou']:.4f} n {row['answer_samples']} "
                  f"{row['seconds']:.0f}s", flush=True)
            log.append(row)
        if (step + 1) % c["eval_every"] == 0 or step + 1 == c["steps"]:
            best = evaluate_and_save(step + 1, best)
    if rank == 0:
        write_json(run / "metrics.json", {
            "label": "dev", "smoke": False, "deviation": "D53", "arm": a["arm"], "geometry": a.get("geometry"),
            "init_run": str(init_run), "init_step": meta["step"], "layer": layer, "best_step": best[1],
            "best_val_mean_iou": best[0], "best_checkpoint": "best.pt",
            "selection": "PACO val fixed subset, mean IoU of the greedy answer over object and part queries",
            "checkpoint_val_selector_success": stored, "eval_images": c["eval_images"], "eval_curve": evals,
            "training_counts": counts, "training_items": len(items), "world_size": world, "accumulation": accum,
            "settings": dict(a), "deviations": TAT.run_deviations(c) + ["D53"]})
        print(run)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
