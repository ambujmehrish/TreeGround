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
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import s1_cache as S1C  # noqa: E402
import s2_train as S2T  # noqa: E402
import s3_pool as S3P  # noqa: E402
import ta_answer_train as TAA  # noqa: E402
import ta_eval as TAE  # noqa: E402
import ta_train as TAT  # noqa: E402
import v2_train_eval as V2  # noqa: E402
from treeground import episode as EP  # noqa: E402
from treeground import lora as LR  # noqa: E402
from treeground import mllm  # noqa: E402
from treeground import s2 as S2  # noqa: E402
from treeground import tree_attn as TA  # noqa: E402
from treeground.identity import manifest_inputs, open_proposals, open_queries, qwen_static  # noqa: E402
from treeground.run import (ProtocolError, canonical_hash, ensure_deviation_log, load_config,  # noqa: E402
                            require_approved, start_run, write_json)

# D54: sequential selection over the pool, continued from the trained pool checkpoint of the config's ta stage
# (or, for stage B, from a stage A run of this script). ta_episode.stage: A = scores fitted to exact IoU gain /
# lambda at the states the policy visits; B = REINFORCE on the final IoU of the episode; control = the checkpoint
# continued with its own loss alone. Object, part, several-target and no-target queries are trained on the
# episode in place of their selection terms, including those no single pool node covers; chains and text queries
# keep the checkpoint's losses. Checkpoints are chosen on the PACO val subset by the mean IoU of the greedy
# episode (development only).

# D56: stage selector = the same checkpoint, queries and schedule with an independent yes / no per candidate in place
# of the episode; its answer is the union above a threshold tuned on the PACO val subset.

STAGES = ("A", "B", "control", "selector")
EPISODE_STAGES = ("A", "B")
KINDS = TAT.SINGLE_KINDS + ("absent",)
OVERRIDES = ("steps", "warmup_steps", "head_lr", "lora_lr", "soft_lr", "eval_every", "eval_images", "log_every")
TRACE_STEPS = 3
THRESHOLDS = torch.arange(1, 50) * 0.02


def is_region(e: dict) -> bool:
    return e["stage"] in EPISODE_STAGES and e.get("scoring", "point") == "region"


def stage(cfg: dict) -> str:
    e = cfg["ta_episode"]
    suffix = e.get("stage_suffix", "")
    if e["stage"] not in EPISODE_STAGES:
        return f"ta_episode_{e['stage']}{suffix}"
    fit = ("_ce" if e["fit"] == "ce" else "") + ("_region" if is_region(e) else "")
    return f"ta_episode_{e['stage'].lower()}_{e['geometry']}{fit}{'' if e['remove'] else '_addonly'}{suffix}"


def settings(cfg: dict) -> tuple[dict, dict]:
    e = cfg["ta_episode"]
    if e["stage"] not in STAGES:
        raise ProtocolError(f"unknown ta_episode.stage {e['stage']!r}")
    if e["stage"] in EPISODE_STAGES and e["geometry"] not in EP.GEOMETRIES:
        raise ProtocolError(f"unknown ta_episode.geometry {e['geometry']!r}")
    if e["stage"] in EPISODE_STAGES and e["fit"] not in EP.FITS:
        raise ProtocolError(f"unknown ta_episode.fit {e['fit']!r}")
    if e["stage"] in EPISODE_STAGES and e.get("scoring", "point") not in EP.POLICIES:
        raise ProtocolError(f"unknown ta_episode.scoring {e['scoring']!r}")
    if e["stage"] == "B" and not e.get("init_stage"):
        raise ProtocolError("stage B starts from a stage A run: set ta_episode.init_stage")
    c = {**TAT.stage_cfg(cfg, False), **{k: e[k] for k in OVERRIDES}}
    if not TAT.is_pool(c["variant"]):
        raise ProtocolError("the episode needs a pool_* checkpoint")
    return e, c


def deviations(e: dict) -> list[str]:
    if e["stage"] == "selector":
        return ["D54", "D56"]
    return (["D54"] + (["D55"] if e["stage"] in EPISODE_STAGES and e["fit"] == "ce" else [])
            + (["D57"] if is_region(e) else []))


def target_index(cfg: dict, sources: list[str], mhash: str, rank: int, world: int) -> dict[str, list[dict]]:
    # image key -> the object / part / referring queries of the training sources with their target masks (none
    # for a no-target query), from the generator the pool caches were built from
    ident = {"manifest": mhash, "sources": sorted(sources), "targets": "all+absent"}
    path = Path(cfg["cache_root"]) / "full" / "episode_targets" / f"{canonical_hash(ident)[:16]}.pt"
    if rank == 0 and not path.exists():
        index: dict[str, list[dict]] = {}
        for source in sources:
            for key, _, queries, _ in S1C.items(cfg, source, 0, 1):
                rows = [{"qid": qid, "kind": kind, "text": text, "rles": list(gts or [])}
                        for qid, kind, text, gts in queries if kind in ("object", "part", "referring", "absent")]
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
            if e["rles"] and e["qid"] not in have:
                m.queries.append(S2T.query_from_cache({"qid": e["qid"], "kind": e["kind"], "text": e["text"],
                                                       "steps": [], "path": None}))
                added += 1
    return added


def episode_cells(rles: list, gts: list, src: TAT.Source, seq: S2.Seq, image: bool) -> dict:
    # with image, also the map from cells to the image tokens of seq and the positions of those tokens
    if not image:
        return EP.cells(rles, gts)
    grid = mllm.merged_grid(seq.image_grid_thw, src.merge)
    pos = mllm.image_token_positions(seq.input_ids, src.processor.image_token_id)
    if len(pos) != grid[0] * grid[1]:
        raise ProtocolError(f"{len(pos)} image tokens but merged grid {grid}")
    return {**EP.cells(rles, gts, grid), "position": torch.as_tensor(pos)}


class EpisodeBatches(TAT.MicroBatches):
    def __init__(self, entries, items, src, targets: dict[str, list], labelled: bool = False,
                 image: bool = False):
        super().__init__(entries, items, src)
        self.targets, self.labelled, self.image = targets, labelled, image

    def __getitem__(self, j: int) -> dict:
        mb = super().__getitem__(j)
        for s, seq in zip(mb["samples"], mb["seqs"]):
            m = self.items[s["item"]]
            q = m.queries[s["query"]]
            s["cells"], s["targets"] = None, 0
            if s["as_text"] or q.kind not in KINDS or q.qid not in self.targets or m.n < 1:
                continue
            gts = self.targets[q.qid]
            if bool(gts) == m.absent:
                raise ProtocolError(f"{m.key} {q.qid}: {len(gts)} target masks for absent={m.absent}")
            rles = S2T.read_nodes(m.nodes)["rles"]
            if len(gts) == 1:
                TAA.check_target(m.key, q, TAA.M.iou(rles, gts)[:, 0])
            s["cells"], s["targets"] = episode_cells(rles, gts, self.src, seq, self.image), len(gts)
            if self.labelled:
                s["labels"] = EP.pool_labels(rles, gts)
        return mb


def to_device(cell: dict, device: str, out: TA.Output | None = None, b: int = 0, layer: int = 0) -> dict:
    cell = {k: v.to(device) if v.dtype == torch.int64 else v.to(device).float() for k, v in cell.items()}
    if "position" in cell:
        cell["image"] = out.hidden[layer][b, cell["position"]].float()
    return cell


def episode_stats(ep: dict, targets: int) -> dict:
    tr = ep["trace"]
    last = tr[-1]
    out = {"n": 1, "iou": ep["iou"], "length": len(ep["actions"]), "removes": sum(r for _, r in ep["actions"]),
           "early_stop": float(last["stop"] and last["best_gain"] > 0.01),
           "wasted": sum(t["gain"] <= 0 for t in tr if not t["stop"]), "move": ep["move"],
           f"n_t{min(targets, 2)}": 1, f"length_t{min(targets, 2)}": len(ep["actions"])}
    for i, t in enumerate(tr[:TRACE_STEPS]):
        out[f"n_s{i}"], out[f"p_stop_s{i}"] = 1, t["p_stop"]
    return out


def selector_loss(policy, probe, states, cell: dict, labels: torch.Tensor, targets: int
                  ) -> tuple[torch.Tensor, dict]:
    scores = policy(probe, states)
    loss = F.binary_cross_entropy_with_logits(scores, labels.to(scores))
    iou, size = EP.union_ious(scores.detach(), cell, torch.tensor([0.5], device=scores.device))
    return loss, {"n": 1, "iou": float(iou), "length": int(size), f"n_t{min(targets, 2)}": 1,
                  f"length_t{min(targets, 2)}": int(size)}


def episode_loss(policy, readout, out, mb: dict, layer: int, device: str, e: dict) -> tuple[torch.Tensor, dict]:
    losses, stats = [], {}
    for b, s in enumerate(mb["samples"]):
        if s["cells"] is None:
            continue
        if e["stage"] == "selector" and s["labels"] is None:
            stats["unlabelled"] = stats.get("unlabelled", 0.0) + 1
            continue
        probe, states, _ = TAA.policy_inputs(readout, out, mb["seqs"][b], b, s["nodes"], layer, device)
        cell = to_device(s["cells"], device, out, b, layer)
        if e["stage"] == "selector":
            loss, row = selector_loss(policy, probe, states, cell, s["labels"], s["targets"])
        elif e["stage"] == "A":
            loss, ep = EP.stage_a_loss(policy, probe, states, cell, int(e["cap"]), float(e["lam"]),
                                       float(e["expert_mix"]), e["fit"])
            row = episode_stats(ep, s["targets"])
        else:
            loss, ep = EP.stage_b_loss(policy, probe, states, cell, int(e["cap"]), int(e["samples"]))
            row = episode_stats(ep, s["targets"])
        losses.append(loss)
        for k, v in row.items():
            stats[k] = stats.get(k, 0.0) + float(v)
    if not losses:
        return torch.zeros((), device=device), stats
    return torch.stack(losses).mean().float(), stats


STAT_KEYS = (["n", "iou", "length", "removes", "early_stop", "wasted", "move", "unlabelled"]
             + [f"{a}_t{i}" for i in range(3) for a in ("n", "length")]
             + [f"{a}_s{i}" for i in range(TRACE_STEPS) for a in ("n", "p_stop")])


def stat_row(sums: dict) -> dict:
    n = max(sums["n"], 1)
    row = {"episodes": int(sums["n"]), "episode_iou": sums["iou"] / n, "length": sums["length"] / n,
           "removes": sums["removes"] / n, "early_stop": sums["early_stop"] / n,
           "wasted_per_action": sums["wasted"] / max(sums["length"], 1), "move": sums["move"] / n,
           "unlabelled": int(sums["unlabelled"])}
    for i, name in enumerate(("no_target", "one_target", "several_targets")):
        row[f"length_{name}"] = sums[f"length_t{i}"] / max(sums[f"n_t{i}"], 1)
    for i in range(TRACE_STEPS):
        row[f"p_stop_step{i}"] = sums[f"p_stop_s{i}"] / max(sums[f"n_s{i}"], 1)
    return row


def at_best_threshold(rows: list[dict]) -> dict:
    # reduces each query's per-threshold answers to the one at the threshold of largest mean IoU
    k = len(THRESHOLDS)
    means = np.mean([np.broadcast_to(r["iou"], k) for r in rows], axis=0)
    best = int(means.argmax())
    for r in rows:
        r["iou"], r["length"] = (float(np.broadcast_to(r[x], k)[best]) for x in ("iou", "length"))
    return {"threshold": round(float(THRESHOLDS[best]), 2), "mean_iou_by_threshold": means.tolist()}


@torch.no_grad()
def val_episodes(model, readout, policy, src, metas, gts: dict, layer: int, device: str, world: int,
                 batch_size: int, cap: int) -> dict:
    model.eval()
    readout.eval()
    rows = []
    for m in metas:
        qs = [q for q in m.queries if q.kind in TAT.SINGLE_KINDS]
        if m.n == 0:
            rows += [{"qid": q.qid, "kind": q.kind, "iou": 0.0, "first_iou": 0.0, "add_iou": 0.0, "best_iou": 0.0,
                      "same_first": False, "length": 0, "removes": 0} for q in qs]
            continue
        for start in range(0, len(qs), batch_size):
            chunk = qs[start:start + batch_size]
            seqs, nb = src.image_item(m, chunk)
            batch = {k: v.to(device) for k, v in S2.collate(seqs, src.pad_id).items()}
            with S2.autocast(device):
                out = TAT.run_forward(model, readout, batch, [nb] * len(seqs))
            for b, q in enumerate(chunk):
                probe, states, first = TAA.policy_inputs(readout, out, seqs[b], b, nb, layer, device)
                pick = int(first.argmax())
                row = {"qid": q.qid, "kind": q.kind, "add_iou": float(q.ious[pick]), "best_iou": float(q.ious.max())}
                if policy is None:
                    row.update(iou=row["add_iou"], first_iou=row["add_iou"], same_first=True, length=1, removes=0)
                elif isinstance(policy, EP.PoolSelector):
                    scores = policy(probe, states)
                    ious, sizes = EP.union_ious(scores, to_device(EP.cells(m.rles, [gts[q.qid]]), device),
                                                THRESHOLDS.to(device))
                    i = int(scores.argmax())
                    row.update(iou=ious.tolist(), first_iou=float(q.ious[i]), same_first=i == pick,
                               length=sizes.tolist(), removes=0)
                else:
                    cell = episode_cells(m.rles, [gts[q.qid]], src, seqs[b], isinstance(policy, EP.RegionPolicy))
                    ep = EP.rollout(policy, probe, states, to_device(cell, device, out, b, layer), cap, "greedy")
                    i = ep["actions"][0][0] if ep["actions"] else -1
                    row.update(iou=ep["iou"], first_iou=float(q.ious[i]) if i >= 0 else 0.0, same_first=i == pick,
                               length=len(ep["actions"]), removes=sum(r for _, r in ep["actions"]))
                rows.append(row)
    model.train()
    readout.train()
    rows = [r for part in S2T.gather(rows, world) for r in part]
    tuned = at_best_threshold(rows) if isinstance(policy, EP.PoolSelector) else {}
    df = pd.DataFrame(rows)

    def block(g: pd.DataFrame) -> dict:
        return {"queries": int(len(g)), "mean_iou": float(g.iou.mean()), "success@0.5": float((g.iou >= 0.5).mean()),
                "first_mean_iou": float(g.first_iou.mean()), "checkpoint_pick_mean_iou": float(g.add_iou.mean()),
                "best_node_mean_iou": float(g.best_iou.mean()), "same_first_pick": float(g.same_first.mean()),
                "length": float(g.length.mean()), "empty": float((g.length == 0).mean()),
                "episodes_with_remove": float((g.removes > 0).mean()),
                "lengths": {str(k): float(v) for k, v in g.length.value_counts(normalize=True).sort_index().items()}}
    return {**block(df), **tuned, "by_kind": {k: block(g) for k, g in df.groupby("kind")}}


def load_policy_state(cfg: dict, e: dict, policy, model, extra, readout) -> str | None:
    # stage B: the LoRA, heads and policy of the best checkpoint of the latest complete run of init_stage
    if e["stage"] != "B":
        return None
    runs = sorted(p.parent for p in (Path(cfg["runs_root"]) / e["init_stage"]).glob("*/metrics.json"))
    if not runs:
        raise ProtocolError(f"no complete run of {e['init_stage']} to start stage B from")
    state = torch.load(runs[-1] / "best.pt", map_location="cpu", weights_only=False)
    if state.get("policy") is None or state["meta"]["episode"]["geometry"] != e["geometry"] \
            or is_region(state["meta"]["episode"]) != is_region(e):
        raise ProtocolError(f"{runs[-1]} holds no {e['geometry']} episode policy of this scoring")
    LR.load_trainable(model, extra["sel_emb"], readout, state)
    policy.load_state_dict(state["policy"])
    return str(runs[-1])


def calibration_batches(policy, model, readout, loader, layer: int, device: str, n: int) -> list[tuple]:
    out_batches = []
    with torch.no_grad():
        for j, mb in enumerate(loader):
            if j == n:
                break
            batch = {k: v.to(device) for k, v in mb["batch"].items()}
            nodes = [s["nodes"] for s in mb["samples"]] + [None] * (len(mb["seqs"]) - len(mb["samples"]))
            with S2.autocast(device):
                out = TAT.run_forward(model, readout, batch, nodes)
            for b, s in enumerate(mb["samples"]):
                if s["cells"] is not None and s["targets"] > 0:
                    probe, states, _ = TAA.policy_inputs(readout, out, mb["seqs"][b], b, s["nodes"], layer, device)
                    out_batches.append((probe.float().clone(), states.float().clone(),
                                        to_device(s["cells"], device, out, b, layer)))
    if not out_batches:
        raise ProtocolError("no training sample with a target to calibrate the episode policy on")
    return out_batches


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    cfg = load_config(args.config)
    e, c = settings(cfg)
    geometry = e["geometry"] if e["stage"] in EPISODE_STAGES else None
    rank, world, _ = S2T.dist_env()
    device = TAT.setup_device(cfg)
    if rank == 0:
        ensure_deviation_log(cfg)
    if world > 1:
        dist.barrier()
    require_approved(cfg, TAT.run_deviations(c) + deviations(e))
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
    torch.manual_seed(c["seed"])
    policy, stage_a_run = None, None
    if e["stage"] == "selector":
        policy = EP.PoolSelector(readout.head(layer)).to(device)
    elif e["stage"] in EPISODE_STAGES:
        policy = EP.build_policy(e, readout.head(layer), meta["d_model"]).to(device)
        stage_a_run = load_policy_state(cfg, e, policy, model, extra, readout)
    model.train()
    readout.train()
    lora_params = LR.trainable_parameters(model, extra["sel_emb"])
    soft_params = list(readout.soft.parameters()) if readout.soft is not None else []
    head_params = [p for p in readout.parameters() if all(p is not q for q in soft_params)]
    policy_params = list(policy.parameters()) if policy is not None else []
    params = lora_params + head_params + soft_params + policy_params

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
        targets = {t["qid"]: t["rles"] for rows in index.values() for t in rows}
        trained = [len(targets[q.qid]) for m in items for q in m.queries if q.kind in KINDS and q.qid in targets]
        counts.update(episode_queries=len(trained), episode_no_target=sum(n == 0 for n in trained),
                      episode_several_targets=sum(n > 1 for n in trained))
        if not trained:
            raise ProtocolError("no training query has a target for the episode objective")
    counts["trees_built_for_no_target_items"] = TAT.add_missing_trees(items, props, cfg["proposals"]["node_dedup"],
                                                                      device)
    text = S3P.TextInstances(cfg)
    vmetas = TAT.pool_val_meta(cfg, wl, props, queries, device, c["eval_images"], meta["seed"], rank, world, text)
    del text
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gts = TAA.val_targets(cfg, queries, vmetas)
    src = TAT.Source(cfg, False, manifest, mhash, processor, extra["sel_id"], text_labels, c["variant"], c["seed"])
    entries = S2T.plan(items, c, text_labels, world, rank)
    accum = c["batch_images"] // (world * c["micro_batch"])
    batches = EpisodeBatches(entries, items, src, targets, e["stage"] == "selector", is_region(e))
    loader = torch.utils.data.DataLoader(batches, batch_size=None, shuffle=False,
                                         num_workers=c["workers"], collate_fn=lambda x: x,
                                         prefetch_factor=4 if c["workers"] else None)
    calibration = None
    if e["stage"] == "A":
        if rank == 0:
            calibration = EP.calibrate(policy, calibration_batches(policy, model, readout, loader, layer, device,
                                                                   int(e["calibration_batches"])), float(e["lam"]))
            print(f"calibration {calibration}", flush=True)
        if world > 1:
            for p in policy_params:
                dist.broadcast(p.data, 0)
    torch.manual_seed(c["seed"] * 1000 + rank)

    groups = [{"params": head_params, "lr": c["head_lr"], "weight_decay": c["head_weight_decay"]},
              {"params": lora_params, "lr": c["lora_lr"], "weight_decay": c["lora_weight_decay"]}]
    if soft_params:
        groups.append({"params": soft_params, "lr": c["soft_lr"], "weight_decay": 0.0})
    backbone_groups = len(groups)
    if policy_params:
        groups.append({"params": policy_params, "lr": e["policy_lr"], "weight_decay": c["head_weight_decay"]})
    opt = torch.optim.AdamW(groups)
    ramp = V2.lr_lambda(c["warmup_steps"], c["steps"])
    head_only = int(e.get("head_only_steps", 0)) if policy is not None else 0
    sched = torch.optim.lr_scheduler.LambdaLR(opt, [
        (lambda s: 0.0 if s < head_only else ramp(s)) if g < backbone_groups else ramp for g in range(len(groups))])
    run = None
    if rank == 0:
        run = start_run(stage(cfg), cfg, False, {
            "manifest_run": str(mrun), "manifest_sha256": mhash, "queries": str(qdir), "init_run": str(init_run),
            "init_checkpoint": cfg["ta_eval"]["checkpoint"], "init_step": meta["step"], "layer": layer,
            "stage": e["stage"], "stage_a_run": stage_a_run, "geometry": geometry, "world_size": world,
            "accumulation": accum})
    run = Path(S2T.broadcast(str(run) if run else None, world))
    ckpt_meta = {**{k: v for k, v in meta.items() if k not in ("step", "val")}, "init_run": str(init_run),
                 "init_step": meta["step"], "episode": dict(e), "calibration": calibration,
                 "config_hash": canonical_hash({"ta": c, "episode": e})}

    rng = np.random.default_rng([c["seed"], rank])
    it = iter(loader)
    log, evals = [], []
    t0 = time.time()

    def evaluate_and_save(step: int, best: tuple) -> tuple:
        res = val_episodes(model, readout, policy, src, vmetas, gts, layer, device, world, c["eval_batch"],
                           int(e["cap"]))
        if rank == 0:
            evals.append({"step": step, **res})
            print(f"eval step {step}: mean IoU {res['mean_iou']:.4f} success {res['success@0.5']:.4f} first pick "
                  f"{res['first_mean_iou']:.4f} checkpoint pick {res['checkpoint_pick_mean_iou']:.4f} same first "
                  f"{res['same_first_pick']:.3f} length {res['length']:.2f} empty {res['empty']:.3f} "
                  f"with remove {res['episodes_with_remove']:.3f}", flush=True)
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
    for step in range(c["steps"]):
        stats = {k: 0 for k in S2T.STAT_KEYS}
        sums = torch.zeros(3 + len(STAT_KEYS), device=device)
        for _ in range(accum):
            mb = next(it)
            replaced = frozenset(b for b, s in enumerate(mb["samples"]) if s["cells"] is not None)
            l_sel, l_lm, out = TAT.micro_forward(model, extra, readout, mb, items, device, rng, c["gamma"], stats,
                                                 replaced)
            l_ep, ep_stats = torch.zeros((), device=device), {}
            if policy is not None:
                l_ep, ep_stats = episode_loss(policy, readout, out, mb, layer, device, e)
            ((l_sel + l_lm + float(e["episode_weight"]) * l_ep) / accum).backward()
            sums += torch.tensor([float(l_sel), float(l_lm), float(l_ep)]
                                 + [ep_stats.get(k, 0.0) for k in STAT_KEYS], device=device)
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
                   "l_episode": sums[2].item() / micro, **stat_row(dict(zip(STAT_KEYS, sums[3:].tolist()))),
                   "grad_norm": float(grad_norm), "seconds": time.time() - t0, **stats}
            print(f"step {step}/{c['steps']} L_sel {row['l_sel']:.4f} L_ep {row['l_episode']:.4f} IoU "
                  f"{row['episode_iou']:.3f} len {row['length']:.2f} (0/1/2+ targets {row['length_no_target']:.2f}/"
                  f"{row['length_one_target']:.2f}/{row['length_several_targets']:.2f}) p_stop "
                  f"{row['p_stop_step0']:.3f}/{row['p_stop_step1']:.3f}/{row['p_stop_step2']:.3f} early "
                  f"{row['early_stop']:.3f} wasted {row['wasted_per_action']:.3f} removes {row['removes']:.2f} "
                  f"move {row['move']:.3f} {row['seconds']:.0f}s", flush=True)
            log.append(row)
        if (step + 1) % c["eval_every"] == 0 or step + 1 == c["steps"]:
            best = evaluate_and_save(step + 1, best)
    if rank == 0:
        write_json(run / "metrics.json", {
            "label": "dev", "smoke": False, "deviation": deviations(e)[-1], "stage": e["stage"],
            "geometry": geometry,
            "scoring": e.get("scoring", "point") if geometry else None,
            "remove": bool(e["remove"]), "init_run": str(init_run), "init_step": meta["step"],
            "stage_a_run": stage_a_run, "layer": layer, "best_step": best[1], "best_val_mean_iou": best[0],
            "best_checkpoint": "best.pt", "calibration": calibration,
            "selection": "PACO val fixed subset, mean IoU over object and part queries of "
                         + ("the union above the best threshold" if e["stage"] == "selector" else "the greedy episode"),
            "eval_images": c["eval_images"], "eval_curve": evals, "train_curve_tail": log[-20:],
            "training_counts": counts, "training_items": len(items), "world_size": world, "accumulation": accum,
            "settings": dict(e), "deviations": TAT.run_deviations(c) + deviations(e)})
        print(run)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
