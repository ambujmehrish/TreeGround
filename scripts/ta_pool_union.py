import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import s2_train as S2T  # noqa: E402
import s3_pool as S3P  # noqa: E402
import ta_train as TAT  # noqa: E402
from treeground import masks as M  # noqa: E402
from treeground import tree as T  # noqa: E402
from treeground.data import paco  # noqa: E402
from treeground.data.images import load_rgb  # noqa: E402
from treeground.identity import manifest_inputs, open_proposals, open_queries, qwen_static  # noqa: E402
from treeground.run import ProtocolError, assert_real_path, load_config, require_approved, start_run, write_json  # noqa: E402

# Read-only oracle measurement on the PACO-LVIS VAL pools of ta_train (development only, no model is scored and
# nothing is tuned): how well the target of an object / part query can be matched by one pool mask, by a union of
# up to three pool masks, by one mask minus one of its tree descendants, and by the same over the uncapped nodes
# (the masks the D4 cap removed). The union is grown greedily from masks mostly inside the target, so it is a lower
# bound on the best union. The pool is ta_train.pool_val_meta's: same images, same seed, same text instances.

STEPS = 3
DIFF_SEEDS = 16
AREA_BINS = [0.0, 0.005, 0.02, 0.08, 0.3, 1.01]
COLUMNS = ("pool_single", "pool_union2", "pool_union3", "pool_diff", "pool_any", "full_single", "full_union3")


def dense(rles: list, device: str) -> torch.Tensor:
    if not rles:
        return torch.zeros(0, 0, device=device)
    return torch.from_numpy(np.stack([M.decode(r) for r in rles])).reshape(len(rles), -1).to(device).float()


def greedy_union(masks: torch.Tensor, gt: torch.Tensor, steps: int) -> list[float]:
    # IoU with gt of the best single mask, then of a union grown greedily from the masks that lie mostly inside gt
    # (a mask with less than half its area on the target adds more wrong pixels than right ones)
    if not len(masks):
        return [0.0] * steps
    g = float(gt.sum())
    inter_g = masks @ gt
    area = masks.sum(1)
    single = float((inter_g / (area + g - inter_g).clamp(min=1)).max())
    inside = masks[inter_g > 0.5 * area]
    union, best, out = torch.zeros_like(gt), 0.0, []
    for _ in range(steps):
        if len(inside):
            free = 1 - union
            inter = inside @ (free * gt) + (union * gt).sum()
            total = inside @ free + union.sum()
            iou = inter / (total + g - inter).clamp(min=1)
            i = int(iou.argmax())
            if float(iou[i]) > best:
                best, union = float(iou[i]), torch.maximum(union, inside[i])
        out.append(max(single, best))
    return out


def best_difference(masks: torch.Tensor, gt: torch.Tensor, tree: T.Tree, seeds: int) -> float:
    # a mask minus one of its strict tree descendants, over the `seeds` masks that overlap the target best
    if not len(masks):
        return 0.0
    g = float(gt.sum())
    inter_g = masks @ gt
    single = inter_g / (masks.sum(1) + g - inter_g).clamp(min=1)
    best = 0.0
    for a in single.argsort(descending=True)[:seeds].tolist():
        d = tree.strict_descendants(a)
        if not len(d):
            continue
        sub = masks[torch.as_tensor(d, device=masks.device)]
        inter = inter_g[a] - sub @ (masks[a] * gt)
        area = masks[a].sum() - sub @ masks[a]
        best = max(best, float((inter / (area + g - inter).clamp(min=1)).max()))
    return best


def query_row(qid: str, kind: str, image: str, gt: torch.Tensor, pool: torch.Tensor, tree: T.Tree | None,
              full: torch.Tensor) -> dict:
    pu = greedy_union(pool, gt, STEPS)
    fu = greedy_union(full, gt, STEPS)
    diff = best_difference(pool, gt, tree, DIFF_SEEDS) if tree is not None else 0.0
    return {"qid": qid, "kind": kind, "image": image, "gt_frac": float(gt.mean()), "n_pool": len(pool),
            "n_full": len(full), "pool_single": pu[0], "pool_union2": pu[1], "pool_union3": pu[2],
            "pool_diff": diff, "pool_any": max(pu[2], diff), "full_single": fu[0], "full_union3": fu[2]}


def table(df: pd.DataFrame) -> dict:
    out = {"queries": int(len(df))}
    for c in COLUMNS:
        out[c] = {"coverage@0.5": float((df[c] >= 0.5).mean()), "mean_iou": float(df[c].mean())}
    return out


def summarize(df: pd.DataFrame) -> dict:
    missed = df[df.pool_single < 0.5]
    bins = pd.cut(df.gt_frac, AREA_BINS)
    return {**table(df),
            "missed_by_single": {"queries": int(len(missed)),
                                 "rescued": {c: float((missed[c] >= 0.5).mean()) if len(missed) else 0.0
                                             for c in COLUMNS if c != "pool_single"}},
            "by_kind": {k: table(g) for k, g in df.groupby("kind")},
            "by_target_size": {str(k): table(g) for k, g in df.groupby(bins, observed=True)}}


def val_images(cfg: dict, wl: pd.DataFrame, queries: pd.DataFrame, n_images: int, seed: int, rank: int,
               world: int) -> tuple[list, dict]:
    # the image subset and query rows of ta_train.pool_val_meta
    qval = queries[(queries.split == "val") & queries.kind.isin(TAT.SINGLE_KINDS)]
    keys = wl[(wl.role == "paco_val") & wl.sha1.isin(set(qval.sha1))].sort_values("image_key")
    pick = np.sort(np.random.default_rng(seed).choice(len(keys), size=min(n_images, len(keys)), replace=False))
    rows = list(keys.iloc[pick].itertuples())[rank::world]
    qall = queries[(queries.split == "val") & queries.kind.isin(TAT.SINGLE_KINDS + ("chain",))]
    return rows, {k: g.sort_values("qid") for k, g in qall.groupby("sha1")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    cfg = load_config(args.config)
    c = TAT.stage_cfg(cfg, False)
    if not TAT.is_pool(c["variant"]):
        raise ProtocolError("the union measurement needs a pool_* config")
    rank, world, _ = S2T.dist_env()
    device = TAT.setup_device(cfg)
    require_approved(cfg, TAT.run_deviations(c))
    mrun, manifest, mhash, wl = manifest_inputs(cfg, False)
    static = qwen_static(cfg)
    capped = open_proposals(cfg, False, manifest, mhash, capped=True)
    uncapped = open_proposals(cfg, False, manifest, mhash, capped=False)
    qcfg = TAT.query_cfg(cfg)
    _, queries = open_queries(qcfg, False, mhash, qwen_static(qcfg) if qcfg is not cfg else static)
    s = S3P.settings(cfg)
    tau = cfg["proposals"]["node_dedup"]
    text = S3P.TextInstances(cfg)
    images, by_sha = val_images(cfg, wl, queries, c["eval_images"], c["seed"], rank, world)
    annotated = paco.load(cfg["data"]["paco_lvis"], "val", {int(r.image_key.split(":")[1]) for r in images})
    rows = []
    for i, r in enumerate(images):
        img = annotated[int(r.image_key.split(":")[1])]
        g = by_sha[r.sha1]
        image = load_rgb(assert_real_path(r.path))
        if image.shape[:2] != (img.h, img.w):
            raise ProtocolError(f"{r.image_key}: image {image.shape[:2]} differs from the annotation")
        inst = text(image, list(dict.fromkeys(p for t in g.text for p in S3P.phrases(t))), s["instances_per_phrase"])
        pool, _ = S3P.augment(capped.nodes(r.sha1, tau)["rles"], inst, s["max_instances"], s["dup_iou"])
        full, _ = S3P.augment(uncapped.nodes(r.sha1, tau)["rles"], inst, s["max_instances"], s["dup_iou"])
        tree = T.build_tree(pool, device) if pool else None
        dp, df = dense(pool, device), dense(full, device)
        gts = paco.gt_rles(img)
        for q in g[g.kind.isin(TAT.SINGLE_KINDS)].itertuples():
            gt = dense([gts[json.loads(q.gt)[0]]], device)[0]
            row = query_row(q.qid, q.kind, r.image_key, gt, dp, tree, df)
            ref = float(M.iou(pool, [gts[json.loads(q.gt)[0]]]).max()) if pool else 0.0
            if abs(row["pool_single"] - ref) > 1e-4:
                raise ProtocolError(f"{q.qid}: dense IoU {row['pool_single']} differs from the RLE IoU {ref}")
            rows.append(row)
        if rank == 0 and (i + 1) % 20 == 0:
            print(f"[{i + 1}/{len(images)}] images", flush=True)
    rows = [x for part in S2T.gather(rows, world) for x in part]
    if rank == 0:
        run = start_run("ta_pool_union", cfg, False, {
            "manifest_run": str(mrun), "eval_images": c["eval_images"], "seed": c["seed"], "world_size": world,
            "pool_settings": {k: s[k] for k in ("instances_per_phrase", "max_instances", "dup_iou")}})
        df = pd.DataFrame(rows)
        df.to_csv(run / "rows.csv", index=False)
        res = summarize(df)
        write_json(run / "metrics.json", {
            "label": "dev", "smoke": False, "split": "PACO-LVIS val pools of ta_train (same images, same seed)",
            "oracle": "target-aware; greedy union (lower bound), one mask minus one tree descendant",
            "steps": STEPS, "diff_seeds": DIFF_SEEDS, "pool_nodes_median": float(df.n_pool.median()),
            "full_nodes_median": float(df.n_full.median()), **res})
        print(json.dumps(res, indent=1))
        print(run)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
