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
import ta_pool_union as TPU  # noqa: E402
import ta_train as TAT  # noqa: E402
from treeground import masks as M  # noqa: E402
from treeground import several as SV  # noqa: E402
from treeground.data import paco  # noqa: E402
from treeground.data.images import load_rgb  # noqa: E402
from treeground.identity import manifest_inputs, open_proposals, open_queries, qwen_static  # noqa: E402
from treeground.run import ProtocolError, assert_real_path, load_config, require_approved, start_run, write_json  # noqa: E402

# Read-only oracle measurement for the sequential selection design (development only; no model is scored, nothing
# is tuned). (1) Counts of several-mask targets (SV.several_targets) in the PACO-LVIS train and val annotations.
# (2) On the val pools of ta_train: the episode that always adds the mask with the largest exact IoU gain and
# stops when no mask has a positive gain, on the object / part queries (against the best single mask and the
# exact best union of two masks and best mask-minus-mask) and on the several-mask targets of a val image subset. The pool of
# an image is built as ta_train builds it: grid nodes plus the top-k SAM 3 text instances of its query phrases,
# with the singular phrases of its several-mask targets added. Two further references per target: the same episode
# with removal (add_remove), and the best union of the cells the pool masks cut the image into (cells), which
# bounds every answer that any combination of pool masks can form.

CAP = 8
TRAP_MARGIN = 0.01


def greedy_gain(masks: torch.Tensor, gt: torch.Tensor, cap: int) -> list[float]:
    # IoU after each add of the episode that adds the mask with the largest IoU gain; ends at the first step
    # where no mask raises the IoU
    out, union, cur, g = [], torch.zeros_like(gt), 0.0, float(gt.sum())
    for _ in range(cap if len(masks) else 0):
        free = 1 - union
        inter = masks @ (free * gt) + (union * gt).sum()
        total = masks @ free + union.sum()
        iou = inter / (total + g - inter).clamp(min=1)
        i = int(iou.argmax())
        if float(iou[i]) <= cur + 1e-6:
            break
        cur, union = float(iou[i]), torch.maximum(union, masks[i])
        out.append(cur)
    return out


def add_remove(masks: torch.Tensor, gt: torch.Tensor, cap: int) -> tuple[list[float], int]:
    # the same episode with removal: the answer is the union of the added masks minus the union of the removed
    # ones, each mask is used once, and a mask can be removed only if it overlaps the answer
    n, g = len(masks), float(gt.sum())
    added, removed = torch.zeros_like(gt), torch.zeros_like(gt)
    used = torch.zeros(n, dtype=torch.bool, device=gt.device)
    out, cur, removes = [], 0.0, 0
    for _ in range(cap if n else 0):
        ans = added * (1 - removed)
        free = (1 - added) * (1 - removed)
        ai = masks @ (free * gt) + (ans * gt).sum()
        aa = masks @ free + ans.sum()
        overlap = masks @ ans
        ri = (ans * gt).sum() - masks @ (ans * gt)
        ra = ans.sum() - overlap
        add = (ai / (aa + g - ai).clamp(min=1)).masked_fill(used, -1.0)
        rem = (ri / (ra + g - ri).clamp(min=1)).masked_fill(used | (overlap <= 0), -1.0)
        best = torch.cat([add, rem])
        k = int(best.argmax())
        if float(best[k]) <= cur + 1e-6:
            break
        cur, i = float(best[k]), k % n
        used[i] = True
        if k < n:
            added = torch.maximum(added, masks[i])
        else:
            removed, removes = torch.maximum(removed, masks[i]), removes + 1
        out.append(cur)
    return out, removes


def cells(masks: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # the image cut by every mask boundary: pixels that belong to exactly the same masks form one cell. Returns the
    # cell index of every pixel that lies in at least one mask (-1 elsewhere) and the cell sizes.
    if not len(masks):
        return torch.full((masks.shape[1],), -1, dtype=torch.long, device=masks.device), masks.new_zeros(0)
    gen = torch.Generator(device="cpu").manual_seed(0)
    key = torch.rand(len(masks), generator=gen, dtype=torch.float64).to(masks.device) + 1.0
    sig = key @ masks.double()
    covered = sig > 0
    _, inv = torch.unique(sig[covered], return_inverse=True)
    cell = torch.full_like(sig, -1, dtype=torch.long)
    cell[covered] = inv
    return cell, torch.bincount(inv).float()


def cell_ceiling(cell: torch.Tensor, sizes: torch.Tensor, gt: torch.Tensor) -> float:
    # the best IoU of any union of cells: cells taken in order of the share of their area on the target
    if not len(sizes):
        return 0.0
    inside = torch.bincount(cell[cell >= 0], weights=gt[cell >= 0].double(), minlength=len(sizes)).float()
    order = (inside / sizes).argsort(descending=True)
    inter, area = inside[order].cumsum(0), sizes[order].cumsum(0)
    return float((inter / (area + float(gt.sum()) - inter).clamp(min=1)).max())


def at(ious: list[float], step: int) -> float:
    return ious[min(step, len(ious)) - 1] if ious else 0.0


def best_pairs(masks: torch.Tensor, gt: torch.Tensor) -> tuple[float, float]:
    # exact best IoU over every union of two masks and over every mask minus another
    if len(masks) < 2:
        return 0.0, 0.0
    g, a, t = float(gt.sum()), masks.sum(1), masks @ gt
    c, d = masks @ masks.T, (masks * gt) @ masks.T
    ji, ja = t[:, None] + t[None] - d, a[:, None] + a[None] - c
    si, sa = t[:, None] - d, a[:, None] - c
    return float((ji / (ja + g - ji).clamp(min=1)).max()), float((si / (sa + g - si).clamp(min=1)).max())


def single_row(qid: str, kind: str, gt: torch.Tensor, pool: torch.Tensor, cell: tuple) -> dict:
    ep = greedy_gain(pool, gt, CAP)
    ar, removes = add_remove(pool, gt, CAP)
    join, sub = best_pairs(pool, gt)
    final = at(ep, CAP)
    return {"qid": qid, "kind": kind, "gt_frac": float(gt.mean()), "single": at(ep, 1), "greedy": final,
            "adds": len(ep), "best_union2": max(join, at(ep, 1)), "best_minus": max(sub, at(ep, 1)),
            "add_remove": at(ar, CAP), "removes": removes, "cells": cell_ceiling(*cell, gt),
            "trap": join > final + TRAP_MARGIN, "minus_better": sub > max(join, final) + TRAP_MARGIN}


def several_row(t: dict, gts: list, pool_rles: list, pool: torch.Tensor, cell: tuple, device: str) -> dict:
    parts = TPU.dense(gts, device)
    gt = parts.max(0).values
    ep = greedy_gain(pool, gt, CAP)
    ar, removes = add_remove(pool, gt, CAP)
    free = greedy_gain(pool, gt, len(pool)) if len(ep) == CAP else ep
    per_mask = M.iou(pool_rles, gts).max(0) if pool_rles else np.zeros(len(gts))
    return {"qid": t["qid"], "kind": t["kind"], "masks": len(gts), "instances": t["instances"],
            "with_target": t["with_target"], "gt_frac": float(gt.mean()), "single": at(ep, 1),
            "greedy": at(ep, CAP), "greedy_uncapped": at(free, len(pool)), "adds": len(free),
            "add_remove": at(ar, CAP), "removes": removes, "cells": cell_ceiling(*cell, gt),
            "masks_covered": float((per_mask >= 0.5).mean()), "all_masks_covered": bool((per_mask >= 0.5).all())}


def count_targets(images: dict) -> dict:
    rows = [t for img in images.values() for t in SV.several_targets(img)]
    df = pd.DataFrame(rows, columns=["qid", "kind", "object", "part", "gt", "instances", "with_target"])
    out = {"images": len(images), "images_with_targets": int(df.qid.str.split("|").str[0].nunique()),
           "skipped_not_exhaustive_names": int(sum(len(img.not_exhaustive) for img in images.values()))}
    for kind, g in df.groupby("kind"):
        n = g["gt"].map(len)
        out[kind] = {"targets": int(len(g)), "masks_median": float(n.median()), "masks_p90": float(n.quantile(0.9)),
                     "masks_max": int(n.max()), "by_masks": {str(k): int(v) for k, v in
                                                             n.clip(upper=9).value_counts().sort_index().items()},
                     "every_instance_has_target": float((g.with_target == g.instances).mean()),
                     "distinct_labels": int((g.object + ":" + g.part.fillna("")).nunique())}
    return out


def summarize_single(df: pd.DataFrame) -> dict:
    def block(g: pd.DataFrame) -> dict:
        return {"queries": int(len(g)),
                **{c: {"success@0.5": float((g[c] >= 0.5).mean()), "mean_iou": float(g[c].mean())}
                   for c in ("single", "greedy", "best_union2", "best_minus", "add_remove", "cells")},
                "episodes_with_a_remove": float((g.removes > 0).mean()),
                "trap_rate": float(g.trap.mean()), "minus_better_rate": float(g.minus_better.mean()),
                "trap_mean_iou_lost": float((g.best_union2 - g.greedy)[g.trap].mean()) if g.trap.any() else 0.0,
                "adds": {str(k): float(v) for k, v in g.adds.value_counts(normalize=True).sort_index().items()}}
    return {**block(df), "by_kind": {k: block(g) for k, g in df.groupby("kind")}}


def summarize_several(df: pd.DataFrame) -> dict:
    def block(g: pd.DataFrame) -> dict:
        return {"targets": int(len(g)),
                **{c: {"success@0.5": float((g[c] >= 0.5).mean()), "mean_iou": float(g[c].mean())}
                   for c in ("single", "greedy", "greedy_uncapped", "add_remove", "cells")},
                "episodes_with_a_remove": float((g.removes > 0).mean()),
                "masks_covered": float(g.masks_covered.mean()), "all_masks_covered": float(g.all_masks_covered.mean()),
                "adds_median": float(g.adds.median()), "adds_over_cap": float((g.adds > CAP).mean())}
    return {**block(df), "by_kind": {k: block(g) for k, g in df.groupby("kind")},
            "by_masks": {str(k): block(g) for k, g in df.groupby(df.masks.clip(upper=6))}}


def several_images(wl: pd.DataFrame, annotated: dict, n_images: int, seed: int, rank: int, world: int) -> list:
    keys = wl[wl.role == "paco_val"].drop_duplicates("image_key").sort_values("image_key")
    keys = keys[[bool(SV.several_targets(annotated[int(k.split(":")[1])])) for k in keys.image_key]]
    pick = np.sort(np.random.default_rng(seed).choice(len(keys), size=min(n_images, len(keys)), replace=False))
    return list(keys.iloc[pick].itertuples())[rank::world]


def target_phrases(t: dict) -> list[str]:
    obj = f"the {paco.display(t['object'])}"
    return [obj] if t["part"] is None else [f"the {paco.display(t['part'])} of {obj}", obj]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    cfg = load_config(args.config)
    c = TAT.stage_cfg(cfg, False)
    if not TAT.is_pool(c["variant"]):
        raise ProtocolError("the episode oracle needs a pool_* config")
    rank, world, _ = S2T.dist_env()
    device = TAT.setup_device(cfg)
    require_approved(cfg, TAT.run_deviations(c))
    mrun, manifest, mhash, wl = manifest_inputs(cfg, False)
    static = qwen_static(cfg)
    capped = open_proposals(cfg, False, manifest, mhash, capped=True)
    qcfg = TAT.query_cfg(cfg)
    _, queries = open_queries(qcfg, False, mhash, qwen_static(qcfg) if qcfg is not cfg else static)
    s = S3P.settings(cfg)
    tau = cfg["proposals"]["node_dedup"]
    text = S3P.TextInstances(cfg)
    val_ids = {int(k.split(":")[1]) for k in wl[wl.role == "paco_val"].image_key}
    annotated = paco.load(cfg["data"]["paco_lvis"], "val", val_ids)
    single_imgs, by_sha = TPU.val_images(cfg, wl, queries, c["eval_images"], c["seed"], rank, world)
    several_imgs = several_images(wl, annotated, c["eval_images"], c["seed"], rank, world)
    several_keys = {r.image_key for r in several_imgs}
    single_keys = {r.image_key for r in single_imgs}
    todo = {r.image_key: r for r in single_imgs + several_imgs}
    single_rows, several_rows = [], []
    for n, (key, r) in enumerate(sorted(todo.items())):
        img = annotated[int(key.split(":")[1])]
        image = load_rgb(assert_real_path(r.path))
        if image.shape[:2] != (img.h, img.w):
            raise ProtocolError(f"{key}: image {image.shape[:2]} differs from the annotation")
        g = by_sha.get(r.sha1)
        targets = SV.several_targets(img) if key in several_keys else []
        own = list(dict.fromkeys(p for t in g.text for p in S3P.phrases(t))) if g is not None else []
        plist = list(dict.fromkeys(own + [p for t in targets for p in target_phrases(t)]))
        nodes = capped.nodes(r.sha1, tau)["rles"]
        gts = paco.gt_rles(img)
        if key in single_keys:
            pool, _ = S3P.augment(nodes, text(image, own, s["instances_per_phrase"]), s["max_instances"],
                                  s["dup_iou"])
            dp = TPU.dense(pool, device)
            cl = cells(dp)
            for q in g[g.kind.isin(TAT.SINGLE_KINDS)].itertuples():
                gt = TPU.dense([gts[json.loads(q.gt)[0]]], device)[0]
                single_rows.append(single_row(q.qid, q.kind, gt, dp, cl))
        if targets:
            pool, _ = S3P.augment(nodes, text(image, plist, s["instances_per_phrase"]), s["max_instances"],
                                  s["dup_iou"])
            dp = TPU.dense(pool, device)
            cl = cells(dp)
            several_rows += [several_row(t, [gts[a] for a in t["gt"]], pool, dp, cl, device) for t in targets]
        if rank == 0 and (n + 1) % 20 == 0:
            print(f"[{n + 1}/{len(todo)}] images", flush=True)
    single_rows = [x for part in S2T.gather(single_rows, world) for x in part]
    several_rows = [x for part in S2T.gather(several_rows, world) for x in part]
    if rank == 0:
        train_ids = {int(k.split(":")[1]) for k in
                     manifest[(manifest.source == "paco_lvis") & (manifest.split == "train")].image_key}
        counts = {"val": count_targets(annotated),
                  "train": count_targets(paco.load(cfg["data"]["paco_lvis"], "train", train_ids))}
        run = start_run("ta_episode_oracle", cfg, False, {
            "manifest_run": str(mrun), "eval_images": c["eval_images"], "seed": c["seed"], "world_size": world,
            "cap": CAP, "pool_settings": {k: s[k] for k in ("instances_per_phrase", "max_instances", "dup_iou")}})
        ds, dv = pd.DataFrame(single_rows), pd.DataFrame(several_rows)
        ds.to_csv(run / "single_rows.csv", index=False)
        dv.to_csv(run / "several_rows.csv", index=False)
        res = {"several_target_counts": counts, "single_target_episode": summarize_single(ds),
               "several_target_episode": summarize_several(dv) if len(dv) else {"targets": 0}}
        write_json(run / "metrics.json", {
            "label": "dev", "smoke": False, "split": "PACO-LVIS val pools of ta_train; counts on train and val",
            "oracle": "target-aware; adds the mask with the largest exact IoU gain until none is positive",
            "cap": CAP, "trap_margin": TRAP_MARGIN, **res})
        print(json.dumps(res, indent=1))
        print(run)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
