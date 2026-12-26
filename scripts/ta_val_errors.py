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
import s2long_diag as SD  # noqa: E402
import s3_pool as S3P  # noqa: E402
import ta_eval as TAE  # noqa: E402
import ta_train as TAT  # noqa: E402
from treeground import masks as M  # noqa: E402
from treeground import tree as T  # noqa: E402
from treeground import tree_attn as TA  # noqa: E402
from treeground.identity import manifest_inputs, open_proposals, open_queries, qwen_static  # noqa: E402
from treeground.run import ProtocolError, load_config, require_approved, start_run, write_json  # noqa: E402

# Read-only diagnostic of a pool checkpoint on its own PACO-LVIS VAL pools (development only, nothing is tuned):
# where a wrong pick of a covered object / part query sits in the containment tree relative to the best pool mask.
# The picks are the flat argmax of ta_train.val_success at the checkpoint's layer, so success_if_covered must equal
# the checkpoint's stored val selector success. `chance` is the same breakdown for a uniformly drawn other node.

TREE_RELATIONS = ("ancestor", "descendant", "sibling", "same_subtree", "unrelated")


def lca(tree: T.Tree, a: int, b: int) -> int:
    while a != b:
        if tree.depth[a] >= tree.depth[b]:
            a = int(tree.parent[a])
        else:
            b = int(tree.parent[b])
    return a


def tree_relation(tree: T.Tree, pick: int, best: int) -> tuple[str, int]:
    # masks directly under the root share no object, so two of them are unrelated, not siblings
    c = lca(tree, pick, best)
    hops = int(tree.depth[pick] + tree.depth[best] - 2 * tree.depth[c])
    if c == pick:
        return "ancestor", hops
    if c == best:
        return "descendant", hops
    if c == tree.root:
        return "unrelated", hops
    return ("sibling" if tree.parent[pick] == tree.parent[best] else "same_subtree"), hops


def chance_shares(tree: T.Tree, best: int) -> dict[str, float]:
    others = [v for v in range(tree.n) if v != best]
    rel = pd.Series([tree_relation(tree, v, best)[0] for v in others])
    return {k: float((rel == k).mean()) if len(rel) else 0.0 for k in TREE_RELATIONS}


def pick_row(qid: str, kind: str, image: str, logits: np.ndarray, ious: np.ndarray, tree: T.Tree, rles: list,
             areas: np.ndarray) -> dict:
    a, b = int(np.argmax(logits)), int(np.argmax(ious))
    row = {"qid": qid, "kind": kind, "image": image, "covered": bool(ious[b] >= 0.5),
           "success": bool(ious[a] >= 0.5), "pick_iou": float(ious[a]), "best_iou": float(ious[b]),
           "tree_relation": "correct", "overlap_relation": "correct", "hops": 0}
    if a != b:
        inter = int(M.intersections([rles[a]], [rles[b]])[0, 0])
        rel, hops = tree_relation(tree, a, b)
        row.update(tree_relation=rel, hops=hops,
                   overlap_relation=SD.relation({"i": a, "area": areas[a]}, {"i": b, "area": areas[b]}, inter))
    if row["covered"] and not row["success"]:
        row.update({f"chance_{k}": v for k, v in chance_shares(tree, b).items()})
    return row


def shares(s: pd.Series) -> dict[str, float]:
    return {k: round(float(v), 4) for k, v in s.value_counts(normalize=True).items()}


def breakdown(df: pd.DataFrame) -> dict:
    cov = df[df.covered]
    wrong = cov[~cov.success]
    out = {"queries": int(len(df)), "covered": int(len(cov)), "wrong": int(len(wrong)),
           "success_if_covered": float(cov.success.mean()) if len(cov) else 0.0}
    if len(wrong):
        out.update({"wrong_pick_tree_relation": shares(wrong.tree_relation),
                    "chance_tree_relation": {k: round(float(wrong[f"chance_{k}"].mean()), 4)
                                             for k in TREE_RELATIONS},
                    "wrong_pick_overlap_relation": shares(wrong.overlap_relation),
                    "wrong_pick_tree_hops_median": float(wrong.hops.median())})
    return out


def summarize(df: pd.DataFrame) -> dict:
    return {**breakdown(df), "by_kind": {k: breakdown(g) for k, g in df.groupby("kind")}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    cfg = load_config(args.config)
    c = TAT.stage_cfg(cfg, False)
    if not TAT.is_pool(c["variant"]):
        raise ProtocolError("the val error breakdown needs a pool_* checkpoint")
    rank, world, _ = S2T.dist_env()
    device = TAT.setup_device(cfg)
    require_approved(cfg, TAT.run_deviations(c))
    TA.check_version()
    mrun, manifest, mhash, wl = manifest_inputs(cfg, False)
    static = qwen_static(cfg)
    props = open_proposals(cfg, False, manifest, mhash, capped=True)
    qcfg = TAT.query_cfg(cfg)
    _, queries = open_queries(qcfg, False, mhash, qwen_static(qcfg) if qcfg is not cfg else static)
    model, processor, extra, readout, meta, train_run = TAE.load_trained(cfg, c, device, static, False)
    model.eval()
    readout.eval()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    layer = int(meta["layer"])
    text = S3P.TextInstances(cfg)
    vmetas = TAT.pool_val_meta(cfg, wl, props, queries, device, c["eval_images"], meta["seed"], rank, world, text)
    del text
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    src = TAT.Source(cfg, False, manifest, mhash, processor, extra["sel_id"],
                     set(queries[queries.kind == "text"].label), meta["variant"], meta["seed"])
    rows = []
    for i, m in enumerate(vmetas):
        qs = [q for q in m.queries if q.kind in TAT.SINGLE_KINDS]
        if m.n == 0:
            rows += [{"qid": q.qid, "kind": q.kind, "image": m.key, "covered": False, "success": False,
                      "pick_iou": 0.0, "best_iou": 0.0, "tree_relation": "no_pool", "overlap_relation": "no_pool",
                      "hops": 0} for q in qs]
            continue
        tree, areas = T.from_parents(m.parents), M.areas(m.rles)
        for q, lg in zip(qs, TAT.query_logits(model, readout, src, m, qs, device, c["eval_batch"], [layer])):
            rows.append(pick_row(q.qid, q.kind, m.key, lg[layer][0].numpy(), q.ious, tree, m.rles, areas))
        if rank == 0 and (i + 1) % 20 == 0:
            print(f"[{i + 1}/{len(vmetas)}] images", flush=True)
    rows = [r for part in S2T.gather(rows, world) for r in part]
    if rank == 0:
        run = start_run(f"ta_val_errors_{TAT.stage(cfg)}", cfg, False, {
            "train_run": str(train_run), "manifest_run": str(mrun), "checkpoint": cfg["ta_eval"]["checkpoint"],
            "checkpoint_step": meta["step"], "layer": layer, "variant": meta["variant"], "world_size": world})
        df = pd.DataFrame(rows)
        df.to_csv(run / "rows.csv", index=False)
        res = summarize(df)
        write_json(run / "metrics.json", {
            "label": "dev", "smoke": False, "split": "PACO-LVIS val pools of ta_train (same images, same seed)",
            "stage": TAT.stage(cfg), "variant": meta["variant"], "checkpoint_step": meta["step"], "layer": layer,
            "checkpoint_val_selector_success": meta["val"]["by_layer"][layer]["selector_success"],
            "pick": "flat argmax over the pool (ta_train.val_success)", **res})
        print(json.dumps(res, indent=1))
        print(run)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
