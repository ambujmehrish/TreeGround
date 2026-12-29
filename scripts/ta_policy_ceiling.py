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
import ta_eval as TAE  # noqa: E402
import ta_pool_union as TU  # noqa: E402
import ta_train as TAT  # noqa: E402
from treeground import tree as T  # noqa: E402
from treeground import tree_attn as TA  # noqa: E402
from treeground.data import paco  # noqa: E402
from treeground.identity import manifest_inputs, open_proposals, open_queries, qwen_static  # noqa: E402
from treeground.run import ProtocolError, load_config, require_approved, start_run, write_json  # noqa: E402

# D53, first diagnostic (development only, PACO-LVIS VAL pools of ta_train, nothing is trained or tuned): the
# ceiling of the policy's action space from the checkpoint's own pick. An answer is an anchor node, joined nodes
# and subtracted nodes; the episode starts on the flat argmax pick (ta_train.val_success) and takes up to STEPS
# actions. Every sequence of action types is searched and the best one kept, so the numbers are what a perfect
# policy would reach. `score`: the node an action takes is the checkpoint's highest-scoring candidate (what a
# policy that only chooses the action type can do). `oracle`: the node is the candidate that fits the target best.

STEPS = 3
ACTIONS = ("zoom_out", "zoom_in", "widen", "narrow")
MODES = ("score", "oracle")
State = tuple[int, tuple[int, ...], tuple[int, ...]]


def answer(masks: torch.Tensor, s: State) -> torch.Tensor:
    m = masks[s[0]]
    for v in s[1]:
        m = torch.maximum(m, masks[v])
    for v in s[2]:
        m = m * (1 - masks[v])
    return m


def iou_many(cands: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    inter = cands @ gt
    return inter / (cands.sum(1) + gt.sum() - inter).clamp(min=1)


def candidates(tree: T.Tree, s: State, action: str) -> np.ndarray:
    a, plus, minus = s
    p = int(tree.parent[a])
    if action == "zoom_out":
        return np.array([p] if p != tree.root else [], dtype=np.int64)
    if action == "zoom_in":
        return tree.children[a]
    if action == "narrow":
        return np.setdiff1d(tree.strict_descendants(a), minus)
    # widen: another node of the same parent's subtree that is not already inside the anchor
    scope = np.arange(tree.n) if p == tree.root else tree.strict_descendants(p)
    return np.setdiff1d(scope, np.concatenate([[a], tree.strict_descendants(a), plus]).astype(np.int64))


def apply(s: State, action: str, v: int) -> State:
    if action in ("zoom_out", "zoom_in"):
        return v, (), ()
    if action == "widen":
        return s[0], s[1] + (v,), s[2]
    return s[0], s[1], s[2] + (v,)


def choose(cands: np.ndarray, s: State, action: str, scores: np.ndarray, masks: torch.Tensor, gt: torch.Tensor,
           oracle: bool) -> int:
    if not oracle:
        return int(cands[np.argmax(scores[cands])])
    sub = masks[torch.as_tensor(cands, device=masks.device)]
    if action == "widen":
        sub = torch.maximum(answer(masks, s), sub)
    elif action == "narrow":
        sub = answer(masks, s) * (1 - sub)
    return int(cands[int(iou_many(sub, gt).argmax())])


def search(tree: T.Tree, scores: np.ndarray, masks: torch.Tensor, gt: torch.Tensor, start: int, steps: int,
           oracle: bool) -> dict:
    # best IoU within d = 0..steps actions, the shortest sequence that reaches the final best, and the IoU of
    # each single first action
    s0: State = (start, (), ())
    best = float(iou_many(answer(masks, s0)[None], gt)[0])
    out = {"iou": [best], "seq": "", "one": {}}
    frontier = [(s0, ())]
    for d in range(steps):
        nxt = []
        for s, seq in frontier:
            for action in ACTIONS:
                cands = candidates(tree, s, action)
                if not len(cands):
                    continue
                t = apply(s, action, choose(cands, s, action, scores, masks, gt, oracle))
                v = float(iou_many(answer(masks, t)[None], gt)[0])
                if d == 0:
                    out["one"][action] = v
                if v > best + 1e-9:
                    best, out["seq"] = v, ">".join(seq + (action,))
                nxt.append((t, seq + (action,)))
        frontier = nxt
        out["iou"].append(best)
    return out


def query_row(qid: str, kind: str, image: str, tree: T.Tree, scores: np.ndarray, masks: torch.Tensor,
              gt: torch.Tensor, best_pool: float) -> dict:
    start = int(np.argmax(scores))
    row = {"qid": qid, "kind": kind, "image": image, "best_pool_iou": best_pool}
    for mode in MODES:
        r = search(tree, scores, masks, gt, start, STEPS, mode == "oracle")
        row["start_iou"] = r["iou"][0]
        row.update({f"{mode}_iou_{d}": r["iou"][d] for d in range(1, STEPS + 1)})
        row[f"{mode}_seq"] = r["seq"]
        row.update({f"{mode}_one_{a}": max(r["iou"][0], r["one"].get(a, 0.0)) for a in ACTIONS})
    return row


def level(df: pd.DataFrame, col: str) -> dict:
    return {"success@0.5": float((df[col] >= 0.5).mean()), "mean_iou": float(df[col].mean())}


def table(df: pd.DataFrame) -> dict:
    out = {"queries": int(len(df)), "start": level(df, "start_iou"), "best_single_pool_mask": level(df, "best_pool_iou")}
    for mode in MODES:
        final = f"{mode}_iou_{STEPS}"
        better = df[df[final] > df.start_iou + 1e-9]
        first = better[f"{mode}_seq"].str.split(">").str[0]
        out[mode] = {
            **{f"within_{d}": level(df, f"{mode}_iou_{d}") for d in range(1, STEPS + 1)},
            "one_action_only": {a: level(df, f"{mode}_one_{a}") for a in ACTIONS},
            "improved": float(len(better) / max(len(df), 1)),
            "wrong_to_right": float(((df.start_iou < 0.5) & (df[final] >= 0.5)).mean()),
            "first_action_of_improved": {k: round(float(v), 4)
                                         for k, v in first.value_counts(normalize=True).items()},
            "steps_of_improved": {str(k): round(float(v), 4) for k, v in
                                  better[f"{mode}_seq"].str.count(">").add(1).value_counts(normalize=True)
                                  .sort_index().items()}}
    return out


def summarize(df: pd.DataFrame) -> dict:
    return {**table(df), "by_kind": {k: table(g) for k, g in df.groupby("kind")},
            "by_start": {("right" if k else "wrong"): table(g) for k, g in df.groupby(df.start_iou >= 0.5)}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    cfg = load_config(args.config)
    c = TAT.stage_cfg(cfg, False)
    if not TAT.is_pool(c["variant"]):
        raise ProtocolError("the policy ceiling needs a pool_* checkpoint")
    rank, world, _ = S2T.dist_env()
    device = TAT.setup_device(cfg)
    require_approved(cfg, TAT.run_deviations(c))
    TA.check_version()
    mrun, manifest, mhash, wl = manifest_inputs(cfg, False)
    static = qwen_static(cfg)
    props = open_proposals(cfg, False, manifest, mhash, capped=True)
    qcfg = TAT.query_cfg(cfg)
    _, queries = open_queries(qcfg, False, mhash, qwen_static(qcfg) if qcfg is not cfg else static)
    single = queries[(queries.split == "val") & queries.kind.isin(TAT.SINGLE_KINDS)]
    gt_ids = {q.qid: json.loads(q.gt)[0] for q in single.itertuples()}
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
    annotated = paco.load(cfg["data"]["paco_lvis"], "val", {int(m.key.split(":")[1]) for m in vmetas})
    src = TAT.Source(cfg, False, manifest, mhash, processor, extra["sel_id"],
                     set(queries[queries.kind == "text"].label), meta["variant"], meta["seed"])
    rows = []
    for i, m in enumerate(vmetas):
        qs = [q for q in m.queries if q.kind in TAT.SINGLE_KINDS]
        if m.n == 0:
            continue
        tree, masks = T.from_parents(m.parents), TU.dense(m.rles, device)
        gts = paco.gt_rles(annotated[int(m.key.split(":")[1])])
        for q, lg in zip(qs, TAT.query_logits(model, readout, src, m, qs, device, c["eval_batch"], [layer])):
            scores = lg[layer][0].numpy()
            gt = TU.dense([gts[gt_ids[q.qid]]], device)[0]
            row = query_row(q.qid, q.kind, m.key, tree, scores, masks, gt, float(q.ious.max()))
            if abs(row["start_iou"] - float(q.ious[int(np.argmax(scores))])) > 1e-4:
                raise ProtocolError(f"{q.qid}: dense IoU of the pick differs from the stored pool IoU")
            rows.append(row)
        if rank == 0 and (i + 1) % 20 == 0:
            print(f"[{i + 1}/{len(vmetas)}] images", flush=True)
    rows = [r for part in S2T.gather(rows, world) for r in part]
    if rank == 0:
        run = start_run(f"ta_policy_ceiling_{TAT.stage(cfg)}", cfg, False, {
            "train_run": str(train_run), "manifest_run": str(mrun), "checkpoint": cfg["ta_eval"]["checkpoint"],
            "checkpoint_step": meta["step"], "layer": layer, "variant": meta["variant"], "world_size": world})
        df = pd.DataFrame(rows)
        df.to_csv(run / "rows.csv", index=False)
        res = summarize(df)
        write_json(run / "metrics.json", {
            "label": "dev", "smoke": False, "deviation": "D53",
            "split": "PACO-LVIS val pools of ta_train (same images, same seed)", "stage": TAT.stage(cfg),
            "variant": meta["variant"], "checkpoint_step": meta["step"], "layer": layer, "steps": STEPS,
            "actions": list(ACTIONS), "start": "flat argmax over the pool (ta_train.val_success)",
            "ceiling": "best sequence of action types, found by exhaustive search with the target known", **res})
        print(json.dumps(res, indent=1))
        print(run)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
