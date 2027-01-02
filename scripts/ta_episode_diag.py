import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import s2_train as S2T  # noqa: E402
import s3_pool as S3P  # noqa: E402
import ta_answer_train as TAA  # noqa: E402
import ta_episode_train as TE  # noqa: E402
import ta_eval as TAE  # noqa: E402
import ta_train as TAT  # noqa: E402
from treeground import episode as EP  # noqa: E402
from treeground import lora as LR  # noqa: E402
from treeground import s2 as S2  # noqa: E402
from treeground import tree_attn as TA  # noqa: E402
from treeground.identity import manifest_inputs, open_proposals, open_queries, qwen_static  # noqa: E402
from treeground.run import (ProtocolError, ensure_deviation_log, load_config, require_approved,  # noqa: E402
                            start_run, write_json)

# Development diagnostic, no training: greedy episodes of the trained policies on the PACO val subset and on
# training queries those runs were trained on, with the exact IoU gain of every edit. Asks whether the edits after
# the first pick lose IoU because good edits are ranked below bad ones or because the episode stops too late.


def auc(score: np.ndarray, good: np.ndarray) -> float | None:
    pos, neg = score[good], score[~good]
    if not len(pos) or not len(neg):
        return None
    d = pos[:, None] - neg[None]
    return float((d > 0).mean() + 0.5 * (d == 0).mean())


@torch.no_grad()
def greedy_steps(policy, probe, states, cell: dict, cap: int, add_logits, good_gain: float) -> dict:
    masks, size, gt = cell["masks"], cell["size"], cell["gt"]
    n = len(masks)
    ctx = policy.begin(probe, states, cell)
    st = EP.State(n, masks.shape[1], masks.device)
    ious, steps = [], []
    for t in range(cap + 1):
        vals = EP.action_values(masks, size, gt, st)
        ious.append(float(vals["iou"]))
        scores, ok = policy.action_scores(ctx, vals, st)
        gains = torch.cat([vals["add"], vals["remove"]]).double()
        if t == 0:
            base = float(gains[int(add_logits.argmax())])
            best_node = float(gains[:n].max())
        a = int(scores.masked_fill(~ok, -torch.inf).argmax())
        if t == cap or not bool(ok.any()) or float(scores[a]) <= 0:
            break
        okn, g, s = ok.cpu().numpy(), gains.cpu().numpy(), scores.cpu().numpy()
        adds = okn[:n]
        steps.append({"remove": a >= n, "score": float(s[a]), "gain": float(g[a]), "best_gain": float(g[okn].max()),
                      "mean_gain": float(g[okn].mean()), "auc": auc(s[okn], g[okn] > good_gain),
                      "auc_add": auc(s[:n][adds], g[:n][adds] > good_gain),
                      "auc_add_checkpoint": auc(add_logits.cpu().numpy()[adds], g[:n][adds] > good_gain)})
        i, remove = a % n, a >= n
        st.apply(masks, i, remove)
        policy.advance(ctx, i, remove)
    return {"ious": ious, "steps": steps, "checkpoint_pick": base, "best_node": best_node}


def mean(x: list) -> float | None:
    x = [v for v in x if v is not None]
    return float(np.mean(x)) if x else None


def stopped(row: dict, threshold: float) -> float:
    # the greedy path is the same for every stop score >= 0, so a higher one only ends the episode earlier; the
    # first pick is always kept
    k = min(1, len(row["steps"]))
    while k < len(row["steps"]) and row["steps"][k]["score"] > threshold:
        k += 1
    return row["ious"][k]


def half(key: str) -> int:
    return int(hashlib.sha1(key.encode()).hexdigest(), 16) % 2


def summarize(rows: list[dict], thresholds: list[float]) -> dict:
    later = [s for r in rows for s in r["steps"][1:]]

    def edits(ss: list[dict]) -> dict:
        return {"count": len(ss), "mean_gain": mean([s["gain"] for s in ss]),
                "share_gain_positive": mean([float(s["gain"] > 0) for s in ss]),
                "mean_best_available_gain": mean([s["best_gain"] for s in ss]),
                "mean_gain_of_all_valid_actions": mean([s["mean_gain"] for s in ss])}

    sweep = {str(t): mean([stopped(r, t) for r in rows]) for t in thresholds}
    held = []
    for h in (0, 1):
        fit, test = ([r for r in rows if (half(r["image"]) == h) == keep] for keep in (True, False))
        if fit and test:
            t = max(thresholds, key=lambda x: mean([stopped(r, x) for r in fit]))
            held += [(t, stopped(r, t)) for r in test]
    score, gain = np.array([s["score"] for s in later]), np.array([s["gain"] for s in later])
    return {
        "queries": len(rows), "checkpoint_pick": mean([r["checkpoint_pick"] for r in rows]),
        "best_node": mean([r["best_node"] for r in rows]), "answer": mean([r["ious"][-1] for r in rows]),
        "answer_after_steps": [mean([r["ious"][min(k, len(r["ious"]) - 1)] for r in rows]) for k in range(9)],
        "stop_at_best_point": mean([max(r["ious"]) for r in rows]),
        "length": mean([float(len(r["steps"])) for r in rows]),
        "later_adds": edits([s for s in later if not s["remove"]]),
        "later_removes": edits([s for s in later if s["remove"]]),
        "second_step": edits([r["steps"][1] for r in rows if len(r["steps"]) > 1]),
        "auc_later_steps": mean([s["auc"] for s in later]),
        "auc_later_adds": mean([s["auc_add"] for s in later]),
        "auc_later_adds_checkpoint_scores": mean([s["auc_add_checkpoint"] for s in later]),
        "auc_first_step": mean([r["steps"][0]["auc"] for r in rows if r["steps"]]),
        "score_picks_good_edit": auc(score, gain > 0) if len(later) else None,
        "stop_score_sweep": sweep,
        "stop_score_cross_fitted": mean([x for _, x in held]), "stop_scores_chosen": sorted({t for t, _ in held})}


def load_stage(cfg: dict, name: str, model, extra, readout, meta: dict, device: str) -> tuple:
    runs = sorted(p.parent for p in (Path(cfg["runs_root"]) / name).glob("*/metrics.json"))
    if not runs:
        raise ProtocolError(f"no complete run of {name}")
    state = torch.load(runs[-1] / "best.pt", map_location="cpu", weights_only=False)
    if state.get("policy") is None or int(state["meta"]["layer"]) != int(meta["layer"]):
        raise ProtocolError(f"{runs[-1]} holds no episode policy at the checkpoint's layer")
    e = state["meta"]["episode"]
    LR.load_trainable(model, extra["sel_emb"], readout, state)
    if TE.is_region(e) != TE.is_region(cfg["ta_episode"]):
        raise ProtocolError(f"{name} was trained with another scoring than this diagnostic's config")
    policy = EP.build_policy(e, readout.head(int(meta["layer"])), meta["d_model"]).to(device)
    policy.load_state_dict(state["policy"])
    return policy.eval(), e, str(runs[-1]), int(state["meta"]["step"])


@torch.no_grad()
def val_rows(policy, e, model, readout, src, metas, gts, layer, device, batch_size, good) -> list[dict]:
    rows = []
    for m in metas:
        qs = [q for q in m.queries if q.kind in TAT.SINGLE_KINDS] if m.n else []
        for start in range(0, len(qs), batch_size):
            chunk = qs[start:start + batch_size]
            seqs, nb = src.image_item(m, chunk)
            batch = {k: v.to(device) for k, v in S2.collate(seqs, src.pad_id).items()}
            with S2.autocast(device):
                out = TAT.run_forward(model, readout, batch, [nb] * len(seqs))
            for b, q in enumerate(chunk):
                probe, states, lg = TAA.policy_inputs(readout, out, seqs[b], b, nb, layer, device)
                cell = TE.episode_cells(m.rles, [gts[q.qid]], src, seqs[b], TE.is_region(e))
                cell = TE.to_device(cell, device, out, b, layer)
                rows.append({"qid": q.qid, "kind": q.kind, "image": m.key,
                             **greedy_steps(policy, probe, states, cell, int(e["cap"]), lg, good)})
    return rows


@torch.no_grad()
def train_rows(policy, e, model, readout, loader, items, layer, device, limit, good) -> list[dict]:
    rows = []
    for mb in loader:
        keep = [b for b, s in enumerate(mb["samples"]) if s["cells"] is not None and s["targets"] == 1
                and items[s["item"]].queries[s["query"]].kind in TAT.SINGLE_KINDS]
        if not keep:
            continue
        batch = {k: v.to(device) for k, v in mb["batch"].items()}
        nodes = [s["nodes"] for s in mb["samples"]] + [None] * (len(mb["seqs"]) - len(mb["samples"]))
        with S2.autocast(device):
            out = TAT.run_forward(model, readout, batch, nodes)
        for b in keep:
            s = mb["samples"][b]
            m = items[s["item"]]
            q = m.queries[s["query"]]
            probe, states, lg = TAA.policy_inputs(readout, out, mb["seqs"][b], b, s["nodes"], layer, device)
            rows.append({"qid": q.qid, "kind": q.kind, "image": m.key,
                         **greedy_steps(policy, probe, states, TE.to_device(s["cells"], device, out, b, layer),
                                        int(e["cap"]), lg, good)})
        if len(rows) >= limit:
            break
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    cfg = load_config(args.config)
    d = cfg["ta_episode_diag"]
    episode, c = TE.settings(cfg)
    extra_deviations = ["D57"] if TE.is_region(episode) else []
    device = TAT.setup_device(cfg)
    ensure_deviation_log(cfg)
    require_approved(cfg, TAT.run_deviations(c) + ["D54", "D55"] + extra_deviations)
    TA.check_version()
    _, manifest, mhash, wl = manifest_inputs(cfg, False)
    static = qwen_static(cfg)
    props = open_proposals(cfg, False, manifest, mhash, capped=True)
    qcfg = TAT.query_cfg(cfg)
    _, queries = open_queries(qcfg, False, mhash, qwen_static(qcfg) if qcfg is not cfg else static)
    model, processor, extra, readout, meta, init_run = TAE.load_trained(cfg, c, device, static, False)
    layer = int(meta["layer"])

    # the items, plan and seed of the training runs, so that the first micro-batches are the ones they saw
    text_labels = set(queries[queries.kind == "text"].label)
    weights = S2T.source_weights(c)
    items = []
    for source in weights:
        items += TAT.pool_meta(cfg, source, False)[0]
    index = TE.target_index(cfg, list(weights), mhash, 0, 1)
    TE.add_uncovered(items, index)
    targets = {t["qid"]: t["rles"] for rows in index.values() for t in rows}
    TAT.add_missing_trees(items, props, cfg["proposals"]["node_dedup"], device)
    text = S3P.TextInstances(cfg)
    vmetas = TAT.pool_val_meta(cfg, wl, props, queries, device, c["eval_images"], meta["seed"], 0, 1, text)
    del text
    gts = TAA.val_targets(cfg, queries, vmetas)
    src = TAT.Source(cfg, False, manifest, mhash, processor, extra["sel_id"], text_labels, c["variant"], c["seed"])
    batches = TE.EpisodeBatches(S2T.plan(items, c, text_labels, 1, 0), items, src, targets,
                                image=TE.is_region(episode))

    run = start_run("ta_episode_diag" + d.get("suffix", ""), cfg, False,
                    {"init_run": str(init_run), "stages": d["stages"]})
    good, thresholds = float(d["good_gain"]), [float(t) for t in d["stop_scores"]]
    result = {}
    for name in d["stages"]:
        t0 = time.time()
        policy, e, path, step = load_stage(cfg, name, model, extra, readout, meta, device)
        model.eval()
        readout.eval()
        loader = torch.utils.data.DataLoader(batches, batch_size=None, shuffle=False, num_workers=c["workers"],
                                             collate_fn=lambda x: x)
        parts = {"val": val_rows(policy, e, model, readout, src, vmetas, gts, layer, device, c["eval_batch"], good),
                 "train": train_rows(policy, e, model, readout, loader, items, layer, device,
                                     int(d["train_queries"]), good)}
        result[name] = {"run": path, "step": step, "geometry": e["geometry"], "fit": e.get("fit", "squared")}
        for split, rows in parts.items():
            if not rows:
                raise ProtocolError(f"{name}: no {split} episodes")
            (run / f"{name}_{split}.json").write_text(json.dumps(rows))
            s = {**summarize(rows, thresholds),
                 "by_kind": {k: summarize([r for r in rows if r["kind"] == k], thresholds)
                             for k in sorted({r["kind"] for r in rows})}}
            result[name][split] = s
            print(f"{name} step {step} {split}: queries {s['queries']} checkpoint {s['checkpoint_pick']:.4f} first "
                  f"{s['answer_after_steps'][1]:.4f} answer {s['answer']:.4f} best point {s['stop_at_best_point']:.4f} "
                  f"stop score cross-fitted {s['stop_score_cross_fitted']:.4f} adds {s['later_adds']} removes "
                  f"{s['later_removes']} auc {s['auc_later_steps']} {time.time() - t0:.0f}s", flush=True)
    write_json(run / "metrics.json", {
        "label": "dev", "smoke": False, "deviation": (["D55"] + extra_deviations)[-1],
        "eval_images": c["eval_images"], "good_gain": good,
        "note": "stop_at_best_point uses the target and is an upper bound for a better stop rule; the train split "
                "holds queries the runs were trained on", "stages": result})
    print(run)


if __name__ == "__main__":
    main()
