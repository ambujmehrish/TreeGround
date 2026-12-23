import argparse
import csv
import json
import math
from pathlib import Path

# Paper tables from the published results/metrics/<stage>.json files: one CSV (fractions) and one booktabs LaTeX
# tabular (percentages) per table. A stage that has not been published yet, or a block that was not computed,
# is shown as a dash.

DASH = "–"
OURS = (("v2", "V2 (frozen, 10k img.)"), ("s1", "S1"), ("s2_eval", "S2"), ("s2_from_s1_eval", "S2 (from S1)"),
        ("s2_from_s1_long_eval", "S2 long (from S1, 3 sources)"))
CHAIN_OURS = (("v4", OURS[0][1]), ("v4_s1", "S1")) + OURS[2:]
REFINE = (("v2", OURS[0][1]), ("s1", "S1"), ("s2", "S2"), ("s2_from_s1", "S2 (from S1)"))
REFINE_VARIANTS = ("r1", "r2", "r3")
RERANK_METHODS = ("rule", "pointwise", "listwise")
BASELINES = (("b_sam3_text_merge", "SAM 3 (text)"), ("b_qwen_box_sam_merge", "Qwen3-VL box + SAM 3"),
             ("b_sa2va_merge", "Sa2VA"))
TRANSFER_BASELINES = (("sam3_text", BASELINES[0][1]), ("qwen_box_sam", BASELINES[1][1]), ("sa2va", BASELINES[2][1]))
SPLITS = (("all", "all"), ("two_level", "two-level"), ("single_level", "single-level"))
DATASETS = (("pascal_part", "Pascal-Part"), ("ade20k", "ADE20K"), ("lvis_hier", "LVIS hier."),
            ("openimages_hier", "OpenImages hier."))
BINS = ("small", "medium", "large")
EDIT_DATASETS = (("partedit", "PartEdit"), ("gedit", "GEdit"), ("imgedit", "ImgEdit"), ("paco_edit", "PACO edit (dev)"))
EDIT_S2 = (("s2", "S2"), ("s2_from_s1", "S2 (from S1)"), ("s2_from_s1_long", "S2 long (from S1)"))


def get(m, *path):
    for k in path:
        if not isinstance(m, dict) or k not in m:
            return None
        m = m[k]
    return m


def num(x):
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) else None


def stat(x):
    if isinstance(x, dict):
        v = num(x.get("mean", x.get("value")))
        ci = x.get("ci95")
        lo, hi = (num(ci[0]), num(ci[1])) if isinstance(ci, (list, tuple)) and len(ci) == 2 else (None, None)
        return None if v is None else (v, lo, hi)
    v = num(x)
    return None if v is None else (v, None, None)


def load(root: Path, stage: str):
    p = root / f"{stage}.json"
    if not p.exists():
        return None
    m = json.loads(p.read_text())
    if isinstance(m, dict) and m.get("smoke"):
        raise SystemExit(f"{p} comes from a smoke run and cannot enter a table")
    return m if isinstance(m, dict) else None


def esc(s: str) -> str:
    s = s.replace("\\", "\0")
    for a, b in (("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#"), ("$", r"\$"), ("{", r"\{"), ("}", r"\}"),
                 ("~", r"\textasciitilde{}"), ("^", r"\^{}")):
        s = s.replace(a, b)
    return s.replace("\0", r"\textbackslash{}")


def csv_cells(kind: str, v) -> list[str]:
    if kind == "text":
        return [DASH if v is None else str(v)]
    if kind == "int":
        return [DASH if num(v) is None else str(int(v))]
    s = stat(v)
    cells = [DASH if s is None else f"{s[0]:.3f}"]
    if kind == "ci":
        cells += [DASH if s is None or s[i] is None else f"{s[i]:.3f}" for i in (1, 2)]
    return cells


def tex_cell(kind: str, v) -> str:
    if kind == "text":
        return "--" if v is None else esc(str(v))
    if kind == "int":
        return "--" if num(v) is None else str(int(v))
    s = stat(v)
    if s is None:
        return "--"
    if kind == "num":
        return f"{s[0]:.2f}"
    out = f"{100 * s[0]:.1f}"
    if kind == "ci" and s[1] is not None and s[2] is not None:
        out += f" \\scriptsize{{[{100 * s[1]:.1f}, {100 * s[2]:.1f}]}}"
    return out


def write(out: Path, name: str, cols: list[tuple], rows: list[dict]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{name}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([c for key, _, kind in cols for c in ([key, f"{key}_lo", f"{key}_hi"] if kind == "ci" else [key])])
        for r in rows:
            w.writerow([c for key, _, kind in cols for c in csv_cells(kind, r.get(key))])
    lines = [r"\begin{tabular}{" + "".join("l" if k == "text" else "r" for _, _, k in cols) + "}", r"\toprule",
             " & ".join(h for _, h, _ in cols) + r" \\", r"\midrule"]
    group = None
    for r in rows:
        if group is not None and r.get("_group") != group:
            lines.append(r"\midrule")
        group = r.get("_group")
        lines.append(" & ".join(tex_cell(kind, r.get(key)) for key, _, kind in cols) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out / f"{name}.tex").write_text("\n".join(lines) + "\n")


def retrieval(root: Path) -> tuple[list, list]:
    cols = [("method", "Method", "text"), ("queries", "Queries", "int"),
            ("gIoU", "gIoU", "ci"), ("cIoU", "cIoU", "ci"), ("gIoU_object", "gIoU obj.", "ci"),
            ("gIoU_part", "gIoU part", "ci"), ("success_0.5", r"Succ.@0.5", "ci"),
            ("n_acc", "N-acc", "frac"), ("no_target", "No-target", "int"),
            ("selector_success_covered", r"Sel. succ. $\mid$ cov.", "ci")]
    rows = []
    for stage, label in OURS:
        m = load(root, stage)
        m = get(m, "single_step") if stage.startswith("s2") else m
        rows.append({"_group": "ours", "method": label, "queries": get(m, "queries", "present"),
                     "gIoU": get(m, "iii_end_to_end_gIoU", "present"),
                     "cIoU": get(m, "iii_end_to_end_gIoU", "cIoU_present"),
                     "gIoU_object": get(m, "iii_end_to_end_gIoU", "by_kind", "object"),
                     "gIoU_part": get(m, "iii_end_to_end_gIoU", "by_kind", "part"),
                     "success_0.5": get(m, "iii_end_to_end_gIoU", "success@0.5_present"),
                     "n_acc": get(m, "iii_end_to_end_gIoU", "no_target_abstention_rate"),
                     "no_target": get(m, "queries", "no_target"),
                     "selector_success_covered": get(m, "ii_selector_success", "all")})
    variants = get(load(root, "e2e_variants"), "stages") or {}
    for stage, label in OURS:
        v = variants.get(stage)
        if not isinstance(v, dict):
            continue
        nr = v["no_rejection_present"]
        rows.append({"_group": "ours (no rejection, D15)", "method": f"{label}, no rejection",
                     "queries": v["present_queries"], "gIoU": nr.get("gIoU"), "cIoU": nr.get("cIoU"),
                     "gIoU_object": get(nr, "by_kind", "object"), "gIoU_part": get(nr, "by_kind", "part"),
                     "success_0.5": nr.get("success@0.5"), "no_target": v["no_target_queries"]})
    for stage, label in REFINE:
        m = load(root, f"refine_{stage}_merge")
        for mode, suffix in (("calibrated", ""), ("no_rejection", ", no rejection")):
            for v in REFINE_VARIANTS:
                b = get(m, "single_step", v, mode)
                if not isinstance(b, dict):
                    continue
                rows.append({"_group": f"ours + refine ({mode}, D19)",
                             "method": f"{label} + SAM 3 refine ({v}){suffix}", "queries": get(b, "n"),
                             "gIoU": b.get("gIoU"), "cIoU": b.get("cIoU"),
                             "gIoU_object": get(b, "by_kind", "object"), "gIoU_part": get(b, "by_kind", "part"),
                             "success_0.5": b.get("success@0.5"),
                             "n_acc": get(m, "no_target", "abstention_rate") if mode == "calibrated" else None,
                             "no_target": get(m, "no_target", "n")})
    for stage, label in REFINE:
        m = load(root, f"rerank_{stage}")
        k = get(m, "primary_k")
        for mode, suffix in (("calibrated", ""), ("no_rejection", ", no rejection")):
            for v in RERANK_METHODS:
                b = get(m, "single_step", f"k{k}", v, mode)
                if not isinstance(b, dict):
                    continue
                rows.append({"_group": f"ours + rerank ({mode}, D20, CV dev)",
                             "method": f"{label} + rerank ({v}, k={k}){suffix}", "queries": get(b, "n"),
                             "gIoU": b.get("gIoU"), "cIoU": b.get("cIoU"),
                             "gIoU_object": get(b, "by_kind", "object"), "gIoU_part": get(b, "by_kind", "part"),
                             "success_0.5": b.get("success@0.5"),
                             "n_acc": get(m, "no_target", "abstention_rate") if mode == "calibrated" else None,
                             "no_target": get(m, "no_target", "n")})
    for stage, label in BASELINES:
        m = load(root, stage)
        rows.append({"_group": "baselines", "method": label, "queries": get(m, "present", "n"),
                     "gIoU": get(m, "present", "gIoU"), "cIoU": get(m, "present", "cIoU"),
                     "gIoU_object": get(m, "by_kind", "object", "gIoU"),
                     "gIoU_part": get(m, "by_kind", "part", "gIoU"), "success_0.5": get(m, "present", "success@0.5"),
                     "n_acc": get(m, "no_target", "abstention_rate"), "no_target": get(m, "no_target", "n")})
    return cols, rows


def chain_rows(label: str, search: str, blk, trees, group: str) -> list[dict]:
    rows = []
    for split, split_label in SPLITS:
        s = get(blk, split)
        for tree in trees:
            rows.append({"_group": group, "method": label, "search": search, "split": split_label, "tree": tree,
                         "chains": get(s, "chains"), "common": get(s, "common_eligible_subset", "size"),
                         "success_common": get(s, tree, "chain_success_common"),
                         "end_to_end": get(s, tree, "chain_success_end_to_end"),
                         "feasible": get(s, tree, "feasible_path_coverage")})
    return rows


CHAIN_COLS = [("method", "Method", "text"), ("search", "Search", "text"), ("split", "Split", "text"),
              ("tree", "Tree", "text"), ("chains", "Chains", "int"), ("common", "Common", "int"),
              ("success_common", "Chain succ. (common)", "ci"), ("end_to_end", "End-to-end", "ci"),
              ("feasible", "Feasible", "frac")]


def chains(root: Path) -> tuple[list, list]:
    rows = []
    rand = ("flat", "true", "random")
    for stage, label in CHAIN_OURS:
        m = load(root, stage)
        m = get(m, "chains") if stage.startswith("s2") else m
        strict = {"all": get(m, "natural_search"), "two_level": get(m, "chain_split_spec_strict", "two_level"),
                  "single_level": get(m, "chain_split_spec_strict", "single_level")}
        rows += chain_rows(label, "spec", strict, rand, stage)
        for key, search, trees in (("natural_search_d5", "D5 inclusive", rand),
                                   ("natural_search_d6_box_tree", "D6 box tree", ("flat", "true", "box")),
                                   ("natural_no_rejection_d12", "D12 no rejection", rand)):
            if isinstance(get(m, key), dict):
                rows += chain_rows(label, search, m[key], trees, f"{stage}:{key}")
    for stage, label in BASELINES:
        m = load(root, stage)
        for split, split_label in SPLITS:
            s = get(m, "chains", split)
            rows.append({"_group": stage, "method": label, "search": "independent", "split": split_label,
                         "chains": get(s, "chains"), "end_to_end": get(s, "chain_success_end_to_end")})
    return CHAIN_COLS, rows


def giou(g, mode) -> dict:
    # D22: our part (true-tree pick and flat pick) and object gIoU, scored like the D16 baselines
    if mode is None or not isinstance(g, dict):
        return {}
    return {"part_gIoU": get(g, mode, "part_gIoU_tree"), "part_gIoU_flat": get(g, mode, "part_gIoU_flat"),
            "object_gIoU": get(g, mode, "object_gIoU")}


def transfer(root: Path) -> tuple[list, list]:
    cols = [("dataset", "Dataset", "text"), ("selector", "Selector", "text"), ("search", "Search", "text"),
            ("part_recall", "Part recall", "frac"), ("chain_feasible", "Chain feasible", "frac"),
            ("chains", "Chains", "int"), ("common", "Common", "int"), ("flat", "Flat", "ci"), ("true", "True", "ci"),
            ("random", "Random", "ci"), ("box", "Box", "ci"), ("independent", "Indep.", "ci"),
            ("end_to_end", "Chain succ. (all)", "ci"), ("part_gIoU", "Part gIoU", "ci"),
            ("part_gIoU_flat", "Part gIoU (flat)", "ci"), ("object_gIoU", "Object gIoU", "ci"),
            ("clean", "Clean (D26)", "text")]
    rows = []
    clean = get(load(root, "x_transfer_clean_lvis_hier"), "clean") or {}

    def pick(ds: str, stage: str):
        # D26: LVIS-hier blocks recomputed without training images replace the published ones when available
        c = clean.get(stage) if ds == "lvis_hier" else None
        if isinstance(c, dict):
            return c, "yes"
        return load(root, stage), ("no" if ds == "lvis_hier" else None)

    for ds, ds_label in DATASETS:
        for tag, sel in (("", "V2"), ("_s1", "S1"), ("_s2", "S2"), ("_s2_from_s1", "S2 (from S1)")):
            m, mark = pick(ds, f"x_transfer_{ds}{tag}_merge")
            g, gmark = pick(ds, f"x_giou_{tag[1:] or 'v2'}_{ds}_merge")
            g = get(g, "all")
            if g is not None and gmark != mark:
                g = None  # never mix clean and leaky image sets in one row
            cov = {"part_recall": get(m, "coverage_uncapped", "part_recall"),
                   "chain_feasible": get(m, "coverage_uncapped", "chain_feasible_mask_tree")}
            for key, search in (("natural_strict", "spec"), ("natural_d5", "D5 inclusive"),
                                ("natural_d6", "D6 box tree"), ("natural_no_rejection", "D12 no rejection")):
                blk = get(m, key)
                if key != "natural_strict" and not isinstance(blk, dict):
                    continue
                s = get(blk, "all")
                rows.append({"_group": ds, "dataset": ds_label, "selector": sel, "search": search, **cov,
                             "chains": get(s, "chains"), "common": get(s, "common_eligible_subset", "size"),
                             **{t: get(s, t, "chain_success_common") for t in ("flat", "true", "random", "box")},
                             "end_to_end": get(s, "true", "chain_success_end_to_end"),
                             **giou(g, "norej" if key == "natural_no_rejection" else "calib"
                                    if key == "natural_strict" else None), "clean": mark})
        for method, label in TRANSFER_BASELINES:
            m, mark = pick(ds, f"b_transfer_{method}_{ds}_merge")
            if m is None:
                continue
            c = get(m, "common_eligible_subset")
            rows.append({"_group": f"{ds}:baselines", "dataset": ds_label, "selector": label, "search": "independent",
                         "clean": mark,
                         "chains": get(m, "chains", "all", "chains"), "common": get(c, "size"),
                         "independent": get(c, "chains", "all", "chain_success_end_to_end"),
                         "end_to_end": get(m, "chains", "all", "chain_success_end_to_end"),
                         "part_gIoU": get(m, "by_kind", "part", "gIoU"),
                         "object_gIoU": get(m, "by_kind", "object", "gIoU")})
    return cols, rows


def bins(b, inner: bool) -> dict:
    return {k: get(b, k, "recall") if inner else get(b, k) for k in BINS}


def coverage(root: Path) -> tuple[list, list]:
    cols = [("source", "Source", "text"), ("setting", "Setting", "text"), ("n", "N", "int"),
            ("recall", "Recall", "frac"), *[(b, b.capitalize(), "frac") for b in BINS],
            ("feasible", "Feasible path", "frac"), ("best_match", "Best-match path", "frac"),
            ("both_found", "Both found", "frac"), ("feasible_given_both", r"Feasible $\mid$ both", "frac")]
    rows = []
    v1 = load(root, "v1")
    taus = sorted(get(v1, "by_tau") or {}) or ["0.9"]
    for tau in taus:
        p = get(v1, "by_tau", tau, "paco")
        rows.append({"_group": "v1", "source": "PACO parts", "setting": f"final tree, dedup {tau}",
                     "n": get(p, "part_annotations"), "recall": get(p, "part_recall"),
                     **bins(get(p, "by_area_bin"), True), "feasible": get(p, "feasible_path_coverage"),
                     "best_match": get(p, "best_match_path_coverage")})
    pre = get(v1, "diagnostic_pre_dedup")
    rows.append({"_group": "v1", "source": "PACO parts", "setting": "before dedup", "recall": get(pre, "part_recall"),
                 **bins(get(pre, "by_area_bin"), True)})
    for tau in taus:
        p = get(v1, "by_tau", tau, "partonomy")
        if isinstance(p, dict):
            rows.append({"_group": "v1", "source": "PARTONOMY parts", "setting": f"final tree, dedup {tau}",
                         "n": get(p, "part_annotations"), "recall": get(p, "part_recall")})
    d4 = load(root, "d4_node_cap")
    k, chosen = get(d4, "k"), get(d4, "chosen_order")
    for order in ("uncapped", "stability", "sam_iou"):
        p = get(d4, "paco_val", order)
        setting = "no node cap" if order == "uncapped" else \
            f"cap {k if k is not None else DASH} by {order}" + (" (chosen)" if order == chosen else "")
        rows.append({"_group": "d4", "source": "PACO parts", "setting": setting, "n": get(d4, "paco_val", "parts"),
                     "recall": get(p, "part_recall"), **bins(get(p, "by_area_bin"), False)})
    ceil = load(root, "v1_ceiling")
    objs = get(ceil, "objects") or {}
    for key in sorted(k for k in objs if k != "pre_dedup") + ["pre_dedup"]:
        o = objs.get(key)
        rows.append({"_group": "objects", "source": "PACO objects",
                     "setting": "before dedup" if key == "pre_dedup" else f"final tree, dedup {key}",
                     "n": get(o, "n"), "recall": get(o, "recall"), **bins(get(o, "by_area_bin"), True)})
    oracle = get(ceil, "oracle")
    for prompt in sorted(oracle) if isinstance(oracle, dict) else ["part/point+parent_box"]:
        for variant in ("any_of_3_masks", "top_scored_mask", "stability_and_area_filtered"):
            o = get(oracle, prompt, variant)
            rows.append({"_group": "oracle", "source": f"oracle {prompt}", "setting": variant.replace("_", " "),
                         "n": get(o, "n"), "recall": get(o, "recall"), **bins(get(o, "by_area_bin"), True)})
    cs = load(root, "v1_chain_split")
    tag = get(cs, "proposal_setting")
    for tau in sorted(get(cs, "by_tau") or {}) or ["0.9"]:
        c = get(cs, "by_tau", tau)
        rows.append({"_group": "chain_split", "source": "PACO chains (diagnostic)",
                     "setting": f"{tag or DASH}, dedup {tau}", "n": get(c, "chains"), "recall": get(c, "part_found"),
                     "feasible": get(c, "tree_feasible"), "both_found": get(c, "both_found"),
                     "feasible_given_both": get(c, "tree_feasible_given_both_found")})
    return cols, rows


def edit_localization(root: Path) -> tuple[list, list]:
    # edit-mask localisation vs the GT edit mask: D14 picks (V2, S1) and D23 picks (S2 flat / tree, pool = nodes +
    # SAM 3 text instances), with SAM 3 text and the capped-node / pool ceilings
    cols = [("dataset", "Dataset", "text"), ("source", "Mask source", "text"), ("n", "n", "int"),
            ("iou", "Mask IoU", "ci"), ("success", "Succ.@0.5", "ci"), ("instance_rate", "SAM 3 inst. picked", "frac")]
    rows = []
    for ds, label in EDIT_DATASETS:
        for tag, sel in (("", "V2"), ("_s1", "S1")):
            loc = get(load(root, f"e_qwen_image_edit_{ds}{tag}_merge"), "localization")
            if loc is None:
                continue
            keys = [("ours_mask_iou", "ours_success@0.5", f"{sel} top-1 (D14)")] + (
                [("sam3text_mask_iou", "sam3text_success@0.5", "SAM 3 text"),
                 ("ours_best_node_iou", "ours_best_node_success@0.5", "best capped node")] if not tag else [])
            for iou, succ, src in keys:
                rows.append({"_group": ds, "dataset": label, "source": src, "iou": loc.get(iou),
                             "success": loc.get(succ), "n": get(loc, iou, "n")})
        for stage, sel in EDIT_S2:
            loc = get(load(root, f"e_select_{ds}_{stage}_merge"), "localization")
            if loc is None:
                continue
            for key, src, rate in (("ours2", f"{sel} flat (D23)", "ours2_instance_pick_rate"),
                                   ("ours2tree", f"{sel} tree (D23)", "ours2tree_instance_pick_rate"),
                                   ("s2_nodes_only", f"{sel} nodes only", None),
                                   ("s2_nodes_rule", f"{sel} nodes + D20 rule", None),
                                   ("sam3text", "SAM 3 text", None), ("best_node", "best capped node", None),
                                   ("best_pool", "best of pool (nodes + SAM 3 inst.)", None)):
                if f"{key}_mask_iou" in loc:
                    rows.append({"_group": f"{ds}:{stage}", "dataset": label, "source": src,
                                 "n": get(loc, f"{key}_mask_iou", "n"), "iou": loc[f"{key}_mask_iou"],
                                 "success": loc.get(f"{key}_success@0.5"), "instance_rate": loc.get(rate)})
    return cols, rows


GEOM_ARMS = (("euclid", "Euclidean (rerun)"), ("lorentz", "Lorentz"), ("lorentz_cone", "Lorentz + cone"))


def ablation_geometry(root: Path) -> tuple[list, list]:
    # D24: PACO val, single step without rejection (D15 definitions) and V4 chains without rejection (D12)
    cols = [("arm", "Selector geometry", "text"), ("gIoU", "gIoU (no rej.)", "ci"),
            ("gIoU_part", "Part gIoU (no rej.)", "ci"), ("selector_success_covered", r"Sel. succ. $\mid$ cov.", "ci"),
            *[(t, f"Chain {t} (no rej.)", "ci") for t in ("flat", "true", "random")],
            ("curvature", "Curvature", "num"), ("cone_violation", "Cone viol.", "frac")]
    s1_nr = get(load(root, "e2e_variants"), "stages", "s1", "no_rejection_present")
    arms = [("s1", "S1 (published, Euclidean)", load(root, "s1"), s1_nr, load(root, "v4_s1"))]
    for arm, label in GEOM_ARMS:
        m = load(root, f"s1_geom_{arm}")
        arms.append((arm, label, m, get(m, "no_rejection_present"), load(root, f"v4_s1_geom_{arm}")))
    rows = []
    for arm, label, m, nr, v4 in arms:
        chain = get(v4, "natural_no_rejection_d12", "all")
        diag = get(v4, "geometry_diagnostics")
        rows.append({"_group": "published" if arm == "s1" else "ablation", "arm": label, "gIoU": get(nr, "gIoU"),
                     "gIoU_part": get(nr, "by_kind", "part"),
                     "selector_success_covered": get(m, "ii_selector_success", "all"),
                     **{t: get(chain, t, "chain_success_common") for t in ("flat", "true", "random")},
                     "curvature": get(diag, "curvature"), "cone_violation": get(diag, "cone_violation_rate")})
    return cols, rows


STYLE = (("v2", OURS[0][1]), ("s1", "S1"), ("s2", "S2"), ("s2_from_s1", "S2 (from S1)"),
         ("s2_from_s1_long", OURS[4][1]), ("sam3_text", BASELINES[0][1]), ("qwen_box_sam", BASELINES[1][1]),
         ("sa2va", BASELINES[2][1]))


def abstention_style_matched(root: Path) -> tuple[list, list]:
    # D27: gRefCOCO val present vs no-target expressions; stage tau, 2-fold held-out tau, no rejection
    cols = [("method", "Method", "text"), ("tau", "Threshold", "text"), ("tau_value", r"$\tau$", "num"),
            ("present", "Present", "int"), ("no_target", "No-target", "int"),
            ("abstention", "No-target abst.", "frac"), ("acceptance", "Present acc.", "frac"),
            ("gIoU", "Present gIoU", "ci"), ("auc", "AUC (gRefCOCO)", "frac"), ("auc_paco", "AUC (PACO tmpl.)", "frac")]
    rows = []
    for method, label in STYLE:
        m = load(root, f"grefcoco_style_{method}_merge")
        if m is None:
            continue
        sep, ref = get(m, "separation"), get(m, "paco_template_reference")
        blocks = [("stage tau", get(m, "stage_tau"), get(m, "at_stage_tau"))]
        folds = get(m, "two_fold_calibrated", "folds") or {}
        blocks += [(f"held-out ({k})", get(b, "tau_calibrated_on_other_folds"), b) for k, b in sorted(folds.items())]
        if isinstance(get(m, "two_fold_calibrated", "pooled_held_out"), dict):
            blocks.append(("held-out (pooled)", None, m["two_fold_calibrated"]["pooled_held_out"]))
        if isinstance(get(m, "no_rejection"), dict):
            blocks.append(("no rejection", None, m["no_rejection"]))
        for i, (name, tau, b) in enumerate(blocks):
            rows.append({"_group": method, "method": label, "tau": name, "tau_value": tau,
                         "present": get(b, "present"), "no_target": get(b, "no_target"),
                         "abstention": get(b, "no_target_abstention_rate"),
                         "acceptance": get(b, "present_acceptance_rate"), "gIoU": get(b, "present_gIoU"),
                         "auc": get(sep, "auc") if i == 0 else None, "auc_paco": get(ref, "auc") if i == 0 else None})
    return cols, rows


TABLES = {"retrieval_paco": retrieval, "chains_paco": chains, "transfer": transfer, "coverage": coverage,
          "edit_localization": edit_localization, "ablation_geometry": ablation_geometry,
          "abstention_style_matched": abstention_style_matched}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", default="results/metrics")
    ap.add_argument("--out", default="results/tables")
    args = ap.parse_args()
    for name, build in TABLES.items():
        cols, rows = build(Path(args.metrics))
        write(Path(args.out), name, cols, rows)
        print(f"{name}: {len(rows)} rows -> {args.out}/{name}.{{csv,tex}}")


if __name__ == "__main__":
    main()
