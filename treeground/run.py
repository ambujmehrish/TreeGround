import datetime as dt
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
from importlib import metadata
from pathlib import Path
from typing import Any

import yaml

REPO = Path(__file__).resolve().parents[1]
PACKAGES = [
    "torch", "torchvision", "transformers", "accelerate", "huggingface_hub", "tokenizers", "pycocotools",
    "opencv-python-headless", "safetensors", "numpy", "scipy", "pyyaml", "pyarrow", "pandas", "pillow",
    "qwen-vl-utils", "diffusers", "lpips", "scikit-image",
]
_ENV = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


class ProtocolError(RuntimeError):
    pass


def _expand(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _expand(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand(v) for v in value]
    if isinstance(value, str):
        def sub(m: re.Match) -> str:
            name = m.group(1)
            if name not in os.environ:
                raise ProtocolError(f"environment variable {name} is not set (needed by config value {value!r})")
            return os.environ[name]
        return _ENV.sub(sub, value)
    return value


def _merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path: str | Path) -> dict:
    path = Path(path)
    raw = yaml.safe_load(path.read_text()) or {}
    for inc in reversed(_as_list(raw.pop("include", []))):
        raw = _merge(load_config(path.parent / inc), raw)
    return _expand(raw)


def _as_list(x: Any) -> list:
    return x if isinstance(x, list) else [x]


def canonical_hash(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def file_hash(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_state() -> dict:
    def run(*args: str) -> str:
        try:
            return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return ""
    return {"rev": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain", "--untracked-files=no"))}


def package_versions() -> dict:
    out = {}
    for name in PACKAGES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def runs_root(cfg: dict) -> Path:
    return Path(cfg["runs_root"])


def start_run(stage: str, cfg: dict, smoke: bool, extra: dict | None = None) -> Path:
    assert_real_config(cfg)
    root = runs_root(cfg) / "smoke" / stage if smoke else runs_root(cfg) / stage
    git = git_state()
    root.mkdir(parents=True, exist_ok=True)
    while True:
        stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        run_dir = root / f"{stamp}_{(git['rev'] or 'nogit')[:8]}"
        try:
            run_dir.mkdir(exist_ok=False)
            break
        except FileExistsError:
            continue
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=True))
    meta = {
        "stage": stage,
        "smoke": smoke,
        "git": git,
        "packages": package_versions(),
        "python": sys.version,
        "host": platform.node(),
        "argv": sys.argv,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
        "models": cfg.get("models"),
        "seed": cfg.get("seed"),
        "started_utc": stamp,
    }
    meta.update(extra or {})
    write_json(run_dir / "meta.json", meta)
    ensure_deviation_log(cfg)
    return run_dir


def update_meta(run_dir: Path, **fields: Any) -> None:
    meta = json.loads((run_dir / "meta.json").read_text())
    meta.update(fields)
    write_json(run_dir / "meta.json", meta)


def write_json(path: str | Path, obj: Any) -> None:
    # atomic: concurrent array tasks may read the file while another writes it
    path = Path(path)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{platform.node()}.tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, default=_json_default))
    tmp.replace(path)


def _json_default(o: Any) -> Any:
    import numpy as np
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text())


def resolve_run(cfg: dict, stage: str, ref: str, smoke: bool) -> Path:
    root = runs_root(cfg) / "smoke" / stage if smoke else runs_root(cfg) / stage
    if ref == "latest":
        done = sorted(p for p in root.glob("*") if (p / "metrics.json").exists())
        if not done:
            raise ProtocolError(f"no completed {stage} run under {root}")
        run = done[-1]
    else:
        run = root / ref
        if not (run / "metrics.json").exists():
            raise ProtocolError(f"{stage} run {run} does not exist or did not complete")
    if read_json(run / "meta.json").get("smoke", False) != smoke:
        raise ProtocolError(f"{run} smoke flag does not match current mode (smoke={smoke})")
    return run


FIXTURE_PARTS = {"fixtures", "fixture", "synthetic", "mock", "mocks", "fake", "dummy"}


def is_fixture_path(path: str | Path) -> bool:
    p = Path(path).resolve()
    tests = REPO / "tests"
    return p == tests or tests in p.parents or any(part.lower() in FIXTURE_PARTS for part in p.parts)


def assert_real_path(path: str | Path) -> Path:
    p = Path(path).resolve()
    if is_fixture_path(p):
        raise ProtocolError(f"experimental entry points refuse synthetic or fixture inputs: {p}")
    if not p.exists():
        raise ProtocolError(f"missing required input: {p}")
    return p


def _path_leaves(value: Any, key: str) -> list[tuple[str, str]]:
    if isinstance(value, dict):
        return [x for k, v in value.items() for x in _path_leaves(v, f"{key}.{k}")]
    return [(key, value)] if isinstance(value, str) else []


def assert_real_config(cfg: dict) -> None:
    roots = [(k, cfg[k]) for k in ("runs_root", "cache_root", "hf_home") if isinstance(cfg.get(k), str)]
    bad = [f"{k}={v}" for k, v in roots + _path_leaves(cfg.get("data", {}), "data") if is_fixture_path(v)]
    if bad:
        raise ProtocolError(f"experimental runs refuse synthetic or fixture locations: {', '.join(bad)}")


APPROVED_INTERPRETATIONS = [
    ("I1", "2", "V2/V4 use only (image, object category) pairs with exactly one instance whose (object, part) has exactly one part mask"),
    ("I2", "2.4", "fixed query templates; default chat template; image before text; truncate after last <SEL>"),
    ("I3", "5 (V3)", "deterministic evaluation; l = highest hidden mAP, ties to smaller l; image-level bootstrap CIs descriptive only"),
    ("I4", "5 (V3)", "raw features L2-normalised only"),
    ("I5", "5 (V2)", "10k seeded PACO-LVIS train images + up to 2k gRefCOCO train no-target examples; 2k steps S1 recipe"),
    ("I6", "3, 7", "tau_rej calibrated on PACO val + gRefCOCO val no-target; V2/V4 PACO val numbers labelled dev"),
    ("I7", "2", "MLP Linear(d,1024)-GELU-LayerNorm-Linear(1024,256) for g and f"),
    ("I8", "2.4", "AdamW lr 3e-4 wd 0.01 cosine 100 warm-up, batch 32 images, focal gamma 2 no alpha, tau 0.07"),
    ("I9", "5 (V4)", "5 seeds; fresh randomised tree and pre-scoring samples per seed; common subset over flat, true, all 5 randomised"),
    ("I10", "5 (V1)", "SceneParser matched by box IoU >= 0.5 and flagged box-matched; PARTONOMY/SceneParser optional"),
    ("I11", "5 (V4)", "V2 checkpoint trained with true-subtree chain negatives; confound reported, no extra variant"),
    ("I12", "4.1", "selector success = selected node IoU >= 0.5 with requested GT; best-proposal identification diagnostic only"),
    ("I13", "2.2", "negative sampling: 32 hard + 32 uniform in-image, chain subtree first with top-up, up to 64 cross-image"),
]

PROPOSED_DEVIATIONS = [
    {
        "id": "D1",
        "spec_section": "1 (Proposals)",
        "change": "SAM 3 automatic mask generation implemented as an explicit 32x32 point-grid loop over Sam3TrackerModel "
                  "+ Sam3TrackerProcessor instead of transformers' MaskGenerationPipeline",
        "reason": "the pipeline (transformers 5.0.0) normalises grid points by the longest edge while Sam3 resizes each "
                  "axis to 1008, so on non-square images part of the image receives no points; the pipeline also applies "
                  "box NMS and a predicted-IoU filter that the protocol disables",
        "expected_impact": "grid covers the whole image as the protocol intends; model, prompts, stability filter and "
                           "mask post-processing are those of the transformers SAM 3 tracker route",
    },
    {
        "id": "D3",
        "spec_section": "1 (Proposals) / 5 (V1)",
        "change": "SAM 3 stability filter disabled (stability_thresh 0.0); min_area 64 kept; stability still computed "
                  "and used only for dedup tie-breaking",
        "reason": "full V1 failed (part recall 0.231, feasible coverage 0.146). Ceiling diagnostics on PACO val: one "
                  "interior point recovers 0.451 of parts and 0.831 of objects with any of SAM 3's 3 masks, but only "
                  "0.236 / 0.579 after the stability >= 0.9 filter, matching the grid (0.231 / 0.581)",
        "expected_impact": "more proposals and tree nodes; part recall bounded by ~0.45 (point oracle), still below "
                           "the 0.80 gate; gate thresholds unchanged",
    },
    {
        "id": "D2",
        "spec_section": "5 (V1 gate consequence)",
        "change": "V2, V3 and V4 run although the V1 gate failed; every downstream metrics.json is labelled "
                  "below_v1_gate with the V1 numbers; attention-seeded re-proposal is not run",
        "reason": "ceiling diagnostics show no SAM 3 prompting inside parents reaches the gate on PACO parts "
                  "(point+parent box 0.290, own GT box 0.778), so re-proposal cannot change the gate outcome",
        "expected_impact": "V2/V4 results hold on the coverage-eligible subset only and are reported as conditional "
                           "on the failed coverage gate",
    },
    {
        "id": "D4",
        "spec_section": "1 (Proposals) / 2 (Selector)",
        "change": "node budget for features, V2, V3 and V4: per image keep at most 256 tree nodes (tau_d 0.9 set), "
                  "ranked by a label-free score (SAM 3 stability or predicted IoU), ties by lower proposal index; the "
                  "tree is rebuilt on the kept nodes. The score is chosen on PACO train coverage only "
                  "(scripts/d4_node_cap.py); V1 stays uncapped",
        "reason": "with D3 the tau_d 0.9 trees have ~1,100-1,500 nodes per image (was ~56); uncapped, the feature "
                  "cache is ~700 GB and V2 cannot hold its training set in memory",
        "expected_impact": "coverage of the capped node set is reported next to the uncapped V1 numbers on PACO val; "
                           "V2-V4 run on the capped trees",
    },
    {
        "id": "D5",
        "spec_section": "5 (V4)",
        "change": "additional V4 block: the step-2 candidate set is the step-1 node and its strict descendants "
                  "(descendant-or-self) instead of strict descendants only; feasibility likewise. Also reported: "
                  "the split into two-level chains (|GT part| < 0.5 |GT object|) and single-level chains (>= 0.5). "
                  "The spec-strict V4 block is unchanged and stays the reference",
        "reason": "chain audit on PACO val (no disagreement between tree code and a pixel brute force): 58 of 63 "
                  "chains lost with both masks found (tau_d 0.95) have one proposal matching both object and part; "
                  "their GT part covers a median 0.70 of the object (0.18 over all chains), e.g. phone back cover, "
                  "vase body. Under IoU >= 0.5 the object's own mask is a correct part answer when |part| >= 0.5 "
                  "|object|, so a strictly smaller node cannot exist",
        "expected_impact": "higher chain coverage and success on single-level chains for every structure; the "
                           "two-level split isolates the effect of the tree on genuine object->part chains",
    },
    {
        "id": "D6",
        "spec_section": "1 (Tree) / 5 (V4)",
        "change": "additional V4 block: a box tree built from the same nodes' bounding boxes with the spec's parent "
                  "rule (smallest larger box containing >= 80% of the node's box), compared with the mask tree and "
                  "flat search on their own common eligible subset. Nodes, features and selector are unchanged; the "
                  "spec-strict V4 block stays the reference",
        "reason": "tree visualisations on the spec node set place occluded objects under the object occluding or "
                  "holding them only by box containment (phone under the person holding it: mask tree depth 1, box "
                  "tree depth 4); masks of occluded objects do not nest",
        "expected_impact": "box-tree chains include support and occlusion relations; false links (an object behind a "
                           "person inside the person's box) are possible and show up as lower box-tree success",
    },
    {
        "id": "D7",
        "spec_section": "amendment (additional evaluation data)",
        "change": "transfer evaluation of the PACO-trained V2 selector, without retraining, on Pascal-Part (VOC 2010 "
                  "val, left/right and numbered parts merged into one mask per part type) and ADE20K (2021 release, "
                  "validation, visible instance masks, object->part and part->subpart chains, same-name children "
                  "merged); same proposals (D3), node budget (D4), chain template and V4 search incl. D5/D6. "
                  "Reported per dataset as transfer results; PACO stays the main pilot",
        "reason": "PACO parts are dominated by small and boundary-less parts; recent part-grounding work evaluates on "
                  "Pascal-Part and ADE20K-Part; ADE20K adds deeper scene hierarchies",
        "expected_impact": "coverage and chain success on datasets with coarser parts; no change to any PACO result",
    },
    {
        "id": "D8",
        "spec_section": "amendment (additional evaluation data)",
        "change": "two more transfer sets under D7: box-containment object hierarchies on LVIS v1 val and OpenImages "
                  "validation, rebuilt with the rule of arXiv 2411.17490 (80% box containment; pair frequency / "
                  "proportion 5 / 5% on LVIS and 50 / 10% on OpenImages, computed on the evaluated split; boxes under "
                  "1% of the image and IsGroupOf dropped); additionally pairs whose child box covers >= 90% of the "
                  "parent box (the same entity labelled twice, e.g. person / human body) are dropped. Chains: parent "
                  "class once in the image, child class inside it (LVIS: instances merged, scored with masks; "
                  "OpenImages: exactly one instance, scored box-matched as in I10). LVIS images in the PACO / "
                  "gRefCOCO manifest are excluded",
        "reason": "the hyperbolic-hierarchy paper defines its benchmarks by this rule but no data release was found; "
                  "these chains are mostly support and occlusion relations (LVIS child masks are a median 8% inside "
                  "the parent mask), the case the box tree (D6) targets",
        "expected_impact": "object-in-object chains where box containment holds but mask containment mostly does not",
    },
    {
        "id": "D9",
        "spec_section": "amendment (D8 preprocessing)",
        "change": "OpenImages images are resized to at most 1024 px on the longest side (INTER_AREA) before SAM 3 and "
                  "Qwen; GT boxes are normalised and scale exactly",
        "reason": "the public download bucket serves original-resolution photos (several thousand px); 4 of 64 "
                  "shards ran out of GPU memory in SAM 3 mask post-processing (34 GiB for one point batch); the "
                  "1024-px resize matches the commonly distributed OpenImages image set",
        "expected_impact": "fewer pixels for very large photos; all OpenImages shards rerun with the same setting",
    },
    {
        "id": "D11",
        "spec_section": "2.4 (S1) / 7 (train data)",
        "change": "S1 at full scale on the train sources available: PACO-LVIS train (all manifest images), Pascal-Part "
                  "train (original Pascal-Part on VOC 2010 train, parts merged as in D7, not the OV-PARTS -116 "
                  "release) and gRefCOCO train (present-target referring expressions with every target's best node "
                  "a positive, plus no-target queries as the only all-negative examples). RefCOCO/+/g (subsumed by "
                  "gRefCOCO's expressions on the same images), PanoCaps, SceneParser and PARTONOMY train are not "
                  "used. Same recipe as V2 (I7, I8, I13, 20% text-only) for 20k steps, packed per-shard caches of "
                  "the D3/D4 node sets at layer l, checkpoint selection every 2k steps on PACO val single-step "
                  "selector success, tau_rej calibrated by the V2 rule at the selected checkpoint",
        "reason": "spec S1 trains on PACO, Pascal-Part-116, RefCOCO/+/g, gRefCOCO, PanoCaps, SceneParser and "
                  "PARTONOMY; only the listed sources are available on the cluster",
        "expected_impact": "a selector trained on ~6x more images than V2; results reported as S1 next to V2",
    },
    {
        "id": "D12",
        "spec_section": "5 (V4) / transfer diagnostics",
        "change": "an extra diagnostic block in V4 and transfer: natural search rerun with the rejection threshold "
                  "disabled (tau_rej = -inf, every step takes the top-scoring candidate); the primary numbers keep "
                  "the calibrated tau_rej",
        "reason": "transfer chain success is near zero (OpenImages step 1 0.17%); this separates wrong rejections "
                  "from wrong selections",
        "expected_impact": "none on primary numbers; adds natural_no_rejection blocks",
    },
    {
        "id": "D13",
        "spec_section": "amendment (external baselines)",
        "change": "same-protocol baselines on the V2 evaluation set (PACO-LVIS val I1 object and part queries, "
                  "gRefCOCO val no-target queries, same GT masks and image-level bootstrap): (a) SAM 3 text "
                  "prompting (Sam3Model, same facebook/sam3 checkpoint), concept = the I1 query phrase without "
                  "'Locate', the article and <SEL> ('mug', 'handle of the mug'), highest-scoring instance, empty "
                  "if its score < 0.5; (b) Qwen3-VL-4B (pinned revision) asked for one bbox_2d in JSON (0-1000 "
                  "relative coordinates) for 'the mug' / 'the handle of the mug', box prompted to the SAM 3 "
                  "tracker, unparseable output = empty mask; (c) Sa2VA-Qwen3-VL-4B (pinned revision) with its "
                  "RefCOCO prompt 'Please segment <phrase> in this image.', union of its [SEG] masks. No-target "
                  "queries use the gRefCOCO expression. An empty mask is an abstention (IoU 0 on a present "
                  "query, 1 on a no-target query). Reported: gIoU (mean per-query IoU over all present queries), "
                  "cIoU, by kind, abstention, and chains scored from the object and part predictions of the same "
                  "image (final part IoU >= 0.5; object and part both >= 0.5), without step-1 conditioning",
        "reason": "the spec has no external baselines; published segmentation MLLMs report numbers on other data "
                  "and query sets, so a fair comparison needs them on our exact queries, masks and metric",
        "expected_impact": "baseline numbers directly comparable with V2's end-to-end gIoU on present queries; no "
                           "change to any TreeGround result",
    },
    {
        "id": "D10",
        "spec_section": "2.4 (S2)",
        "change": "S2 chains from PACO-LVIS train I1 queries (object, part, object->part chain) instead of "
                  "SceneParser-Bench / PARTONOMY chains (not available). Sequence: chat template [image; I1 query "
                  "template with <SEL> removed] then an assistant answer span with one <SEL> right after each "
                  "referent: '{object} <SEL>', '{part} of the {object} <SEL>', '{object} <SEL> {part} <SEL>'; "
                  "text-only '{part} of a {object} <SEL>' (no image); gRefCOCO no-target '{expression} <SEL>'. "
                  "L_sel as V2 (S1 recipe, 20% text-only, no-target examples); cross-image negatives come from the "
                  "other images of the same per-GPU micro-batch",
        "reason": "the spec's S2 chain sources are not available to us; PACO I1 chains are the only supplied "
                  "object->part chains with masks; per-GPU micro-batches hold a few images, not the 32 of S1",
        "expected_impact": "S2 is trained and evaluated on the same chain distribution as S1/V4; no "
                           "object->part->affordance or explanatory chains",
    },
    {
        "id": "D14",
        "spec_section": "amendment (task 3: region-grounded editing)",
        "change": "region-grounded editing, outside the frozen spec. Pipeline: (image, edit instruction, referent "
                  "phrase) -> our selector (V2 checkpoint, or S1 under D11) on the D3/D4 node set with the I1 query "
                  "'Locate {referent}. <SEL>', top-1 node taken without rejection (an edit always names a present "
                  "region; sigma >= tau_rej recorded) -> mask -> diffusion editor. Datasets: (1) PartEdit-Bench "
                  "(Aleksandar/PartEdit-Bench, real 13 + synth 60 rows), instruction instructp2p_edit2, referent "
                  "'the {part} of the {subject}', GT = gt_mask; (2) GEdit-Bench and ImgEdit-Bench with the edited-"
                  "region masks of wyh6666/GEditBench_ImgEditBench_with_mask (black = edited): local-edit subsets "
                  "only (GEdit color_alter, material_alter, subject-replace, subject-remove; ImgEdit adjust, replace, "
                  "remove), dropping edited_object naming the whole image or background and masks covering 0 or > 90% "
                  "of the image; referent = 'the ' + the dataset's edited_object (no derivation needed); (3) "
                  "PACO-LVIS val: 500 seeded (object, part) pairs eligible as I1 part queries with part area >= 1024 "
                  "px, at most one per image, seeded recolor ('make the {part} of the {object} {color}') or material "
                  "('make the {part} of the {object} look like {material}') instruction, GT = part mask (labelled "
                  "dev: PACO val calibrated tau_rej). Editors (pinned): Qwen-Image-Edit-2511 (QwenImageEditPlus, bf16, "
                  "model-card sampling) and FLUX.1-Fill-dev (FluxFill, bf16, ~1 MP). Conditions: free (instruction "
                  "only, Qwen), {ours,gt,sam3text}_blend (Qwen output composited into the original with the mask "
                  "dilated 8 px and Gaussian-feathered sigma 4) and {ours,gt,sam3text}_fill (Fill on the dilated mask, "
                  "pasted back the same way); sam3text = SAM 3 text prompt on the referent, D13 route, top instance "
                  "without its score threshold. Same seed per sample across conditions. Metrics w.r.t. the GT edit "
                  "mask at source resolution: outside PSNR / SSIM (Gaussian 11, sigma 1.5) / LPIPS-alex (spatial), "
                  "inside mean |change| and LPIPS, CLIP ViT-L/14 directional similarity and CLIP-T against fixed "
                  "per-dataset captions, mask IoU vs GT (ours top-1, best node, SAM 3 text); image-level bootstrap "
                  "95% CIs; edited PNGs kept for a later MLLM judge",
        "reason": "the spec covers grounding only; editing tests whether tree-node selection gives editors usable "
                  "part-level masks, with the GT mask as the localisation upper bound and SAM 3 text as the "
                  "same-backbone baseline",
        "expected_impact": "a new task-3 result family; no change to any grounding result",
    },
    {
        "id": "D15",
        "spec_section": "2.4 / V2 end-to-end reporting",
        "change": "single-step end-to-end numbers recomputed from each stage's saved per-query table (V2, S1, S2): at "
                  "the recorded calibrated tau_rej, and with rejection disabled on present queries (top node always "
                  "returned, the protocol of present-only benchmarks and of the D13 baselines without abstention); "
                  "no-target accuracy reported separately with the full threshold curve; primary numbers unchanged",
        "reason": "S1, trained on gRefCOCO, scores gRefCOCO no-target expressions high, so Eq. 2 calibration on the "
                  "8275 no-target vs 7225 present queries sets tau_rej 0.88 and S1 abstains on most present queries "
                  "(present gIoU 0.086 although selector success rose 0.48 -> 0.64)",
        "expected_impact": "adds no-rejection and curve blocks; separates selection quality from abstention",
    },
    {
        "id": "D16",
        "spec_section": "amendment (external baselines on the transfer sets)",
        "change": "the three D13 baselines (same models, revisions, prompts and settings) on the D7/D8 transfer sets "
                  "(Pascal-Part val, ADE20K-Part validation, LVIS / OpenImages box-containment hierarchies), on the "
                  "same images, chains and GT as x_transfer (same records, D9 OpenImages resize, manifest LVIS "
                  "images excluded). Per chain, one object query per distinct chain object in the image and one "
                  "part query per chain, phrased with the I1 templates as in D13 on the names x_transfer puts in its "
                  "chain template ('the {object}', 'the {part} of the {object}'; ADE20K part->subpart chains use "
                  "the object '{part} of the {object}'). Masks scored by mask IoU (LVIS included); OpenImages GT "
                  "boxes scored box-matched (I10) by the box IoU of the predicted mask's bounding box, as x_transfer "
                  "scores nodes. Reported per dataset: object and part gIoU (empty = 0), box/mask cIoU, success@0.5, "
                  "chain success (object and part IoU >= 0.5) and part-only success over all chains, two-level and "
                  "single-level splits, and the same on the common eligible subset of the V2 x_transfer merge "
                  "(chains_strict.csv: chains feasible under flat, true and all randomised trees); image-level "
                  "bootstrap 95% CIs (v4 settings). No step-1 conditioning",
        "reason": "transfer chain success of TreeGround needs an external reference on the same chains, GT and "
                  "metric; published numbers use other query sets",
        "expected_impact": "baseline rows in the transfer table; no change to any TreeGround or PACO baseline result",
    },
    {
        "id": "D17",
        "spec_section": "amendment (D7/D8 transfer of S2)",
        "change": "the D7/D8 transfer evaluation (Pascal-Part, ADE20K, LVIS and OpenImages hierarchies; same SAM 3 "
                  "proposals, tau_d dedup, D4 node budget, trees and V4 search incl. D5/D6/D12) run with the S2 "
                  "model (D10) instead of a frozen-Qwen selector: LoRA-adapted Qwen with the trained <SEL> row and "
                  "the S2 selector of the S2 run's best.pt (from V2, and from S1), no retraining. Node features and "
                  "chain probes are computed as s2_eval does on PACO: [image; chain query without <SEL>] followed "
                  "by the teacher-forced answer '{object} <SEL> {part} <SEL>' with the dataset's GT names, "
                  "layer-l states rounded to fp16; tau_rej is the PACO-val tau of the S2 eval run of that "
                  "checkpoint. SAM 3 proposals are recomputed (transfer caches keep only per-shard results)",
        "reason": "S2 is evaluated on PACO only; the transfer sets test whether adapting the MLLM helps or hurts "
                  "selection on other part and object hierarchies, next to the V2 and S1 transfer rows",
        "expected_impact": "new S2 and S2 (from S1) transfer rows (x_transfer_<ds>_s2[_from_s1]_merge); no change "
                           "to any existing result",
    },
    {
        "id": "D18",
        "spec_section": "amendment (task 3 evaluation, extends D14)",
        "change": "MLLM judge for every D14 edit cache (editor x dataset x selector stage), all conditions: GEdit-"
                  "Bench VIEScore protocol (task 'tie', prompts verbatim from stepfun-ai/Step1X-Edit@4cca05df "
                  "GEdit-Bench/viescore; source and edited image resized to ~512x512 px keeping the aspect ratio): "
                  "SC = min(editing success, overediting) on [source, edited] with the dataset instruction, PQ = "
                  "min(naturalness, artifacts) on the edited image, overall = sqrt(SC * PQ), each 0-10. Judge "
                  "Qwen2.5-VL-72B-Instruct (pinned, bf16, greedy, 512 new tokens, batch 8, 4 GPUs) instead of "
                  "GEdit's Qwen2.5-VL-72B-Instruct-AWQ fp16; an optional fast pass with Qwen3-VL-8B-Instruct or "
                  "Qwen2.5-VL-7B-Instruct is reported under its own stage name. Second variant 'inside': the same "
                  "prompts on a crop of source and edited image around the GT edit mask bbox padded by 25% per "
                  "edge (min side 64 px). Unparseable outputs stay missing and are reported as a rate (VIEScore "
                  "substitutes a random score). Image-level bootstrap 95% CIs per condition and variant",
        "reason": "D14's pixel and CLIP metrics do not measure whether the instruction was carried out on the "
                  "named part; GEdit-Bench's VIEScore is the standard instruction-editing judge with an open-"
                  "weight setting, and the crop focuses the judge on the requested region instead of the whole "
                  "image",
        "expected_impact": "adds judge scores next to D14 metrics; MLLM judges are biased and noisy, so differences "
                           "between conditions are read with their CIs; no change to any D14 number",
    },
    {
        "id": "D19",
        "spec_section": "amendment (post-hoc mask refinement of the selected node)",
        "change": "selection + re-prompt refinement, evaluated for V2, S1, S2 and S2 (from S1) without retraining: "
                  "the selector's top-1 node (same selector, features, probes, capped proposals and tau_rej as the "
                  "stage's evaluation; single step as V2.evaluate, chains as V4 natural search on the true tree with "
                  "both the object and the part node refined) is re-prompted to the proposals' SAM 3 tracker "
                  "(same repo/revision/dtype, multimask_output, logits > mask_threshold) on the image, and the "
                  "refined mask replaces the node mask. Variants: r0 node mask (unchanged), r1 node bbox, r2 bbox + "
                  "positive point at the node's interior point (max distance transform, V1-ceiling rule), r3 bbox + "
                  "node mask as dense prompt (binary mask resized to the 288x288 low-res frame, logits 20 m - 10), "
                  "r4 r2 + up to 2 negative points inside the node's tree parent and outside the node (greedy "
                  "interior points, clearance >= 2 px; none when the parent is the root). Output: the multimask "
                  "output with the highest predicted IoU. Accept decisions unchanged. Reported with the V2/D15 "
                  "metrics (present gIoU calibrated and without rejection, by kind, cIoU, success@0.5, no-target "
                  "abstention, image-level bootstrap 95% CIs) and chain success (D12 no-rejection included); "
                  "ceilings: r1/r2 of the highest-IoU node and the GT box prompt on the same queries, next to the "
                  "V1-ceiling own-box recall",
        "reason": "our masks are limited to the fixed proposal set (a node with IoU >= 0.5 exists for ~45-60% of "
                  "queries) while the D13 baselines prompt SAM 3 directly; refinement tests whether the tree "
                  "selection is a good prompt even when no proposal matches the target exactly",
        "expected_impact": "new '+ SAM 3 refine' rows (refine_<stage>_merge); r0 must reproduce each stage's "
                           "saved numbers; no change to any existing result",
    },
    {
        "id": "D22",
        "spec_section": "amendment (transfer reporting)",
        "change": "per-chain IoU of our picks on the D7/D8 transfer sets, scored like the D16 baselines: the transfer "
                  "pipeline (x_transfer.py for V2/S1, x_transfer_s2.py for S2) is rerun unchanged per image and, per "
                  "chain, the object pick (argmax over the capped nodes), the part pick over all nodes (flat) and the "
                  "part pick inside the object pick's subtree (true tree, V4 natural search) are recorded with their "
                  "IoU (mask IoU, OpenImages box-matched as in D8); empty node set or rejection = 0. Reported: object "
                  "gIoU per distinct object per image, part gIoU and part success@0.5 per chain, flat and tree, "
                  "without rejection and at the stage's tau_rej; image-level bootstrap 95% CIs",
        "reason": "transfer runs stored chain success flags only; part gIoU next to the D16 baselines and the "
                  "published part gIoU (Pascal-Part-116) needs the IoU of each pick",
        "expected_impact": "part/object gIoU for our rows in the transfer table; no change to any existing result",
    },
    {
        "id": "D20",
        "spec_section": "amendment (post-hoc re-ranking of the selector's top-k nodes)",
        "change": "for V2, S1, S2 and S2 (from S1) without retraining the selector: per PACO-LVIS val present "
                  "object/part query, the top-k nodes by sigma (k in {5, 10}; same selector, features, probes, capped "
                  "proposals and tau_rej as the stage's evaluation; rank 0 = the stage's own pick) are re-ranked with "
                  "cheap per-node features (selector logit and sigma, rank, sigma/logit gap to the top-1, SAM 3 "
                  "predicted IoU and its log, stability, log area fraction, tree depth, log #descendants, top-1 / "
                  "ancestor / descendant of the top-1 flags, parent sigma, best child sigma; all also crossed with "
                  "the query kind, plus the kind). Rankers: (a) rule logit + w log(max(sam_iou, 1e-3)), w from a "
                  "fixed grid; (b) pointwise L2 logistic regression on IoU >= 0.5; (c) listwise L2 conditional logit "
                  "with the highest-IoU candidate as target (fixed l2 1e-3 on standardized features). All are FIT ON "
                  "PACO VAL with image-level 5-fold cross-validation (fixed seed 0): every query is scored by the "
                  "model fit on the folds that do not contain its image. Accept decisions unchanged. Reported with "
                  "the V2/D15 metrics (present gIoU calibrated and without rejection, by kind, cIoU, success@0.5, "
                  "image-level bootstrap 95% CIs), the best-of-top-k ceiling, the best-of-all-nodes oracle and "
                  "standardized coefficients as feature importances",
        "reason": "the best capped node reaches gIoU 0.565 while the selectors' top-1 reaches 0.40: the gap is "
                  "selection, and the SAM 3 quality scores and the tree context are unused by the selector",
        "expected_impact": "new '+ rerank' rows (rerank_<stage>), labelled dev: the rankers are fit on the "
                           "evaluation split itself (cross-validated over images), so they are not held-out test "
                           "numbers and are not comparable to the zero-fit baselines without that caveat; no change "
                           "to any existing result",
    },
    {
        "id": "D21",
        "spec_section": "2.4 (S2) / 7 (train data), extends D10 with the D11 sources",
        "change": "a longer, larger S2 run (configs/s2_long.yaml, stage s2_from_s1_long): the D10 recipe (LoRA r16 "
                  "on the decoder, trained <SEL> row, selector warm-started from S1, global batch 32, 20% text-only, "
                  "L_sel + L_LM) for 12000 steps with a PACO val subset checkpoint every 1000 steps, on three "
                  "sources mixed per step by a multinomial draw of the 32 batch slots with weights 0.6/0.2/0.2: "
                  "(a) PACO-LVIS train I1 object/part/chain queries plus the manifest's gRefCOCO train no-target "
                  "queries (the D10 training set, unchanged); (b) Pascal-Part train (VOC 2010 train, parts merged "
                  "as in D7): object and part queries and object->part chains of single-instance objects, I1 "
                  "templates and D10 answer spans; (c) gRefCOCO train: present expressions with the best node of "
                  "every target with IoU >= 0.5 a positive (multi-target) and every node with IoU >= 0.5 to any "
                  "target ignored, answer '{expression} <SEL>'; no-target expressions as all-negative examples "
                  "(as D10). Images, queries, GT masks and step targets are those of the S1 cache (D11, "
                  "s1_cache.items and its target rules); the D3 proposals with tau_d dedup and the D4 node budget "
                  "are computed once per image (scripts/s2_nodes.py, SAM 3 only) and node features are recomputed "
                  "by the LoRA model every step as in D10. Within a source, items are drawn by epoch-wise "
                  "permutation; (b) and (c) give no text-only samples (no PACO labels). Evaluation as D10 (s2_eval, "
                  "x_transfer_s2 with the same stage)",
        "reason": "S2 (2000 steps, PACO only) reaches PACO val gIoU 0.403 and selector success 0.71-0.72 against "
                  "an oracle best node of 0.565, while S1 gained from more data and steps; this tests whether the "
                  "LoRA model gains the same way",
        "expected_impact": "a separate S2 (from S1, long) row; the S2 and S2 (from S1) runs and their numbers are "
                           "unchanged (the default sources are PACO only, no stage suffix)",
    },
    {
        "id": "D23",
        "spec_section": "amendment (task 3: edit-mask selection, extends D14)",
        "change": "new edit-mask sources next to D14's, D14 conditions unchanged. Selector: the S2 model (D10; LoRA "
                  "Qwen, trained <SEL> row and S2 selector of the S2 run's best.pt; stages s2, s2_from_s1, "
                  "s2_from_s1_long) with node features and probes computed as in D17 (x_transfer_s2). CANDIDATE POOL "
                  "AUGMENTED WITH SAM 3 TEXT INSTANCES: the D3/D4 capped SAM 3 nodes plus the top-N (N = 3) SAM 3 "
                  "text-prompt instances (D13/D14 sam3text route: same model, scoring and mask threshold, no score "
                  "threshold, empty masks dropped) of the referent and, for referents 'the {part} of the {object}', "
                  "of 'the {object}'; the instances are ordinary candidates (mask -> pooled node feature, no flag, "
                  "no score feature) and one containment tree is built over the union (build_tree). Two picks, no "
                  "rejection: 'ours2' (flat) = top-1 sigma over the pool for the I1 query 'Locate {referent}.' with "
                  "the single-step answer '{referent} <SEL>'; 'ours2tree' (tree-constrained, V4 natural search) = "
                  "for part-of-object referents the chain query (CHAIN_TEMPLATE, answer '{object} <SEL> {part} "
                  "<SEL>'): object = top-1 of probe 1 over the pool, part = top-1 of probe 2 among the strict "
                  "descendants of the object pick (the object pick itself when it has none); plain referents "
                  "(most GEdit/ImgEdit) fall back to the flat pick. Editors, settings, seeds and metrics as D14 "
                  "(conditions ours2_blend / ours2tree_blend reuse the D14 Qwen instruction edit of the sample, "
                  "ours2_fill / ours2tree_fill run FLUX Fill). Reported: mask IoU and success@0.5 vs the GT edit mask "
                  "of both picks, of S2 top-1 on nodes only, of sam3text and of the best node / best pool member "
                  "(pool ceiling incl. instances), the rate at which a SAM 3 text instance is picked, how often the "
                  "flat pick lies outside the tree's object pick; diagnostic only: the D20 rule reranker (logit + w "
                  "log sam_iou, w and k from the stage's PACO-val CV run) on the capped nodes (instances excluded: "
                  "they have no SAM 3 predicted IoU or stability, the features the rule was fit on)",
        "reason": "D14 masks of V2/S1 reach mask IoU 0.02-0.61 against 0.54-0.80 for SAM 3 text; S2 is our best "
                  "PACO selector, the node pool caps the reachable IoU below SAM 3 text on PartEdit/ImgEdit, and the "
                  "tree constraint tests whether the object context helps part edits",
        "expected_impact": "new 'ours2'/'ours2tree' rows (e_<editor>_<dataset>_<s2 stage>_merge, "
                           "e_select_<dataset>_<s2 stage>_merge). The pool contains SAM 3 text masks, so these rows "
                           "are a hybrid of our selector and the sam3text baseline and are not a pure tree-node "
                           "selector; no change to any D14 number",
    },
    {
        "id": "D25",
        "spec_section": "amendment (task 3 evaluation, extends D14/D18)",
        "change": "region-grounded editing on the full GEdit-Bench-EN (606) and ImgEdit-Bench single-turn (737) sets of "
                  "wyh6666/GEditBench_ImgEditBench_with_mask under the CoCoEdit (arXiv 2602.14068) masked-benchmark "
                  "protocol, reproducing its released {geditbench,imgedit}/run_psnr_score.py exactly: RGB float32 / "
                  "255 at source resolution (edited image brought to the source size by uint8 PIL bilinear if needed); "
                  "mask > 128 = preserved region where the metric is computed, inverted for ImgEdit edit_type "
                  "'background' (metric on the object), not for GEdit background_change; no dilation; PSNR = 10 "
                  "log10(1 / MSE), MSE = sum(mask diff^2) / (3 sum(mask)), 100 dB if MSE = 0, NaN for an empty mask, "
                  "NaN-dropped mean of per-sample dB; SSIM = skimage structural_similarity(data_range 1, win 11, "
                  "gaussian, population covariance, mask=...) per channel averaged, where skimage ignores mask (full-"
                  "image SSIM, reproduced as released). PSNR/SSIM on 446 GEdit samples (without style_change, "
                  "tone_transfer, subject-add) and 425 ImgEdit samples (edit_type without style/extract/add). MLLM "
                  "Overall = unweighted mean of per-category judge means over 9 GEdit categories (all but style_change, "
                  "tone_transfer; 506 samples; VIEScore O = sqrt(SC PQ) as D18) and 7 ImgEdit categories (add, adjust, "
                  "background, replace, remove, action, compose; 520 samples; ImgEdit Basic prompts.json verbatim, "
                  "PKU-YuanGroup/ImgEdit@c14480ac, text then [source, edited], score = mean of the three 1-5 scores "
                  "rounded to 2, category means rounded to 2), judge Qwen2.5-VL-72B-Instruct (D18 settings; ImgEdit "
                  "images at the ImgEdit-Judge processor range 1016064-1354752 px instead of GPT-4o; unparseable "
                  "outputs dropped and counted). Editing: referent 'the ' + edited_object; GT edit region = complement "
                  "of the metric region (for ImgEdit background: the background); for background edits the referent "
                  "names the background (edited_object) and the predicted mask of it is the composite region. "
                  "Conditions (config-driven): Qwen-Image-Edit-2511 free, and its output composited (dilate 8 px, "
                  "feather sigma 4) with bbox (filled bbox of the GT edit region, oracle), qwen_box_sam (Qwen3-VL-4B "
                  "box -> SAM 3 tracker box prompt, D13 route, CoCoEdit-style automatic mask), sam3text (D13), ours "
                  "(V2 selector top-1 as D14) and ours_s1 (D11), gt (oracle); FLUX.1-Fill-dev with the same masks "
                  "(Fill on the dilated mask, pasted back). Samples outside the PSNR/SSIM set (add, style, tone, "
                  "extract) get no localisation: every Qwen condition uses the free edit and every Fill condition "
                  "the Fill on the GT edit region (whole image if empty); an empty predicted or GT mask returns the "
                  "source. Outputs saved as lossless PNG at source resolution (editor output resized with PIL "
                  "bilinear). Additions reported next to the protocol numbers: masked SSIM (same SSIM map averaged "
                  "over the metric region inside the 5-px border crop), PSNR clipped at 50 dB, pooled-MSE PSNR, share "
                  "of samples at the 100 dB cap, LPIPS-alex (lpips 0.1, full source resolution) of the edited image "
                  "with the GT edit region replaced by source pixels vs the source, per-category tables, image-level "
                  "bootstrap 95% CIs, mask IoU of each source vs the GT edit region; CoCoEdit's published Tables 1, 2, "
                  "5, 7 rows embedded as constants in the combined table",
        "reason": "places our region-grounded edits in CoCoEdit's GEdit/ImgEdit tables with their exact numbers; the "
                  "released SSIM is not masked and the per-sample PSNR mean is dominated by the 100 dB cap of "
                  "unchanged regions, so corrected variants are reported beside it",
        "expected_impact": "new cocoedit_* runs and results/cocoedit tables; D14/D18 caches and numbers unchanged "
                           "(separate datasets gedit_full/imgedit_full, separate scripts and caches). Differences "
                           "from CoCoEdit: Qwen-Image-Edit-2511 vs their 2509, open 72B judge for ImgEdit vs GPT-based "
                           "scoring if they used it, unknown judge image sizes",
    },
    {
        "id": "D24",
        "spec_section": "amendment (ablation: selector geometry)",
        "change": "controlled ablation of the selector's scoring geometry in the S1 setting (frozen Qwen3-VL-4B features, "
                  "the D11 S1 caches, sources, recipe, 20k steps, seed, PACO-val checkpoint rule): three arms trained by "
                  "a separate script into their own run stages (s1_geom_<arm>, never the latest s1): (a) euclidean = the "
                  "existing Selector re-run for an apples-to-apples baseline; (b) lorentz = node and query projections "
                  "mapped by the exponential map at the origin onto the Lorentz hyperboloid with learnable (clamped) "
                  "curvature, score from the Lorentz distance with a learned temperature/bias (MERU, arXiv 2304.09172); "
                  "(c) lorentz + an entailment-cone loss on parent->child pairs of each image's containment tree "
                  "(MERU/HyCoCLIP style, weight from config). Evaluation as V2/V4 (single step incl. no rejection, "
                  "chains flat/true/random incl. D12), plus geometry diagnostics (curvature, hyperbolic norm by tree "
                  "depth, cone-violation rate)",
        "reason": "test whether encoding the containment hierarchy in the embedding geometry improves node selection over "
                  "the Euclidean dot-product selector, where the tree is only used as a search-time constraint",
        "expected_impact": "an ablation table (geometry); no change to any existing result",
    },
    {
        "id": "D26",
        "spec_section": "7 (data splits / leakage), corrects D8 (LVIS hier. transfer set)",
        "change": "training-image audit of the D7/D8 transfer sets and clean LVIS-hier numbers (scripts/"
                  "x_transfer_clean.py, stage x_transfer_clean_lvis_hier, CSV-only, no model run). x_transfer "
                  "excluded from LVIS v1 val only the worklist images (10k PACO train sample, PACO val, gRefCOCO "
                  "no-target), but S1 (D11) and S2-long (D21) train on all PACO-LVIS train and gRefCOCO train images "
                  "(COCO train2014/2017), and the S2 (from S1) runs inherit S1 by warm start. Training set = every "
                  "manifest image of split class train or dev (PACO-LVIS train/val, gRefCOCO train/val) plus "
                  "Pascal-Part train (VOC 2010 train with annotations); an evaluation image overlaps when its COCO id "
                  "is a training COCO id or its pixel sha1 (as the manifest) equals a training sha1. Overlap counts "
                  "per dataset (LVIS hier., Pascal-Part, ADE20K, OpenImages hier.) and training source over the "
                  "images of every published transfer merge run; for LVIS hier. every block is recomputed with the "
                  "overlapping images dropped, from the merge runs' CSVs with the original summary functions "
                  "(x_transfer coverage and V4.natural_summary for spec/D5/D6/D12 incl. the common eligible subset; "
                  "b_transfer.summarize and its common subset from the clean V2 chains_strict; x_giou.summarize), "
                  "after checking that the same code on all images reproduces the published blocks. One exclusion "
                  "set for all selectors and baselines (the union over models), so rows stay comparable",
        "reason": "LVIS v1 val contains about 15k COCO train2017 images; gRefCOCO train (train2014) and PACO-LVIS "
                  "train images may be among the LVIS-hier evaluation images of S1, S2 (from S1) and S2-long",
        "expected_impact": "a new clean LVIS-hier block per selector/baseline; the transfer table shows the clean "
                           "LVIS-hier numbers when published (column 'clean'); the original runs are unchanged. "
                           "Pascal-Part val vs train is disjoint by the VOC split, ADE20K and OpenImages are not "
                           "training sources (both checked by sha1 and reported)",
    },
    {
        "id": "D27",
        "spec_section": "2.2 / 5 (rejection calibration and the no-target evaluation), amendment",
        "change": "style-matched abstention evaluation on gRefCOCO val (scripts/grefcoco_style_eval.py, stages "
                  "grefcoco_style_<method>[_merge]): present = gRefCOCO val expressions with targets (GT = union of "
                  "the target masks), no-target = gRefCOCO val no-target expressions, on the manifest's gRefCOCO val "
                  "images with D3/D4 nodes (worklist role grefcoco_val_nt). Ours: single step over the capped nodes "
                  "with probe '{expression} <SEL>' (V2, S1: frozen Qwen probes, fp16-rounded, cached node features; "
                  "S2, S2 (from S1), S2-long: features and probes recomputed by the LoRA model as s2_eval, answer "
                  "'{expression} <SEL>' for both classes). Baselines: the D13 predictors on the expression (SAM 3 "
                  "text with its score threshold, Qwen box + SAM 3 and Sa2VA abstain by an empty output). Reported "
                  "per method: no-target abstention rate, present acceptance rate, present gIoU (selected node vs "
                  "union GT, rejected = 0; also single/multi-target) and success@0.5 at the stage's own tau_rej and "
                  "at a tau calibrated with the same objective (V2 calib_lambda) on the other half of the images "
                  "(2-fold by image, seed 0, both folds and pooled), without rejection, and the ROC/AUC of max sigma "
                  "(SAM 3 text: its score) separating present from no-target, beside the AUC on the original "
                  "PACO-template evaluation",
        "reason": "the present evaluation queries are PACO templates ('Locate the X.') while every no-target query "
                  "is a free-form gRefCOCO expression, so abstention can be won by detecting the query style; tau_rej "
                  "is also calibrated on the same no-target queries it is evaluated on",
        "expected_impact": "a new 'abstention_style_matched' table; no change to any existing number. gRefCOCO val "
                           "is a dev split (S2-long trains on gRefCOCO train present expressions, the other models "
                           "never see a present gRefCOCO expression)",
    },
    {
        "id": "D28",
        "spec_section": "5 (editing evaluation), amendment",
        "change": "blinded pairwise human study of region-grounded edits (scripts/e_study_export.py, configs/"
                  "study.yaml): a fixed-seed uniform sample of 40 samples each from PartEdit, GEdit and ImgEdit "
                  "(no selection by quality); Qwen-Image-Edit with the S2-long D23 flat mask vs the same editor "
                  "without a mask and vs the SAM 3 text mask; raters see the source, the instruction and the two "
                  "edits in random left/right order with anonymous image ids and answer left / right / tie to "
                  "'Which edit follows the instruction better while leaving the rest of the image unchanged?'. "
                  "Reported: win / tie / loss rates per pair and dataset with image-level bootstrap CIs, and "
                  "inter-rater agreement",
        "reason": "automatic metrics disagree (the VLM judge rewards unmasked edits, masked PSNR rewards tiny "
                  "masks), so a human preference is needed for the editing claim",
        "expected_impact": "a new human-preference table; no change to any existing number",
    },
    {
        "id": "D29",
        "spec_section": "5 (editing evaluation), amendment",
        "change": "score the D23 edit conditions (S2 / S2-long selector masks, flat and tree) with the D18 "
                  "Qwen2.5-VL-72B VIEScore judge and the D25 CoCoEdit protocol, reading the D23 merge's two image "
                  "directories; all other judge and protocol settings unchanged",
        "reason": "the judge and CoCoEdit tables currently only contain the V2 selector's masks",
        "expected_impact": "new rows in the judge and CoCoEdit tables; existing rows unchanged",
    },
    {
        "id": "D30",
        "spec_section": "3 (proposal tree and selector training), amendment",
        "change": "augmented candidate pool: per image the D21 node set followed by the top-3 SAM 3 text instances "
                  "(b_baselines.Sam3Text scoring) of every SAM 3 phrase of the image's queries ('the X'; 'the P of "
                  "the X' and 'the X' for parts and chains; gRefCOCO expressions verbatim, clipped to 32 tokens), "
                  "max 160 instances, IoU >= 0.95 duplicates dropped; tree, step targets and PACO part labels "
                  "rebuilt over the pool (scripts/s3_pool.py). S3 = the S2-long recipe (S1 init, 12k steps, shares "
                  "0.6/0.2/0.2) trained on these pools (scripts/s3_train.py, runs/s2_from_s1_aug); PACO's no-target "
                  "items come from grefcoco_train_aug only. Evaluation (scripts/s3_eval.py): each PACO val / "
                  "gRefCOCO val no-target query over its own pool (nodes + its own phrases' instances), no rejection "
                  "and 2-fold held-out tau; also S2 long evaluated on the same pools (test-time-only ablation), and "
                  "the D23 edit selection with the S3 checkpoint",
        "reason": "the selector picks the best candidate far below the pool ceiling (PACO best node 0.565 vs 0.425; "
                  "edit pools 0.84-0.90 vs 0.51-0.76) and is evaluated on an augmented pool it was never trained "
                  "on; with SAM 3's own outputs in the pool the selector competes directly with the baselines",
        "expected_impact": "new S3 rows (PACO grounding, chains, abstention, edit localization); SAM 3 text becomes "
                           "a component of the method, which the paper must state; existing rows unchanged",
    },
    {
        "id": "D31",
        "spec_section": "6 (baselines), amendment",
        "change": "stronger same-family and standard training-free baselines on the D13 protocol (scripts/"
                  "b_baselines2.py, configs/baselines2.yaml; same queries, scoring and merge as D13): Qwen3-VL-8B / "
                  "-32B-Instruct box + SAM 3 (D13 prompt), Sa2VA-Qwen3-VL-4B-SAM3, Sa2VA-InternVL3-14B (model-card "
                  "interface, D13 prompt, union of [SEG] masks), Grounded-SAM 2 (Grounding DINO base top-1 box at "
                  "box 0.3 / text 0.25, else abstain, + SAM 2.1 hiera-large box prompt); all at pinned revisions",
        "reason": "the 4B baselines are easy to dismiss; the strongest same-family models and the standard "
                  "detector + SAM pipeline are needed for a state-of-the-art claim",
        "expected_impact": "new baseline rows; existing rows unchanged",
    },
    {
        "id": "D32",
        "spec_section": "5 (evaluation), amendment: published benchmark",
        "change": "PARTONOMY-Core (arXiv 2505.20759) segmentation in its '(gt)' setting, as the official evaluation "
                  "(AnselBlume/partonomy validate_partonomy.py, evaluators/masks.py: paired IoU per correct-answer "
                  "part, GT = union of the part's masks, empty union = 1, micro = mean over parts, macro = mean of "
                  "per-question means) for Identification, Intersection and Difference questions "
                  "(scripts/partonomy_eval.py); query 'the {part} of the {object}'; ours single step, no rejection, "
                  "nodes-only and D30 pools; baselines D13/D31 on the same phrase. 142 Intersection parts without a "
                  "mask of that name are skipped and reported",
        "reason": "a published protocol we match exactly, so published numbers (X-Decoder, SEEM, Grounded SAM 2 "
                  "(gt); LISA, GLaMM, PixelLM, PLUM) can be cited",
        "expected_impact": "a new PARTONOMY-Core table; existing rows unchanged",
    },
    {
        "id": "D33",
        "spec_section": "5 (evaluation), amendment: published benchmark",
        "change": "standard GRES evaluation on gRefCOCO val / testA / testB (official grefs(unc).json, all "
                  "expressions; gIoU with no-target = 1 iff empty, cIoU, N-acc, T-acc) for ours (union of "
                  "candidates with sigma >= t, or top-1 if >= t; nodes-only and D30 pools; t on a fixed grid by "
                  "2-fold image cross-validation on val, the all-val t frozen for testA/testB) and the D13/D31 "
                  "baselines (scripts/gres_eval.py)",
        "reason": "the standard generalized referring segmentation benchmark; published numbers (ReLA, LISA, GSVA, "
                  "SAM4MLLM, RAS, ...) can be cited",
        "expected_impact": "a new gRefCOCO table; existing rows unchanged",
    },
    {
        "id": "D34",
        "spec_section": "4 (chain search), amendment",
        "change": "soft tree scoring for object->part chains: part score log sigma_part(p) + lambda * max over p and "
                  "its ancestors of log sigma_obj(a), argmax over all candidates (lambda = 0 is flat search). Test "
                  "time (scripts/soft_tree_eval.py): PACO val chains, nodes-only and D30 pools, lambda on a fixed grid "
                  "by 2-fold image CV, beside flat and hard (subtree; s3_eval and V4 conventions) search. Trained "
                  "(scripts/s4_train.py, S4 = S3 recipe with (1) per-query pools as evaluated: other queries' SAM 3 "
                  "instances moved to the ignore set, queries whose positive lies outside their own pool dropped and "
                  "counted; (2) S2-long's no-target share restored by a gRefCOCO-no-target-only source (0.144); (3) a "
                  "listwise soft-tree term on chain items over strict ancestors (a top-level node is its own object), "
                  "lambda 1, weight 1, in-image negatives over all allowed candidates; runs/s2_from_s1_augsoft)",
        "reason": "hard subtree search never beats flat search because a wrong object pick excludes the right part; "
                  "the tree should contribute evidence instead of a hard constraint",
        "expected_impact": "new chain rows (soft tree) and an S4 model; existing rows unchanged",
    },    {
        "id": "D35",
        "spec_section": "6 (evaluation), amendment",
        "change": "PACO-LVIS test evaluation (scripts/paco_test_eval.py): every image of paco_lvis_v1_test.json kept "
                  "by the manifest (eval precedence; sha1-disjoint from every training worklist, checked), the val I1 "
                  "queries (object, part, chain); ours = top-1 over the query's D30 pool with no rejection threshold "
                  "(the s3_eval val rule, nodes computed on the fly), for S2 long, S3 and S4; baselines = the D13 / "
                  "D31 predictors with their fixed settings (SAM 3 text, Qwen3-VL-4B/8B box + SAM 3, Sa2VA-4B, "
                  "Grounded-SAM 2). Nothing is tuned on test; each method is run once and reported as it comes. "
                  "Headline claims use test splits only (PACO-LVIS test, gRefCOCO testA/testB, PARTONOMY-Core); val "
                  "numbers are development results",
        "reason": "validation numbers are not evidence of a win; PACO-LVIS has an official held-out test split",
        "expected_impact": "a new PACO-LVIS test table; val tables become development results",
    },    {
        "id": "D36",
        "spec_section": "3 (proposal tree and selector training) and 6 (evaluation), amendment",
        "change": "S5 (scripts/s5_pool.py, s5_train.py, s5_common.py, s5_eval.py; runs/s2_from_s1_s5): (1) candidate "
                  "pool = D30 pool + the D13 Qwen3-VL-4B box + SAM 3 mask of every query phrase, at training and "
                  "test time; (2) S4 recipe plus a listwise IoU term per query step over the query's own pool "
                  "(target softmax(IoU / 0.1) over entries with IoU >= 0.5, weight 1); (3) training on the "
                  "benchmarks' training splits: PACO-LVIS train, Pascal-Part train, all of gRefCOCO train and "
                  "PartImageNet_Seg train (turkeyju/PartImageNet cfa2edf, PARTONOMY's third training source; images "
                  "equal to any eval / dev image skipped), shares 0.35 / 0.15 / 0.25 + 0.10 no-target / 0.15. "
                  "Checkpoint selection as S2 (PACO val subset); reported on test splits only (PACO-LVIS test, "
                  "gRefCOCO testA/testB with t from val, PARTONOMY-Core) against 4B baselines",
        "reason": "the selector, not the pool, loses: the pool holds a better mask than the pick, the 4B box + SAM 3 "
                  "baseline wins on test, and the compared methods train on the benchmarks' own training splits",
        "expected_impact": "an S5 model and its test rows; existing rows unchanged",
    },
    {
        "id": "D37",
        "spec_section": "3 (selector training) and 6 (evaluation), amendment",
        "change": "three specialists with the D36 S5 method (pool with the Qwen3-VL-4B box + SAM 3 mask, listwise IoU and "
                  "soft-tree terms, 12k steps), each trained on one benchmark's training data only: S5-paco (PACO-LVIS "
                  "train), S5-gref (all of gRefCOCO train, present and no-target), S5-parts (PARTONOMY's training "
                  "sources: PACO 0.4, Pascal-Part 0.3, PartImageNet 0.3). Selector freshly initialised (seed 0; the S1 "
                  "selector saw every benchmark's training split), LoRA from the base model, final checkpoint (step "
                  "12000, no val selection); gRefCOCO t from val as D33. Every specialist is evaluated on PACO-LVIS test, "
                  "gRefCOCO testA/testB and PARTONOMY-Core: the diagonal is in-domain (fine-tuned comparison with "
                  "published fine-tuned methods), the off-diagonal cells are cross-benchmark transfer; the joint S5 is "
                  "reported beside them",
        "reason": "the published methods on each benchmark train on that benchmark's training split; the joint model "
                  "shares one 4B LoRA across all tasks; transfer needs models that never saw the target's training data",
        "expected_impact": "a 3 x 3 specialist / transfer table plus the joint row; existing rows unchanged",
    },
    {
        "id": "D38",
        "spec_section": "6 (evaluation), amendment",
        "change": "the part-grounding protocol of OP-HRG (Mehrab et al., ECCV 2026, arXiv 2607.15374) with its released "
                  "loaders ported line for line (scripts/ophrg_eval.py): InstructPart test (600), PascalPart-116 (their "
                  "924 image ids; object and part queries), PartImageNet_OOD test (merged by image and category); gIoU "
                  "and cIoU, parts and objects apart, so their Table 1 is cited unchanged. Ours top-1 over its pool with "
                  "our templates on the same object / part names; baselines SAM 3 text, Qwen3-VL-4B box + SAM 3 and "
                  "Sa2VA-4B rerun on the same protocol as a replication check. The PartImageNet_OOD test images and the "
                  "924 Pascal ids are removed from S5 / D37 training (counted). InstructPart is zero-shot for us "
                  "(OP-HRG trains on InstructPart train); PartImageNet and PascalPart are in-domain datasets for S5 "
                  "(their train splits) and zero-shot for OP-HRG; both stated in the table",
        "reason": "OP-HRG is the closest published method (same Qwen3-VL-4B backbone, box-to-SAM masks) and its "
                  "protocol and code are public, so its numbers can be cited without reproduction",
        "expected_impact": "a new part-grounding table; S5 and D37 training lose the held-out images",
    },
    {
        "id": "D39",
        "spec_section": "3 (selector training), ablation",
        "change": "S5 without the D34 soft-tree chain term (configs/s5_nosoft.yaml: soft_weight 0, the term is not "
                  "computed; everything else as S5, same pools, data and schedule; runs/s2_from_s1_s5nosoft), "
                  "evaluated on the same test splits as S5 and reported as an ablation row beside it",
        "reason": "S4 (S3 + per-query pools + no-target share + soft-tree term) is below S3 on PACO-LVIS test; S5 keeps "
                  "the S4 recipe, so the soft-tree term's contribution is measured by a pre-registered ablation, not "
                  "chosen from test results",
        "expected_impact": "an ablation row; S5 itself unchanged",
    },
    {
        "id": "D40",
        "spec_section": "6 (baselines and evaluation), amendment: baseline parity",
        "change": "every compared table has three row groups. (A) controlled: same backbone (Qwen3-VL-4B), same "
                  "training data and step budget as ours, same output rule and tuning budget; only how the mask is "
                  "produced differs; first row: Qwen3-VL-4B box + SAM 3 fine-tuned on the S5 training mix (LoRA r16 / "
                  "alpha 32 on the same modules, same optimiser, 12k steps, batch 32, same sources, shares, images, "
                  "queries and GT; target = the Qwen3-VL JSON list of every target's bbox_2d on the 0-1000 grid, '[]' "
                  "for no-target; checkpoint by the S2 rule on the PACO val subset) (scripts/qwenbox_train.py, "
                  "queued after S5). (B) published methods under the benchmark's own protocol, labelled with "
                  "backbone size and training data (in-domain / zero-shot for each side). (C) off-the-shelf "
                  "baselines at their official inference setting returning every instance (scripts/b_parity.py, "
                  "scripts/parity_eval.py; hashed evaluator files unchanged, own stages): SAM 3 text = union of "
                  "instances with score > 0.5, query verbatim (gRefCOCO clipped to 32 tokens as D27); Qwen3-VL-4B "
                  "box + SAM 3 = every bbox_2d of the answer (D13 prompt, max 1024 new tokens); Grounded-SAM 2 = "
                  "every box at text 0.25 / box 0.35 (SAM 3 and Grounding DINO keep their 32 highest-scoring instances); "
                  "Sa2VA-4B unchanged. gRefCOCO: besides the official output, "
                  "every baseline with a score gets the same 'set' and 'top1' rules as ours with t by 2-fold image "
                  "CV on val, the all-val t frozen for testA / testB. OP-HRG benchmarks: baselines get OP-HRG's own "
                  "query strings (benchmark_datasets.py; PartImageNet '{object}'s {part}' as "
                  "PartImageNetDataset.get_annotation). PARTONOMY: the D32 phrase for every method. Ours on the "
                  "part benchmarks stays top-1 (a set rule for ours needs a validation split and is a separate "
                  "deviation). On target-only benchmarks (PACO-LVIS test, PARTONOMY, OP-HRG) ours never "
                  "abstains, so SAM 3 and Grounded-SAM 2 are also reported without abstention ('_na': the "
                  "highest-scoring instance when none passes the official threshold); Group C also runs on PACO-LVIS "
                  "test. Train / test overlap is re-checked read-only by exact pixel sha1, COCO id and a 64-bit "
                  "difference hash over every S5 pool image vs every test image (scripts/leak_audit.py). Nothing is "
                  "tuned on test",
        "reason": "audit of 29 Oct: on gRefCOCO ours used a val-tuned multi-target / no-target rule while baselines "
                  "returned one mask at a fixed threshold (ours top-1 51.0 / 47.4 vs Sa2VA-4B 51.5 / 46.0); the Qwen "
                  "baseline kept only the first box; SAM 3 kept only its top instance (PartImageNet 24.3 vs OP-HRG's "
                  "53.89 with the union); OP-HRG baselines got our query wording; no baseline saw our training data",
        "expected_impact": "new Group C rows and a Group A row on gRefCOCO, PARTONOMY and the OP-HRG benchmarks; "
                           "D13 / D31 rows stay as recorded, but headline comparisons use the D40 rows",
    },
    {
        "id": "D41",
        "spec_section": "2 (selector), 3 (training): tree attention",
        "change": "one input token per capped D3/D4 node appended after the answer (scripts/ta_train.py, "
                  "treeground/tree_attn.py): embedding = MLP of the coverage-weighted mean image-token input "
                  "embedding and 9 label-free geometry values (box, log area, log1p depth / #children / #siblings, "
                  "log area ratio to the parent); 3-D rotary position = (after the answer, image offset + centroid "
                  "row, image offset + centroid column); custom attention mask: text and image tokens stay causal "
                  "and never see node tokens; a node token sees all non-image text, the image tokens of its own "
                  "cells dilated by one cell, and itself, its parent, children and siblings. Score = cosine of the "
                  "<SEL> head and the node-token head with a learned scale (init 1/0.07, at most 100) and bias "
                  "(init -log K); heads at layers 12, 24 and 36 trained jointly, the layer chosen with the "
                  "checkpoint by the S2 rule on the PACO val subset. Trained from scratch (base Qwen3-VL-4B, fresh "
                  "LoRA, random heads; no S1 or S2 weights), S2 targets, negatives and focal + LM loss, 12k steps, "
                  "batch 32, 500 warm-up steps. Data: the full PACO-LVIS train split (worklist + "
                  "scripts/ta_paco_nodes.py for the rest, same proposals and node budget), Pascal-Part train, "
                  "gRefCOCO train, shares 0.6 / 0.2 / 0.2. Four variants with the identical recipe: flat (S2 node "
                  "features, no node tokens), full (node tokens attend to all nodes), tree, random_tree (parents "
                  "shuffled within each depth, fixed per image); runs/ta_<variant>, evaluated by "
                  "scripts/ta_eval.py with the unchanged V2 / V4 evaluators",
        "reason": "the S2 selector scores every node independently: restricting the part search to the tree "
                  "subtree matches the flat search (PACO val chains 0.656 vs 0.690) while a shuffled tree drops to "
                  "0.238, so the tree is correct but unused; wrong picks are mostly the parent, a child or a "
                  "near-duplicate (cosine 0.92 to the right node); S1 warm-starting is removed so every row of the "
                  "ablation starts from the same point",
        "expected_impact": "new stages only; S2-long and every existing cache and result are unchanged",
    },
    {
        "id": "D42",
        "spec_section": "2 (selector): hierarchical decision over the candidate tree",
        "change": "D41 tree variant with a stop / descend head per read-out layer (treeground/tree_attn.py HierHead): "
                  "stop and descend scores are cosine scores with learned scale and bias between the <SEL> state "
                  "and the node-token states, plus a root 'a target exists' logit from the <SEL> state; "
                  "P(answer = v) = sigma(root) * prod over strict ancestors u of v of sigma(descend_u) * "
                  "sigma(stop_v), maximised exactly over all nodes (no greedy descent) and used as the node logit "
                  "by the unchanged evaluators. Training: the D41 loss on the stop scores (S2 targets, negatives "
                  "and focal loss) plus, per <SEL> step, a focal descend term (positives: strict ancestors of the "
                  "step's positives; ignored: ancestors of ignored near-copies only; negatives: all other nodes) "
                  "and a focal root term (1 if the step has a positive); text-only items train only their text "
                  "probe. Variants hier (true tree) and hier_random_tree (attention and decision over the "
                  "shuffled tree), same recipe as D41 (runs/ta_hier, runs/ta_hier_random_tree)",
        "reason": "D41 on PACO val: tree attention equals full attention (0.855 vs 0.856 selector success) and is "
                  "0.9 points above the shuffled tree, so the tree is encoded but barely used; the hierarchy has "
                  "to act in the decision, where a wrong-level pick (too big / too small) becomes a supervised error",
        "expected_impact": "new stages only; D41 runs and every existing result are unchanged",
    },
    {
        "id": "D43",
        "spec_section": "2 (selector), 3 (training): soft tree attention and family loss",
        "change": "two single-pass uses of the candidate tree on the D41 recipe (scripts/ta_train.py, "
                  "treeground/tree_attn.py): (1) soft tree attention: every node token attends to every other "
                  "(as D41 full) plus a learned additive bias per decoder layer and tree relation of the key to "
                  "the query node (self, parent, child, sibling, further ancestor, further descendant, other; "
                  "36 x 7 parameters initialised to 0 = full attention), added by pre-forward hooks to the "
                  "node-token block of the 4-D mask; (2) family loss: per <SEL> step and positive, "
                  "mean relu(margin - (cos_pos - cos_f)) of the query cosines over its own parent and children f in "
                  "the tree (positives and ignored near-copies excluded), margin 0.1 in cosine units so the learned "
                  "score scale cannot satisfy it, weight 1.0, at every read-out layer, added to the D41 loss; the "
                  "relation biases get their own AdamW group (lr 1e-2, no weight decay); siblings share a real "
                  "parent (top-level pairs are 'other'). Variants with the identical D41 recipe and data: soft, fam (full "
                  "attention + family loss), soft_fam, and for each a control over the per-image shuffled tree "
                  "(relations, geometry and family targets all from the shuffled tree): soft_random_tree, "
                  "fam_random_tree, soft_fam_random_tree (runs/ta_<variant>). One variant is chosen on PACO val "
                  "(S2 checkpoint rule); it, its control and D41 full are evaluated on the test splits",
        "reason": "D41 hard tree attention equals full attention and D42's path product lowers part scores on PACO "
                  "val; the tree has to be usable softly inside the one forward pass, and the selector has to be "
                  "trained on the parent / child confusions that make up about 30% of its wrong picks",
        "expected_impact": "new stages only; D41 / D42 runs and every existing result are unchanged",
    },
    {
        "id": "D44",
        "spec_section": "1 (candidates), 2 (selector), 5 (evaluation): query-aware tree with object-anchored part "
                        "selection",
        "change": "the D41 / D43 selectors trained over the D30 pool (scripts/ta_train.py pool_* variants, "
                  "configs/ta_pool*.yaml): per image the capped grid nodes plus the top-3 SAM 3 text instances of "
                  "its query phrases (s3_pool caches: dedup 0.95, one containment tree, targets over the pool), "
                  "trained on the pool caches alone (no PACO rest cache, every other D41 setting unchanged). Node "
                  "tokens get 5 provenance inputs next to the 9 geometry values (grid / text, rank one-hot, SAM 3 "
                  "score). At evaluation (scripts/ta_test_eval.py) the pool is built per query (grid + that query's "
                  "phrases' instances, one tree) and a part query is asked as the object -> part chain and decided "
                  "object-first: the object token's top node, then the part token inside its subtree (hard) or over "
                  "every node with a logit bonus on that subtree (soft, bonus in {0.5, 1, 2, 4}) or flat; the rule is "
                  "chosen on the PACO val chains at checkpoint selection and stored in the checkpoint (ta_eval.anchor "
                  "auto). Variants: pool_full, pool_soft, pool_fam, pool_soft_fam and their shuffled-tree controls, plus "
                  "pool_flat (the S2 coverage-pooled feature selector over the same pool, no mask tokens: the in-context "
                  "mask tokens' ablation); "
                  "checkpoint and layer chosen as D41 (single-step selector success on PACO val)",
        "reason": "on PACO val parts a mask with IoU >= 0.5 exists in the grid tree for 46% of queries, in the grid + "
                  "text pool for 62% (box_coverage diagnostic); the gap between SAM 3 text's top instance (44%) and "
                  "its top three (55%) is a choice of level or instance, the decision a part-whole tree is for",
        "expected_impact": "new stages only (runs/ta_pool_*); D41-D43 runs and every existing result are unchanged",
    },
    {
        "id": "D45",
        "spec_section": "5 (evaluation): GroundingSuite-Eval (GSEval) as a further test benchmark",
        "change": "scripts/gseval_eval.py evaluates on GSEval (Hu et al., ICCV 2025; hustvl/GSEval, pinned revision in "
                  "configs/paths.yaml): 3,7xx expressions on COCO unlabeled2017 images in four strata (stuff, part, "
                  "multi-object, single-object), scored as the official evaluate_grounding.py in mask mode (per-"
                  "expression IoU, gIoU per class and overall, empty prediction = 0), which PANORAMA (arXiv 2609.19143, "
                  "Table 10) copies, so its zero-shot rows are cited unchanged. Ours: the gRefCOCO predictor (D33), the "
                  "expression as the query, top-1 and the union over the checkpoint's gRefCOCO val threshold; "
                  "baselines: the D13 / D31 predictors. Nothing is tuned on GSEval; its images are checked against "
                  "every training image by the leakage audit",
        "reason": "PANORAMA is the closest published method and reports no number on our part benchmarks; GSEval is the "
                  "one benchmark with a part stratum where it publishes a zero-shot number",
        "expected_impact": "a new test benchmark; no existing stage or result changes",
    },
    {
        "id": "D46",
        "spec_section": "2 (model): backbone scale",
        "change": "the D44 pool_full recipe on Qwen3-VL-8B-Instruct (configs/ta_pool_full_8b.yaml, pinned revision as the "
                  "D31 baselines): every setting unchanged except micro-batch 4 (the global batch of 32 is kept through "
                  "accumulation); runs/ta_pool_full_8b. The query table is read from the cache built for the 4B "
                  "backbone (texts are model-independent; ta.query_cache_qwen). Evaluated on the same test protocols",
        "reason": "the published gRefCOCO rows closest in size (7-8B: SAM4MLLM, MLLMSeg, GSVA, LISA, RAS-7B) are compared "
                  "against a backbone of the same size, as the reporting rules require; also a 4B -> 8B scaling row",
        "expected_impact": "new stages only; every 4B run and result is unchanged",
    },
    {
        "id": "D47",
        "spec_section": "6 (editing): CoCoEdit-protocol mask source for the ta_* checkpoints",
        "change": "scripts/cocoedit_ta_source.py adds a D25 mask source for a trained ta_* checkpoint (configs/"
                  "edit_cocoedit_pool.yaml: the D44 pool_full checkpoint): the referent is asked as on gRefCOCO "
                  "(ta_test_eval.GresOurs), the candidates are the checkpoint's own (grid nodes + the referent's top-3 "
                  "SAM 3 text instances), and the edit mask is the highest-scoring candidate. Edits, judge and metrics "
                  "follow D25 unchanged; the raw (instruction-only) edits are shared with the D25 runs",
        "reason": "the CoCoEdit rows so far use the S2-long selector, whose edit-region localization (0.42 IoU) is below "
                  "SAM 3 text and Qwen box + SAM 3; the current model is evaluated under the same protocol",
        "expected_impact": "new rows only (run tag _pool); the D25 / D29 rows are unchanged",
    },
    {
        "id": "D48",
        "spec_section": "ablation of the D41 region-restricted mask-token attention",
        "change": "variant pool_soft_fam_free (configs/ta_pool_soft_fam_free.yaml): the val-chosen pool_soft_fam recipe "
                  "with one change: every mask token attends to every image token (tree_attn FREE mode) instead of "
                  "the image tokens of its own dilated region. Data, losses, schedule, mask-token inputs (coverage-"
                  "pooled embedding, geometry, provenance, centroid position) and test protocol unchanged",
        "reason": "the region restriction separates the method from candidate-token MLLMs whose mask tokens see the "
                  "whole image (RAS); the claim needs its own controlled ablation on the test splits",
        "expected_impact": "one new training run and its test rows; no existing run or result changes",
    },
    {
        "id": "D50",
        "spec_section": "supplementary evaluation: reasoning queries",
        "change": "scripts/reason_eval.py: InstructPart test with its task instructions (Task Reasoning Part "
                  "Segmentation of Wan et al. 2025; human-written and GPT-4-rewritten, test/data_test.json, the D38 "
                  "images and masks) and ReasonSeg test (Ricky06662/ReasonSeg_test, pinned, 779 queries). Every "
                  "method answers each query with one mask: ours the top-1 candidate of its pool for the query as "
                  "free text (as on gRefCOCO), the D13 / D31 baselines their single mask for the same text (SAM 3 "
                  "text clipped to 32 tokens, D27; sam3_text_na also keeps its top mask below the score threshold; a query ending in '?', '.' or '!' gets "
                  "the model's sentence prompt, reason_prompts: Sa2VA's own question prompt, Qwen3-VL asked for the "
                  "region the request refers to). Ours sees "
                  "images resized to a 1536-pixel long side (ReasonSeg's 4K photos took ~150 s per query at full "
                  "resolution) and its mask is resized back before scoring; its pool's SAM 3 text phrases get the baselines' "
                  "token-level 32-token cut when one word alone exceeds it. gIoU / cIoU; test only, nothing tuned",
        "reason": "reasoning to a part without naming it (InstructPart instructions) and the standard reasoning "
                  "benchmark reported by OP-HRG and PARTONOMY (ReasonSeg)",
        "expected_impact": "new supplementary rows only; no existing run or result changes",
    },
    {
        "id": "D51",
        "spec_section": "supplementary evaluation: reasoning queries",
        "change": "scripts/reason_eval.py method ours_rw: for a D50 reasoning query the pool's SAM 3 phrase is the "
                  "target named by the base Qwen3-VL-4B (the backbone of ours and of Box + SAM 3) from the question on "
                  "the image ours sees (REWRITE_PROMPT, greedy, 24 tokens; empty answer -> the s3_pool phrase); our "
                  "model still reads the original question. Frozen on ReasonSeg VAL (scripts/reason_diag.py: pick "
                  "gIoU 57.9 -> 63.7, coverage unchanged) before any test run; run once on the D50 test sets",
        "reason": "the s3_pool phrase rule passes a whole question to SAM 3; on val the right candidate was in the "
                  "pool for 83.5% of queries but picked for 72.5% of them",
        "expected_impact": "one new supplementary row (ours + query rewriting); the D50 rows stay as they are",
    },
    {
        "id": "D52",
        "spec_section": "follow-up study (not part of the submitted paper): read-out geometry",
        "change": "scripts/ta_train.py variants pool_cone_lorentz and pool_cone_euclid: the pool_soft recipe (D44 "
                  "data, schedule, soft tree attention, no family loss) with the entailment-cone read-out of "
                  "treeground/cone.py in place of the cosine head. Nodes and the <SEL> state become points with a "
                  "unit direction and a radius of at least the minimum cone radius; a node is selected when it lies "
                  "inside the query point's cone. Lorentz arm: hyperboloid of fixed curvature -1; control: flat "
                  "space with the Euclidean cone. The descendants of a positive are no negatives; at decision a "
                  "node gives way to an ancestor inside the cone; chain queries add the object -> part cone and "
                  "radius terms. Settings in configs/ta_cone.yaml, fixed before any run",
        "reason": "the D24 Lorentz selector left the radius unused, let the curvature fall to its floor and never "
                  "placed the query in a cone (stored D24 diagnostics); user decisions 2026-12-24",
        "expected_impact": "two new training runs and their evaluations; no existing run or result changes",
    },
    {
        "id": "D53",
        "spec_section": "follow-up study (not part of the submitted paper): composed answers trained on expected IoU",
        "change": "amended 2026-12-28. An answer is one pool node, the join of two nodes, or one node minus "
                  "another; the policy factorises as first node, operation (stop, join, subtract), second node, "
                  "all read from the model's single pass. The IoU of every answer with the target comes in closed "
                  "form from pairwise node overlaps, so the training objective is the exact expected IoU of the "
                  "policy (policy gradient with the expectation summed out; derivation in "
                  "paper/icml/exact_policy_gradient_appendix.tex). Arms: exact and sampled (REINFORCE, same "
                  "policy and rewards) training, each with a flat and a Lorentz parametrisation of the second-node "
                  "factor; the frozen pool_soft_fam model is the reference and the special case that always "
                  "stops; a fifth arm continues that model with its own loss alone (control). The second-node "
                  "factor moves from the first node by a learned offset and prefers nodes near the landing point "
                  "(Euclidean, or exponential map and geodesic distance on the hyperboloid of curvature -1); no "
                  "tree-relation bias enters it (user decision 2026-12-29). Queries no single node covers are "
                  "trained on the answer objective too. scripts/ta_answer_train.py, settings in "
                  "configs/ta_answer.yaml, fixed before any run. "
                  "No second LLM pass and no new SAM 3 run; nodes removed by the D4 cap are not used. "
                  "Replaces the step-wise episode (zoom out, zoom in, widen, narrow, stop) of the first version, "
                  "whose action-space ceiling is measured by scripts/ta_policy_ceiling.py",
        "reason": "stored val diagnostics: 82% of wrong picks lie in the right object's subtree "
                  "(ta_val_errors); joining or subtracting pool nodes raises the reachable targets from 72.3% to "
                  "78.0% against 74.3% for restoring the capped nodes, and a third node adds 0.6 points "
                  "(ta_pool_union); user decisions 2026-12-28",
        "expected_impact": "new diagnostics and training runs; no existing run or result changes",
    },
    {
        "id": "D54",
        "spec_section": "follow-up study (not part of the submitted paper): sequential selection over the pool",
        "change": "replaces the answer space of D53. One LLM pass, then an episode in the selection head: at each "
                  "step add a pool node, remove a pool node that overlaps the current answer, or stop; the answer "
                  "is the union of the added nodes minus the union of the removed ones, each node used once, at "
                  "most 8 steps. The query maps to a point that moves after every step; a node is scored by "
                  "(query radius - distance) / temperature and stop has score 0, so the episode ends when no node "
                  "is inside the query's ball; a second query point scores removals. Each score also gets one "
                  "learned weight on a target-free state feature (the share of the node the answer already "
                  "covers; for a removal, the share of the answer inside the node), identical in both "
                  "geometries, and the move starts at zero (user decision 2026-12-31). Unnormalised distance in "
                  "both geometries: Euclidean, or geodesic on the hyperboloid of curvature -1 with the move by "
                  "transport and exponential map. Training in two stages (user decision 2026-12-31): A, the "
                  "entropy-regularised natural policy gradient with exact gains, whose fixed point is score = "
                  "exact IoU gain of the action / lambda, fitted by squared error at the states the policy "
                  "visits (its best-scored action, mixed half the time with the action of largest exact gain; "
                  "amended 2026-12-31 after the pilot, where sampled episodes stayed at the cap); B, REINFORCE "
                  "on the return of the whole episode, sampling among the actions scored above stop, started "
                  "from the stage A policy. "
                  "An add-only arm; a control arm continuing pool_soft_fam with its own loss. The "
                  "episode objective replaces the selection loss on all mask queries, the LM loss on text queries "
                  "stays. One test-time rule on every benchmark: the greedy episode, an empty answer means no "
                  "target. Several-mask targets (every instance of an object, one part over its instances) are "
                  "built from the PACO annotations by treeground/several.py. The pool is unchanged: grid nodes "
                  "and the top 3 SAM 3 text instances per phrase; no second LLM pass, no further SAM 3 proposals. "
                  "Start: heads copied from the checkpoint's selector, scales, temperature and radius fitted on "
                  "training batches; the backbone is frozen for a head-only warm-up if the first pick at step 0 "
                  "is more than 1 point of val mean IoU under the checkpoint's. scripts/ta_episode_train.py, "
                  "settings in configs/ta_episode.yaml. "
                  "Fallback if the episode does not train: independent per-node inclusion with the soft-IoU "
                  "objective and its sampled counterpart",
        "reason": "the D53 runs never left 'stop' (2026-12-30); user decisions 2026-12-30/31: a variable number "
                  "of masks, stopping decided by the query, RL as sequential selection, pool unchanged, removal "
                  "included. Val oracle (ta_episode_oracle): single parts 57.4 best node, 59.8 greedy add, 65.3 "
                  "add and remove, 71.8 cell bound; part over instances 42.6 / 57.1 / 61.3 / 67.3; greedy add is "
                  "below the best pair union on 4.3% of queries",
        "expected_impact": "new training code, pilot and runs; no existing run or result changes",
    },
    {
        "id": "D55",
        "spec_section": "follow-up study (not part of the submitted paper): set construction from a candidate pool",
        "change": "amends the training of D54; episode, actions, scores, geometries, pool and test rule are "
                  "unchanged. Stage A (warm start): at each visited state the policy over the valid actions and "
                  "stop is fitted by cross-entropy to the target exp(exact IoU gain / lambda), stop at gain 0, "
                  "normalised; this replaces the squared-error fit of D54. Its one-step, small-lambda limit is the "
                  "checkpoint's selection loss. States are visited by the best-scored action mixed half the time "
                  "with the action of largest exact gain. Stage B (the method): REINFORCE on the final IoU of the "
                  "whole episode with the greedy episode as baseline, sampling among the actions scored above "
                  "stop, started from stage A. Comparison rows: the checkpoint, stage A, stage A + B, sampled RL "
                  "without stage A, add-only, flat and Lorentz. Settings: lambda 0.02, cap 8, 8 sampled episodes "
                  "per query, first 100 steps head-only.",
        "reason": "user decisions 2027-01-01: the problem is stated for any candidate pool, with ADD as one host; "
                  "RL on the episode return is the method and the exact gains give its start. The squared-error "
                  "fit lost the first pick in the D54 runs (PACO val, development only).",
        "expected_impact": "new loss and runs; no existing run or result changes; headline claims on test only",
    },
    {
        "id": "D56",
        "spec_section": "follow-up study (not part of the submitted paper): per-candidate selector baseline",
        "change": "the main baseline of the follow-up: an independent yes / no per pool candidate, answer = union of "
                  "the candidates above one threshold, empty = no target. Same checkpoint, pool, training queries, "
                  "other losses, step count and learning rates as the episode arms of D54 / D55; the head starts as "
                  "a copy of the checkpoint's selection head. Labels and loss of Objev (arXiv 2612.04416): a "
                  "candidate is positive at IoU >= 0.5 with a target, a target no single candidate reaches is "
                  "labelled with its greedy union if that reaches 0.5, and a question with a target covered neither "
                  "way is dropped from this loss; mean binary cross-entropy over the candidates. Differences from "
                  "Objev: no annotated instances are put into the pool, the host is the checkpoint's 4B model, and "
                  "candidates are read from its mask tokens. The threshold (grid 0.02 to 0.98) and checkpoint are "
                  "chosen on the PACO val subset; step 0 of a run is the checkpoint with a tuned union threshold.",
        "reason": "user decision 2027-01-02: a published one-pass selector is the baseline the policy must beat",
        "expected_impact": "new baseline runs; no existing run or result changes; headline claims on test only",
    },
    {
        "id": "D57",
        "spec_section": "follow-up study (not part of the submitted paper): scoring of the edits",
        "change": "amends the action scores of D54 / D55; episode, pool, stage A and B training, geometries and test "
                  "rule are unchanged. An edit is scored by the pixels it changes: the node's point plus a learned "
                  "linear map of (mean image-token state over the changed pixels minus that over the whole mask), "
                  "compared by the arm's distance with a fixed query point. Add = that score minus a stop line plus "
                  "a weight on the covered share; remove = a learned scale times (stop line minus the score of the "
                  "cut pixels) plus a weight on the share of the answer cut plus a bias; stop = 0. The stop line is "
                  "a small network of the query and the current answer's mean image-token state and area, 0 on an "
                  "empty answer, so the first pick is scored as before. The moving query point and the second query "
                  "point are dropped. An add that changes no pixel is not an action. Image-token states come from "
                  "the same single LLM pass. Later-step weights start from a least-squares fit to exact gains on "
                  "real training samples, like the temperature and radius.",
        "reason": "user decision 2027-01-02: in the diagnostic (PACO val, development only) edits after the first "
                  "pick gained about 0 on average and were ranked worse than by the checkpoint's own scores. An add "
                  "raises IoU only if on-target / off-target among its new pixels exceeds the current IoU, a remove "
                  "only if that ratio among its cut pixels is below it.",
        "expected_impact": "new scoring and runs; no existing run or result changes; headline claims on test only",
    },
]


def deviation_log_path(cfg: dict) -> Path:
    return runs_root(cfg) / "deviations.jsonl"


def read_deviations(cfg: dict) -> dict[str, dict]:
    path = deviation_log_path(cfg)
    if not path.exists():
        return {}
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return {r["id"]: r for r in records}


def ensure_deviation_log(cfg: dict) -> None:
    path = deviation_log_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = read_deviations(cfg)
    today = dt.date.today().isoformat()
    new = [
        {"id": i, "date": today, "spec_section": sec, "change": change, "reason": "user decision (implementation prompt §2)",
         "expected_impact": "fixes an open point; no silent choice", "status": "approved"}
        for i, sec, change in APPROVED_INTERPRETATIONS if i not in existing
    ]
    new += [dict(d, date=today, status="proposed") for d in PROPOSED_DEVIATIONS if d["id"] not in existing]
    if new:
        with open(path, "a") as f:
            for r in new:
                f.write(json.dumps(r, sort_keys=True) + "\n")


def require_approved(cfg: dict, ids: list[str]) -> None:
    records = read_deviations(cfg)
    pending = [i for i in ids if records.get(i, {}).get("status") != "approved"]
    if pending:
        raise ProtocolError(
            f"deviation(s) {pending} are not approved in {deviation_log_path(cfg)}; set status to 'approved' to proceed")


def v1_gate(cfg: dict, smoke: bool) -> dict:
    # stages after V1 run on a passed gate, or on a failed one only while deviation D2 is approved
    run = resolve_run(cfg, "v1", cfg.get("inputs", {}).get("v1", "latest"), smoke)
    gate = read_json(run / "metrics.json")["gate"]
    note = {"v1_run": run.name, "v1_gate_passed": bool(gate["passed"]), "below_v1_gate": not gate["passed"],
            "v1_part_recall": gate["part_recall"], "v1_feasible_path_coverage": gate.get("feasible_path_coverage")}
    if not gate["passed"] and not smoke:
        require_approved(cfg, ["D2"])
        note["deviation"] = "D2"
    return note
