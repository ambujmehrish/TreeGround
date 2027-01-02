import numpy as np
import pytest
import torch

from test_s2 import load_script
from treeground import episode as E
from treeground import masks as M
from treeground.run import ProtocolError, load_config
from treeground.selector import Selector


def rect(y0, y1, x0, x1, h=8, w=8):
    m = np.zeros((h, w), np.uint8)
    m[y0:y1, x0:x1] = 1
    return m


def cell(pool, gts):
    c = E.cells(M.encode(np.stack(pool)), M.encode(np.stack(gts)) if gts else [])
    return {k: v.float() for k, v in c.items()}


def pixel_iou(a, b):
    u = np.logical_or(a, b).sum()
    return 1.0 if u == 0 else np.logical_and(a, b).sum() / u


def test_cells_give_exact_gains_and_state_features():
    rng = np.random.default_rng(0)
    pool = [(rng.random((8, 8)) < 0.4).astype(np.uint8) for _ in range(6)]
    gt = (rng.random((8, 8)) < 0.3).astype(np.uint8)
    c = cell(pool, [gt])
    assert np.isclose(float((c["size"] * c["gt"]).sum()), gt.mean())
    st, added, removed = E.State(6, c["masks"].shape[1], "cpu"), np.zeros((8, 8), bool), np.zeros((8, 8), bool)
    for i, remove in [(0, False), (3, False), (1, True), (4, False)]:
        v = E.action_values(c["masks"], c["size"], c["gt"], st)
        ans = added & ~removed
        assert np.isclose(float(v["iou"]), pixel_iou(ans, gt), atol=1e-5)
        for j in range(6):
            assert np.isclose(float(v["add"][j]), pixel_iou((added | pool[j].astype(bool)) & ~removed, gt)
                              - pixel_iou(ans, gt), atol=1e-5)
            assert np.isclose(float(v["remove"][j]), pixel_iou(ans & ~pool[j].astype(bool), gt) - pixel_iou(ans, gt),
                              atol=1e-5)
            assert np.isclose(float(v["covered"][j]), (ans & pool[j].astype(bool)).sum() / max(pool[j].sum(), 1),
                              atol=1e-5)
            assert bool(v["remove_ok"][j]) == (not st.used[j] and (ans & pool[j].astype(bool)).any())
        st.apply(c["masks"], i, remove)
        added, removed = (added, removed | pool[i].astype(bool)) if remove else (added | pool[i].astype(bool), removed)
    empty = cell(pool, [])
    v = E.action_values(empty["masks"], empty["size"], empty["gt"], E.State(6, empty["masks"].shape[1], "cpu"))
    assert float(v["iou"]) == 1.0 and bool((v["add"] == -1).all())


@pytest.mark.parametrize("geometry", E.GEOMETRIES)
def test_geometry_and_policy_start(geometry):
    torch.manual_seed(0)
    u, v = torch.randn(8).double() * 0.4, torch.randn(5, 8).double() * 0.4
    d = E.distance(geometry, u, v)
    assert d.shape == (5,) and bool((d > 0).all()) and float(E.distance(geometry, u, u[None])) < 2e-3
    assert torch.allclose(E.moved(geometry, u, torch.zeros(8).double(), 6.0), u, atol=1e-6)
    far = E.moved(geometry, u, torch.ones(8).double() * 0.2, 6.0)
    assert np.isclose(float(E.distance(geometry, u, far[None])), float((torch.ones(8) * 0.2).norm()), atol=1e-3)
    if geometry == "lorentz":
        o = torch.zeros(8).double()
        assert torch.allclose(E.distance(geometry, o, v), v.norm(dim=-1), atol=1e-4)
    pol = E.EpisodePolicy(Selector(16, 16), 16, geometry, 32, 6.0, True)
    probe, states = torch.randn(16), torch.randn(3, 16)
    u0, w0, _ = pol.points(probe, states)
    assert torch.allclose(u0, w0) and all(torch.allclose(a, u0) for a in pol.step(u0, w0, u0, False))


@pytest.mark.parametrize("geometry", E.GEOMETRIES)
def test_rollout_losses_and_fixed_point(geometry):
    torch.manual_seed(0)
    pool = [rect(0, 4, 0, 4), rect(1, 3, 1, 3), rect(5, 7, 5, 7)]
    c = cell(pool, [rect(0, 4, 0, 4) - rect(1, 3, 1, 3)])
    pol = E.EpisodePolicy(Selector(16, 16), 16, geometry, 32, 6.0, True)
    probe, states = torch.randn(16), torch.randn(3, 16)
    cal = E.calibrate(pol, [(probe, states, c)], 0.1)
    assert cal["temperature"] > 0 and np.isfinite(cal["add_radius"])
    assert np.isclose(float(pol.points(probe, states)[2].norm(dim=-1).mean()), 1.0, atol=1e-4)
    oracle = E.rollout(pol, probe, states, c, 8, "mixed", 0.1, 1.0)
    assert oracle["actions"] == [(0, False), (1, True)] and np.isclose(oracle["iou"], 1.0)
    loss, ep = E.stage_a_loss(pol, probe, states, c, 8, 0.1, 0.5, "squared")
    loss.backward()
    assert np.isfinite(float(loss)) and pol.want.net[0].weight.grad.abs().sum() > 0 and 0 <= ep["iou"] <= 1
    assert len(ep["actions"]) <= 8 and len({i for i, _ in ep["actions"]}) == len(ep["actions"])
    pol.zero_grad()
    loss, _ = E.stage_a_loss(pol, probe, states, c, 8, 0.02, 0.5, "ce")
    loss.backward()
    assert np.isfinite(float(loss)) and pol.want.net[0].weight.grad.abs().sum() > 0
    gains, ok = torch.tensor([0.5, 0.0, -0.2, 0.3]).double(), torch.tensor([True, True, True, False])
    at_target = E.ce_fit(gains / 0.02, gains, ok, 0.02)
    assert at_target < E.ce_fit(gains / 0.02 + torch.tensor([0.0, 3.0, 0.0, 0.0]), gains, ok, 0.02)
    assert float(E.ce_fit(torch.tensor([30.0, -30.0, -30.0, 99.0]).double(), gains, ok, 0.02)) < 1e-6
    none = torch.tensor([-1.0, -1.0, -1.0, -1.0]).double()
    assert float(E.ce_fit(torch.full((4,), -30.0).double(), none, ok, 0.02)) < 1e-6
    pol.zero_grad()
    loss, ep = E.stage_b_loss(pol, probe, states, c, 8, 4)
    loss.backward()
    assert np.isfinite(float(loss)) and 0 <= ep["greedy_iou"] <= 1
    capped = E.rollout(pol, probe, states, c, 1, "sample")
    assert len(capped["actions"]) <= 1
    addonly = E.EpisodePolicy(Selector(16, 16), 16, geometry, 32, 6.0, False)
    assert not any(r for _, r in E.rollout(addonly, probe, states, c, 8, "sample")["actions"])

    class Exact(E.EpisodePolicy):
        def scores(self, u, w, v, tau, vals):
            ok = torch.cat([vals["add_ok"], vals["remove_ok"]])
            return torch.cat([vals["add"], vals["remove"]]).double() / 0.1, ok
    exact = Exact(Selector(16, 16), 16, geometry, 32, 6.0, True)
    ep = E.rollout(exact, probe, states, c, 8, "greedy", 0.1)
    assert ep["actions"] == [(0, False), (1, True)] and np.isclose(ep["iou"], 1.0) and float(ep["fit"]) < 1e-12
    assert ep["trace"][-1]["stop"] and ep["trace"][-1]["best_gain"] <= 0


def test_training_script_settings_and_stats(monkeypatch):
    for v in ("TG_CACHE", "TG_DATA", "TG_ROOT", "TG_RUNS", "TG_SLURM_ACCOUNT"):
        monkeypatch.setenv(v, "/x")
    te = load_script("ta_episode_train")
    names = {}
    for name in ("a_flat", "a_lorentz", "a_flat_pilot", "a_lorentz_pilot"):
        cfg = load_config(te.ROOT / "configs" / f"ta_episode_{name}.yaml")
        e, c = te.settings(cfg)
        names[name] = te.stage(cfg)
        assert c["variant"] == "pool_soft_fam" and c["steps"] == (200 if "pilot" in name else 3000)
    ce = load_config(te.ROOT / "configs" / "ta_episode_a_lorentz_ce_pilot.yaml")
    e, _ = te.settings(ce)
    assert te.stage(ce) == "ta_episode_a_lorentz_ce_pilot" and e["lam"] == 0.02 and te.deviations(e) == ["D54", "D55"]
    assert names == {"a_flat": "ta_episode_a_flat", "a_lorentz": "ta_episode_a_lorentz",
                     "a_flat_pilot": "ta_episode_a_flat_pilot", "a_lorentz_pilot": "ta_episode_a_lorentz_pilot"}
    cfg = load_config(te.ROOT / "configs" / "ta_episode.yaml")
    cfg["ta_episode"].update(stage="B")
    with pytest.raises(ProtocolError):
        te.settings(cfg)
    cfg["ta_episode"].update(stage="A", remove=False)
    assert te.stage(cfg) == "ta_episode_a_flat_addonly"
    cfg["ta_episode"]["stage"] = "mock"
    with pytest.raises(ProtocolError):
        te.settings(cfg)
    ep = {"iou": 0.6, "actions": [(0, False), (2, True)], "move": 0.1,
          "trace": [{"p_stop": 0.1, "best_gain": 0.5, "stop": False, "gain": 0.5},
                    {"p_stop": 0.2, "best_gain": 0.1, "stop": False, "gain": -0.1},
                    {"p_stop": 0.9, "best_gain": 0.2, "stop": True, "gain": 0.0}]}
    sums = {k: 0.0 for k in te.STAT_KEYS}
    for k, v in te.episode_stats(ep, 3).items():
        sums[k] += v
    row = te.stat_row(sums)
    assert row["length_several_targets"] == 2 and row["early_stop"] == 1.0 and row["wasted_per_action"] == 0.5
    assert row["removes"] == 1 and np.isclose(row["p_stop_step2"], 0.9) and row["length_one_target"] == 0
    index = {"k": [{"qid": "a", "kind": "referring", "text": "x <SEL>", "rles": [1, 2]},
                   {"qid": "b", "kind": "referring", "text": "y <SEL>", "rles": []}]}
    from types import SimpleNamespace
    items = [SimpleNamespace(key="k", absent=False, queries=[])]
    assert te.add_uncovered(items, index) == 1 and items[0].queries[0].qid == "a"


def test_selector_labels_and_union():
    enc = lambda ms: M.encode(np.stack(ms))  # noqa: E731
    left, right, both = rect(0, 4, 0, 2), rect(0, 4, 2, 4), rect(0, 4, 0, 4)
    pool = enc([rect(0, 4, 0, 1), rect(0, 4, 1, 2), rect(0, 4, 2, 3), rect(6, 8, 6, 8)])
    assert E.pool_labels(pool, []).tolist() == [False] * 4
    assert E.pool_labels(pool, enc([rect(6, 8, 6, 8)])).tolist() == [False, False, False, True]
    assert E.pool_labels(pool, enc([left])).tolist() == [True, True, False, False]
    assert E.pool_labels(pool, enc([both])).tolist() == [True, True, True, False]
    assert E.pool_labels(pool, enc([rect(6, 8, 6, 8), rect(6, 8, 0, 2)])) is None
    assert E.pool_labels(enc([left, right, both]), enc([both])).tolist() == [True, True, True]
    c = cell([left, right, rect(6, 8, 6, 8)], [both])
    ious, size = E.union_ious(torch.tensor([2.0, 0.0, -2.0]), c, torch.tensor([0.05, 0.5, 0.7, 0.95]))
    assert size.tolist() == [3, 2, 1, 0] and np.allclose(ious, [16 / 20, 1.0, 0.5, 0.0])
    empty = cell([left], [])
    assert E.union_ious(torch.tensor([0.0]), empty, torch.tensor([0.4, 0.9]))[0].tolist() == [0.0, 1.0]


def test_selector_stage(monkeypatch):
    from treeground.tree_attn import ScaledSelector
    for v in ("TG_CACHE", "TG_DATA", "TG_ROOT", "TG_RUNS", "TG_SLURM_ACCOUNT"):
        monkeypatch.setenv(v, "/x")
    te = load_script("ta_episode_train")
    for name, steps in (("selector", 3000), ("selector_pilot", 200)):
        cfg = load_config(te.ROOT / "configs" / f"ta_episode_{name}.yaml")
        e, c = te.settings(cfg)
        assert te.stage(cfg) == f"ta_episode_{name}" and c["steps"] == steps and te.deviations(e) == ["D54", "D56"]
    torch.manual_seed(0)
    head = ScaledSelector(16, 16, 4)
    sel = E.PoolSelector(head)
    probe, states = torch.randn(16), torch.randn(3, 16)
    assert torch.allclose(sel(probe, states), head.scores(head.queries(probe), head.nodes(states)))
    c = cell([rect(0, 4, 0, 4), rect(1, 3, 1, 3), rect(5, 7, 5, 7)], [rect(0, 4, 0, 4)])
    labels = torch.tensor([True, False, False])
    opt = torch.optim.Adam(sel.parameters(), 1e-2)
    for _ in range(60):
        opt.zero_grad()
        loss, row = te.selector_loss(sel, probe, states, c, labels, 1)
        loss.backward()
        opt.step()
    assert row["iou"] == 1.0 and row["length"] == 1 and set(row) <= set(te.STAT_KEYS)
    assert not torch.allclose(sel.head.g.net[0].weight, head.g.net[0].weight)
    k = len(te.THRESHOLDS)
    rows = [{"iou": [0.0] * 10 + [0.8] * (k - 10), "length": list(range(k))}, {"iou": 0.0, "length": 0}]
    res = te.at_best_threshold(rows)
    assert res["threshold"] == 0.22 and rows[0] == {"iou": 0.8, "length": 10.0} and rows[1]["iou"] == 0.0
    assert np.isclose(max(res["mean_iou_by_threshold"]), 0.4)


def test_iou_rule_for_changed_pixels():
    rng = np.random.default_rng(3)
    for _ in range(50):
        ans, m, gt = (rng.random((8, 8)) < p for p in (0.4, 0.3, 0.4))
        j = pixel_iou(ans, gt)
        new, cut = m & ~ans, m & ans
        if new.any():
            hit, miss = (new & gt).sum(), (new & ~gt).sum()
            assert (pixel_iou(ans | m, gt) > j + 1e-12) == (hit > j * miss + 1e-9)
        if cut.any():
            hit, miss = (cut & gt).sum(), (cut & ~gt).sum()
            assert (pixel_iou(ans & ~m, gt) > j + 1e-12) == (hit < j * miss - 1e-9)


def region_cell(pool, gts, tokens, grid=(4, 4)):
    c = E.cells(M.encode(np.stack(pool)), M.encode(np.stack(gts)) if gts else [], grid)
    return {**{k: v if v.dtype == torch.int64 else v.float() for k, v in c.items()}, "image": tokens}


def test_cell_features_are_region_means():
    rng = np.random.default_rng(0)
    pool = [(rng.random((10, 14)) < 0.4).astype(np.uint8) for _ in range(5)]
    tokens = torch.randn(12, 3)
    c = region_cell(pool, [pool[0]], tokens, (3, 4))
    f = E.cell_features(c, tokens)
    grid = ((np.arange(10) * 3 // 10)[:, None] * 4 + np.arange(14) * 4 // 14)
    mean, area = E.region_mean(c["masks"], c["size"], f)
    for m, got, a in zip(pool, mean, area):
        assert np.allclose(tokens.numpy()[grid][m.astype(bool)].mean(0), got, atol=1e-5)
        assert np.isclose(float(a), m.mean(), atol=1e-6)


@pytest.mark.parametrize("geometry", E.GEOMETRIES)
def test_region_policy(geometry):
    torch.manual_seed(0)
    pool = [rect(0, 4, 0, 4), rect(1, 3, 1, 3), rect(5, 7, 5, 7), rect(0, 4, 0, 4)]
    c = region_cell(pool, [rect(0, 4, 0, 4) - rect(1, 3, 1, 3)], torch.randn(16, 16))
    sel = Selector(16, 16)
    pol = E.RegionPolicy(sel, 16, geometry, 32, 6.0, True)
    probe, states = torch.randn(16), torch.randn(4, 16)
    cal = E.calibrate(pol, [(probe, states, c)], 0.02)
    assert cal["second_step_samples"] == 1 and cal["remove_scale"] >= E.MIN_REMOVE_SCALE
    torch.nn.init.normal_(pol.shift.weight, std=0.1)
    torch.nn.init.normal_(pol.line[-1].weight, std=0.1)

    def scores(st):
        vals = E.action_values(c["masks"], c["size"], c["gt"], st)
        return pol.action_scores(pol.begin(probe, states, c), vals, st)
    st = E.State(4, c["masks"].shape[1], "cpu")
    s0, ok0 = scores(st)
    u, _, v = pol.points(probe, states)
    first = (pol.radius(probe)[0].double() - E.distance(geometry, u, v)) / pol.log_temp.exp()
    assert torch.allclose(s0[:4], first, atol=1e-4) and ok0.tolist() == [True] * 4 + [False] * 4
    st.apply(c["masks"], 0, False)
    s1, ok1 = scores(st)
    line = pol.stop_line(pol.begin(probe, states, c), st.answer())
    assert float(line.detach()) != 0 and np.isclose(float(s1[2] + line), float(s0[2]), atol=1e-4)
    assert ok1.tolist() == [False, False, True, False, False, True, False, True]
    flipped = {**c, "gt": 1 - c["gt"]}
    assert E.rollout(pol, probe, states, c, 8, "greedy")["actions"] \
        == E.rollout(pol, probe, states, flipped, 8, "greedy")["actions"]
    loss, _ = E.stage_a_loss(pol, probe, states, c, 8, 0.02, 1.0, "ce")
    loss.backward()
    for p in (pol.want.net[0].weight, pol.node.net[0].weight, pol.shift.weight, pol.line[0].weight, pol.answer.weight):
        assert p.grad.abs().sum() > 0
    opt = torch.optim.Adam(pol.parameters(), 3e-3)
    for _ in range(300):
        opt.zero_grad()
        loss, _ = E.stage_a_loss(pol, probe, states, c, 8, 0.02, 0.5, "ce")
        loss.backward()
        opt.step()
    assert np.isclose(E.rollout(pol, probe, states, c, 8, "greedy")["iou"], 1.0)
    loss, _ = E.stage_b_loss(pol, probe, states, c, 8, 4)
    assert np.isfinite(float(loss.detach()))


def test_region_stage(monkeypatch):
    from types import SimpleNamespace
    for v in ("TG_CACHE", "TG_DATA", "TG_ROOT", "TG_RUNS", "TG_SLURM_ACCOUNT"):
        monkeypatch.setenv(v, "/x")
    te = load_script("ta_episode_train")
    for g in E.GEOMETRIES:
        cfg = load_config(te.ROOT / "configs" / f"ta_episode_a_{g}_ce_region_pilot.yaml")
        e, _ = te.settings(cfg)
        assert te.stage(cfg) == f"ta_episode_a_{g}_ce_region_pilot" and te.deviations(e) == ["D54", "D55", "D57"]
        assert isinstance(E.build_policy(e, Selector(16, 16), 16), E.RegionPolicy)
    d = load_config(te.ROOT / "configs" / "ta_episode_diag_region.yaml")
    assert te.is_region(d["ta_episode"]) and d["ta_episode_diag"]["good_gain"] == 0.01
    cfg["ta_episode"]["scoring"] = "mock"
    with pytest.raises(ProtocolError):
        te.settings(cfg)
    src = SimpleNamespace(merge=2, processor=SimpleNamespace(image_token_id=9))
    seq = SimpleNamespace(image_grid_thw=torch.tensor([[1, 4, 8]]), input_ids=torch.tensor([1, 2] + [9] * 8 + [3]))
    c = te.episode_cells(M.encode(np.stack([rect(0, 4, 0, 4)])), [], src, seq, True)
    hidden = torch.arange(22.0).reshape(2, 11, 1)
    got = te.to_device(c, "cpu", SimpleNamespace(hidden={3: hidden}), 1, 3)["image"]
    assert got[:, 0].tolist() == [float(11 + 2 + i) for i in range(8)]
    seq.input_ids = seq.input_ids[1:3]
    with pytest.raises(ProtocolError):
        te.episode_cells(M.encode(np.stack([rect(0, 4, 0, 4)])), [], src, seq, True)
