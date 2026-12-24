import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from treeground import cone as CN
from treeground import hyperbolic as H
from treeground import tree as T
from treeground.sampling import StepTarget

ROOT = Path(__file__).resolve().parents[1]
ONE = torch.tensor(1.0, dtype=torch.float64)


def head(kind, **kw):
    torch.manual_seed(0)
    return CN.ConeHead(16, 16, kind, 0.1, math.radians(60), 6.0, d_out=8, **kw)


def points(h, n, seed):
    g = torch.Generator().manual_seed(seed)
    return h.points(torch.randn(n, 9, generator=g, dtype=torch.float64) * 2)


def test_lorentz_matches_the_reference_module():
    h = head("lorentz")
    x, y = points(h, 5, 1), points(h, 7, 2)
    ext = h.exterior(x, y)
    for i in range(5):
        ref = H.exterior_angle(x[i:i + 1].expand(7, -1), y, ONE)
        assert torch.allclose(ext[i], ref, atol=1e-9)
    assert torch.allclose(h.aperture(x), H.half_aperture(x, ONE, 0.1), atol=1e-12)
    assert torch.allclose(h.radius(x), H.dist0(x, ONE), atol=1e-12)


def test_euclid_matches_the_vector_angle():
    h = head("euclid")
    x, y = points(h, 4, 3), points(h, 6, 4)
    ext = h.exterior(x, y)
    for i in range(4):
        d = y - x[i]
        cos = (d @ x[i]) / (d.norm(dim=-1) * x[i].norm())
        assert torch.allclose(ext[i], torch.acos(cos), atol=1e-9)
    assert torch.allclose(h.aperture(x), torch.asin(0.2 / x.norm(dim=-1)), atol=1e-12)
    assert torch.allclose(h.radius(x), x.norm(dim=-1), atol=1e-12)


@pytest.mark.parametrize("kind", CN.KINDS)
def test_radius_bounds_keep_every_cone_defined(kind):
    h = head(kind)
    raw = torch.zeros(3, 9, dtype=torch.float64)
    raw[:, 0] = 1.0
    raw[:, -1] = torch.tensor([-50.0, 0.0, 50.0])
    rho = h.radius(h.points(raw))
    assert torch.allclose(rho[0], torch.tensor(h.r_min, dtype=torch.float64), atol=1e-9)
    assert torch.allclose(rho[2], torch.tensor(h.r_max, dtype=torch.float64), atol=1e-9)
    assert h.r_min < float(rho[1]) < h.r_max
    ap = h.aperture(h.points(raw))
    assert float(ap[0]) == pytest.approx(math.radians(60), abs=1e-9) and bool((ap[1:] < ap[0]).all())
    with pytest.raises(ValueError):
        CN.ConeHead(16, 16, kind, 0.1, math.radians(60), h.r_min)
    with pytest.raises(ValueError):
        CN.ConeHead(16, 16, "poincare", 0.1, math.radians(60), 6.0)


@pytest.mark.parametrize("kind", CN.KINDS)
def test_a_point_farther_out_on_the_axis_is_inside_and_one_nearer_is_outside(kind):
    h = head(kind)
    raw = torch.zeros(3, 9, dtype=torch.float64)
    raw[:, 0] = 1.0
    raw[:, -1] = torch.tensor([0.0, 2.0, -5.0])
    x = h.points(raw)
    m = h.margins(x[:1], x[1:])[0]
    assert float(m[0]) > 0 and float(m[1]) < 0
    side = torch.zeros(1, 9, dtype=torch.float64)
    side[0, 1], side[0, -1] = 1.0, 2.0
    assert float(h.margins(x[:1], h.points(side))[0, 0]) < 0
    assert h.scores(x[:1], x[1:]).dtype == torch.float32
    assert torch.allclose(head(kind, scale_init=4.0).scores(x[:1], x[1:]).double(), 4.0 * h.margins(x[:1], x[1:]),
                          atol=1e-6)


def test_nested_gives_way_to_an_ancestor_inside_the_cone():
    anc = torch.zeros(4, 4, dtype=torch.bool)
    anc[1, 0] = anc[2, 0] = anc[2, 1] = True
    lg = torch.tensor([[2.0, 3.0, 1.0, 5.0], [-1.0, 3.0, 4.0, 5.0], [-1.0, -2.0, 0.5, -3.0]])
    out = CN.nested(lg, anc)
    assert out[0].tolist() == [2.0, -2.0, -3.0, 5.0]
    assert out[1].tolist() == [-1.0, 3.0, -3.0, 5.0]
    assert out[2].tolist() == lg[2].tolist()
    assert torch.equal(CN.nested(lg, torch.zeros_like(anc)), lg)


def test_descendants_of_a_positive_are_exempt():
    tree = T.from_parents(np.array([5, 0, 1, 0, 5, -1]))
    steps = [StepTarget(np.array([0]), np.array([4])), StepTarget(np.array([1]), np.zeros(0, np.int64)),
             StepTarget(np.zeros(0, np.int64), np.array([3]))]
    out = [CN.exempt_descendants(st, tree) for st in steps]
    assert out[0].pos.tolist() == [0] and out[0].ignore.tolist() == [1, 2, 3, 4]
    assert out[1].ignore.tolist() == [2] and out[2].ignore.tolist() == [3]
    assert steps[0].ignore.tolist() == [4]


@pytest.mark.parametrize("kind", CN.KINDS)
def test_level_terms_reach_direction_and_radius(kind):
    h = head(kind)
    states = torch.randn(6, 16, generator=torch.Generator().manual_seed(5))
    tree = T.from_parents(np.array([6, 0, 1, 0, 6, 6, -1]))
    assert CN.level_terms(h, states, (2,), tree, 0.05, 0.1) == []
    assert CN.level_terms(h, states, (4, 3), tree, 0.05, 0.1) == []        # not a descendant: no term
    (loss,) = CN.level_terms(h, states, (0, 3), tree, 0.05, 0.1)
    assert float(loss) > 0
    loss.backward()
    last = h.g.net[-1].weight.grad
    assert last[:-1].abs().sum() > 0 and last[-1].abs().sum() > 0


def test_cone_variants_are_registered_with_their_deviation():
    spec = importlib.util.spec_from_file_location("ta_train_cone", ROOT / "scripts" / "ta_train.py")
    tat = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tat)
    for v, kind in (("pool_cone_lorentz", "lorentz"), ("pool_cone_euclid", "euclid")):
        assert tat.CONE[v] == kind and tat.is_pool(v) and tat.node_mode(v) == "soft" and v in tat.VARIANTS
        assert tat.deviations(v) == ["D10", "D21", "D41", "D43", "D52", "D44"]
    assert "D52" not in tat.deviations("pool_soft_fam")
    with pytest.raises(Exception):
        tat.Readout(64, [4], 5, None, False, None, (0.1, 1.0), {"kind": "lorentz"})


def test_arms_share_the_aperture_and_agree_near_the_origin():
    lor, euc = head("lorentz"), head("euclid")
    norm = 0.2 / math.sin(math.radians(60))
    assert euc.r_min == pytest.approx(norm) and lor.r_min == pytest.approx(math.asinh(norm))
    x = torch.tensor([[1e-3, 0.0, 0.0], [1e-3, 2e-3, 0.0], [3e-3, -1e-3, 2e-3]], dtype=torch.float64)
    assert torch.allclose(lor.exterior(x[:1], x[1:]), euc.exterior(x[:1], x[1:]), atol=1e-5)
    assert torch.allclose(lor.aperture(x * 300), euc.aperture(x * 300))


class Indexed:
    def nodes(self, z):
        return z

    def queries(self, h):
        return h

    def scores(self, q, e):
        return torch.arange(e.shape[0], dtype=torch.float32)[None]


@pytest.mark.parametrize("exempt", [False, True])
def test_batch_terms_exempts_descendants_for_image_and_text_terms(monkeypatch, exempt):
    spec = importlib.util.spec_from_file_location("v2_cone", ROOT / "scripts" / "v2_train_eval.py")
    v2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v2)
    seen = []
    monkeypatch.setattr(v2, "selection_loss", lambda pos, neg, gamma: (
        seen.append((sorted(pos.int().tolist()), sorted(neg.int().tolist()))) or (pos.sum() * 0, None, None)))
    parents = np.array([4, 0, 1, 4, -1])                                    # 0 > 1 > 2, 3 apart
    none = np.array(["", "", "", ""], dtype=object)

    def rec(labels):
        r = v2.ImageRec("s", "k", torch.zeros(4, 2), T.from_parents(parents), np.array(labels, dtype=object), none,
                        np.zeros(4, bool))
        r.queries = [v2.QRec("q", "object", torch.zeros(1, 2), [StepTarget(np.array([0]), np.zeros(0, np.int64))])]
        return r

    stats = {k: 0 for k in ["terms_object", "terms_text", "empty_negatives", "shortfall_in_image",
                            "shortfall_cross", "chain_topup"]}
    batch = [(rec(["", "", "", ""]), False), (rec(["", "mug:handle", "", ""]), True)]
    v2.batch_terms(Indexed(), batch, {"mug:handle": torch.zeros(2)}, np.random.default_rng(0), "cpu", 2.0, stats,
                   exempt)
    image, text = seen
    assert image[0] == [0] and text[0] == [5]
    assert image[1] == ([3, 4, 5, 6, 7] if exempt else [1, 2, 3, 4, 5, 6, 7])
    assert text[1] == ([0, 1, 2, 3, 4, 7] if exempt else [0, 1, 2, 3, 4, 6, 7])
