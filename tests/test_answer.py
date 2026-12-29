import numpy as np
import pytest
import torch

from treeground import answer as AN
from treeground import masks as M


def random_masks(rng, n=7, h=24, w=30):
    masks = rng.random((n, h, w)) < 0.35
    masks[0] = False
    masks[1, :12] = True
    gt = np.zeros((h, w), bool)
    gt[:12, :15] = True
    return masks, gt


def test_reward_tables_match_pixel_counting():
    masks, gt = random_masks(np.random.default_rng(0))
    r = AN.reward_tables(M.encode(masks), M.encode(gt)[0])
    for i in range(len(masks)):
        assert np.isclose(r["stop"][i], AN.mask_iou(masks[i], gt), atol=1e-6)
        for j in range(len(masks)):
            assert np.isclose(r["join"][i, j], AN.mask_iou(masks[i] | masks[j], gt), atol=1e-6)
            assert np.isclose(r["sub"][i, j], AN.mask_iou(masks[i] & ~masks[j], gt), atol=1e-6)
    rles = M.encode(masks)
    assert np.isclose(AN.mask_iou(AN.answer_mask(rles, 2, 1, 3), gt), r["join"][2, 3], atol=1e-6)
    assert np.isclose(AN.mask_iou(AN.answer_mask(rles, 2, 2, 3), gt), r["sub"][2, 3], atol=1e-6)
    assert np.isclose(AN.mask_iou(AN.answer_mask(rles, 2, 0, -1), gt), r["stop"][2], atol=1e-6)


@pytest.mark.parametrize("geometry", AN.GEOMETRIES)
def test_policy_starts_at_stop_and_objective_is_exact(geometry):
    torch.manual_seed(0)
    n, d = 6, 32
    pol = AN.AnswerPolicy(d, geometry, 16, 24, 4.0, 6.0, 0.2)
    probe, states, first = torch.randn(d), torch.randn(n, d), torch.randn(n, requires_grad=True)
    lp1, lp2, lp3 = pol(probe, states, first)
    assert lp3.shape == (n, 2, n) and torch.isinf(lp3[2, 0, 2]) and torch.isinf(lp3[2, 1, 2])
    assert torch.allclose(lp3.exp().sum(-1), torch.ones(n, 2, dtype=torch.float64))
    assert torch.allclose(lp2.exp()[:, 0], torch.full((n,), np.e ** 4 / (np.e ** 4 + 2), dtype=torch.float64))
    i, o, j = AN.greedy(lp1, lp2, lp3)
    assert (i, o, j) == (int(first.argmax()), 0, -1)
    r = {k: torch.rand(*s, dtype=torch.float64) for k, s in (("stop", (n,)), ("join", (n, n)), ("sub", (n, n)))}
    q, v, J = AN.values(lp1, lp2, lp3, r)
    p1, p2, p3 = lp1.exp(), lp2.exp(), lp3.exp()
    enum = sum(p1[a] * p2[a, 0] * r["stop"][a] for a in range(n)) + sum(
        p1[a] * p2[a, o + 1] * p3[a, o, b] * (r["join"], r["sub"])[o][a, b]
        for a in range(n) for o in range(2) for b in range(n) if b != a)
    assert torch.isclose(J, enum)
    J.backward()
    assert torch.allclose(first.grad.double(), (p1 * (v - J)).detach(), atol=1e-6)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in pol.parameters())


def test_sampled_gradient_estimates_the_exact_one():
    torch.manual_seed(1)
    n, d = 5, 16
    pol = AN.AnswerPolicy(d, "flat", 8, 12, 0.0, 6.0, 0.5)
    probe, states = torch.randn(d), torch.randn(n, d)
    r = {k: torch.rand(*s, dtype=torch.float64) for k, s in (("stop", (n,)), ("join", (n, n)), ("sub", (n, n)))}
    first = torch.randn(n, requires_grad=True)
    exact = torch.autograd.grad(-AN.values(*pol(probe, states, first), r)[2], first)[0]
    est = torch.autograd.grad(AN.sampled_loss(*pol(probe, states, first), r, 200000), first)[0]
    assert (est - exact).abs().max() < 0.01


def test_lorentz_move_and_distance():
    torch.manual_seed(2)
    v = torch.randn(4, 8, dtype=torch.float64) * 0.5
    zero = torch.zeros(4, 2, 8, dtype=torch.float64)
    d0 = AN.lorentz_distance(v, zero)
    x0, xs = AN.lorentz_point(v)
    ref = torch.acosh((x0 @ x0.T - xs @ xs.T).clamp(min=1 + 1e-7))
    assert torch.allclose(d0[:, 0], ref, atol=1e-6) and torch.allclose(d0[:, 1], ref, atol=1e-6)
    delta = torch.randn(4, 2, 8, dtype=torch.float64) * 0.3
    moved = AN.lorentz_distance(v, delta)
    assert torch.isfinite(moved).all()
    origin = torch.zeros(1, 8, dtype=torch.float64)
    step = torch.randn(1, 2, 8, dtype=torch.float64)
    both = torch.cat([origin, step[0, :1]])
    d = AN.lorentz_distance(both, torch.cat([step, torch.zeros(1, 2, 8, dtype=torch.float64)]))
    assert d[0, 0, 1] < 1e-3
    small = v * 0.02
    assert torch.allclose(AN.lorentz_distance(small, delta * 0.02), AN.flat_distance(small, delta * 0.02),
                          rtol=1e-2, atol=1e-3)
    assert torch.allclose(AN.clip_norm(torch.tensor([[30.0, 40.0]]), 5.0).norm(), torch.tensor(5.0))
