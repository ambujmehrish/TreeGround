import numpy as np
import pytest
import torch

from test_episode import cell
from test_s2 import load_script
from treeground import episode as E
from treeground.selector import Selector


@pytest.mark.parametrize("geometry", E.GEOMETRIES)
def test_greedy_steps_match_the_rollout(geometry):
    D = load_script("ta_episode_diag")
    torch.manual_seed(1)
    rng = np.random.default_rng(1)
    for _ in range(5):
        pool = [(rng.random((8, 8)) < 0.4).astype(np.uint8) for _ in range(6)]
        c = cell(pool, [(rng.random((8, 8)) < 0.3).astype(np.uint8)])
        pol = E.EpisodePolicy(Selector(16, 16), 16, geometry, 32, 6.0, True)
        probe, states = torch.randn(16), torch.randn(6, 16)
        E.calibrate(pol, [(probe, states, c)], 0.1)
        ep = E.rollout(pol, probe, states, c, 8, "greedy")
        r = D.greedy_steps(pol, probe, states, c, 8, torch.arange(6.0), 0.01)
        assert len(r["steps"]) == len(ep["actions"]) and np.isclose(r["ious"][-1], ep["iou"])
        assert [s["remove"] for s in r["steps"]] == [x for _, x in ep["actions"]]
        assert np.allclose(np.diff(r["ious"]), [s["gain"] for s in r["steps"]], atol=1e-5)


def test_summary_stop_rule_and_auc():
    D = load_script("ta_episode_diag")
    assert D.auc(np.array([3.0, 1.0, 2.0]), np.array([True, False, True])) == 1.0
    assert D.auc(np.array([1.0, 1.0]), np.array([True, False])) == 0.5
    assert D.auc(np.array([1.0]), np.array([True])) is None

    def s(score, gain, remove=False):
        return {"remove": remove, "score": score, "gain": gain, "best_gain": 0.3, "mean_gain": -0.1, "auc": 0.5,
                "auc_add": None, "auc_add_checkpoint": None}
    rows = [{"image": str(i), "checkpoint_pick": 0.5, "best_node": 0.6, "ious": [0.0, 0.5, 0.7, 0.4],
             "steps": [s(9, 0.5), s(5, 0.2), s(1, -0.3, True)]} for i in range(20)]
    assert [D.stopped(rows[0], t) for t in (0, 1, 5)] == [0.4, 0.7, 0.5]
    out = D.summarize(rows, [0.0, 1.0, 5.0])
    assert np.isclose(out["answer"], 0.4) and np.isclose(out["stop_at_best_point"], 0.7)
    assert np.isclose(out["stop_score_cross_fitted"], 0.7) and out["stop_scores_chosen"] == [1.0]
    assert out["later_adds"]["count"] == 20 and np.isclose(out["later_removes"]["mean_gain"], -0.3)
    assert np.allclose(out["answer_after_steps"][:5], [0.0, 0.5, 0.7, 0.4, 0.4])
    empty = D.summarize([{"image": "a", "checkpoint_pick": 0.5, "best_node": 0.6, "ious": [0.0], "steps": []}], [0.0])
    assert empty["answer"] == 0.0 and empty["score_picks_good_edit"] is None
