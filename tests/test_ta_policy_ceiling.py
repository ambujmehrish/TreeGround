import numpy as np
import pandas as pd
import torch

from test_s2 import box, load_script
from treeground import tree as T


def flat(*boxes):
    return torch.from_numpy(np.stack(boxes)).reshape(len(boxes), -1).float()


def scene():
    # 0 object, 1 upper half, 2 lower half, 3 left quarter of the upper half, 4 unrelated
    masks = flat(box(10, 90, 10, 70), box(10, 50, 10, 70), box(50, 90, 10, 70), box(10, 50, 10, 25),
                 box(60, 90, 80, 100))
    return masks, T.from_parents(np.array([5, 0, 0, 1, 5, -1]))


def test_actions_move_join_and_subtract():
    tp = load_script("ta_policy_ceiling")
    masks, tree = scene()
    assert tp.candidates(tree, (1, (), ()), "zoom_out").tolist() == [0]
    assert tp.candidates(tree, (0, (), ()), "zoom_out").tolist() == []
    assert tp.candidates(tree, (0, (), ()), "zoom_in").tolist() == [1, 2]
    assert tp.candidates(tree, (0, (), (1,)), "narrow").tolist() == [2, 3]
    assert tp.candidates(tree, (1, (), ()), "widen").tolist() == [2]
    assert tp.candidates(tree, (0, (), ()), "widen").tolist() == [4]
    assert tp.apply((1, (2,), ()), "zoom_out", 0) == (0, (), ())
    assert tp.apply((1, (), ()), "widen", 2) == (1, (2,), ())
    assert torch.equal(tp.answer(masks, (1, (2,), ())), masks[0])
    assert torch.equal(tp.answer(masks, (0, (), (2,))), masks[1])


def test_search_finds_the_level_fix_and_the_composition():
    tp = load_script("ta_policy_ceiling")
    masks, tree = scene()
    scores = np.array([0.1, 0.9, 0.5, 0.2, 0.0])
    r = tp.search(tree, scores, masks, masks[0], 1, 3, False)
    assert np.isclose(r["iou"][0], 0.5) and np.isclose(r["iou"][1], 1.0) and r["seq"] in ("zoom_out", "widen")
    right = flat(box(10, 50, 25, 70))[0]
    r = tp.search(tree, scores, masks, right, 1, 3, False)
    assert np.isclose(r["iou"][1], 1.0) and r["seq"] == "narrow"
    r = tp.search(tree, np.array([0.9, 0.1, 0.5, 0.2, 0.0]), masks, masks[1], 0, 3, False)
    assert np.isclose(r["iou"][1], 1.0) and r["seq"] == "narrow"
    assert np.isclose(tp.search(tree, np.array([0.9, 0.1, 0.5, 0.2, 0.0]), masks, masks[1], 0, 3, True)["iou"][1], 1.0)
    r = tp.search(tree, scores, masks, masks[4], 4, 3, False)
    assert r["iou"] == [1.0, 1.0, 1.0, 1.0] and r["seq"] == ""
    row = tp.query_row("q", "part", "im", tree, scores, masks, masks[0], 1.0)
    assert np.isclose(row["start_iou"], 0.5) and np.isclose(row["score_iou_3"], 1.0)
    res = tp.summarize(pd.DataFrame([row]))
    assert res["score"]["wrong_to_right"] == 0.0 and res["score"]["improved"] == 1.0
    assert res["start"]["success@0.5"] == 1.0 and list(res["by_start"]) == ["right"]
