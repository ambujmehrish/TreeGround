import numpy as np
import pandas as pd
import torch

from test_s2 import box, load_script
from treeground import masks as M
from treeground import tree as T


def flat(*boxes):
    return torch.from_numpy(np.stack(boxes)).reshape(len(boxes), -1).float()


def test_union_and_difference_reach_a_target_no_single_mask_matches():
    tu = load_script("ta_pool_union")
    gt = flat(box(10, 50, 10, 70))[0]
    left, right, far = box(10, 50, 10, 40), box(10, 50, 40, 70), box(70, 90, 80, 100)
    steps = tu.greedy_union(flat(left, right, far), gt, 3)
    assert np.isclose(steps[0], 0.5) and np.isclose(steps[1], 1.0) and np.isclose(steps[2], 1.0)
    assert tu.greedy_union(flat(far), gt, 3) == [0.0, 0.0, 0.0]
    assert tu.greedy_union(torch.zeros(0, 0), gt, 3) == [0.0, 0.0, 0.0]
    whole, lower = box(10, 90, 10, 70), box(50, 90, 10, 70)
    masks = flat(whole, lower, far)
    tree = T.from_parents(np.array([3, 0, 3, -1]))
    assert np.isclose(tu.best_difference(masks, gt, tree, 16), 1.0)
    assert tu.best_difference(masks, gt, T.from_parents(np.array([3, 3, 3, -1])), 16) == 0.0
    row = tu.query_row("q", "part", "im", gt, masks, tree, flat(whole, lower, far, left, right))
    assert np.isclose(row["pool_single"], 0.5) and np.isclose(row["pool_any"], 1.0)
    assert np.isclose(row["full_single"], 0.5) and np.isclose(row["full_union3"], 1.0)


def test_dense_matches_rle_iou_and_summary():
    tu = load_script("ta_pool_union")
    boxes = np.stack([box(10, 50, 10, 40), box(10, 90, 10, 70)])
    rles, gt_rle = M.encode(boxes), M.encode(np.stack([box(10, 50, 10, 70)]))
    d = tu.dense(rles, "cpu")
    single = tu.greedy_union(d, tu.dense(gt_rle, "cpu")[0], 1)[0]
    assert np.isclose(single, M.iou(rles, gt_rle).max())
    df = pd.DataFrame([{"kind": "part", "gt_frac": 0.01, **{c: v for c in tu.COLUMNS}} for v in (0.2, 0.6)]
                      + [{"kind": "part", "gt_frac": 0.01, **{c: 0.3 for c in tu.COLUMNS}, "pool_union3": 0.7,
                          "pool_any": 0.7}])
    res = tu.summarize(df)
    assert res["queries"] == 3 and np.isclose(res["pool_single"]["coverage@0.5"], 1 / 3)
    assert res["missed_by_single"]["queries"] == 2
    assert np.isclose(res["missed_by_single"]["rescued"]["pool_union3"], 0.5)
    assert list(res["by_target_size"]) == ["(0.005, 0.02]"]
