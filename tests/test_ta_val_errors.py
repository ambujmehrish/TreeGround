import numpy as np
import pandas as pd

from test_s2 import box, load_script
from treeground import masks as M
from treeground import tree as T


def test_tree_relation_of_wrong_picks():
    tv = load_script("ta_val_errors")
    # root 6; objects 0 and 1; 2 and 3 are parts of 0; 4 is a sub-part of 2; 5 is a part of 1
    tree = T.from_parents(np.array([6, 6, 0, 0, 2, 1, -1]))
    rel = {(p, b): tv.tree_relation(tree, p, b) for p in range(6) for b in range(6) if p != b}
    assert rel[(0, 2)] == ("ancestor", 1) and rel[(0, 4)] == ("ancestor", 2)
    assert rel[(4, 2)] == ("descendant", 1)
    assert rel[(3, 2)] == ("sibling", 2)
    assert rel[(3, 4)] == ("same_subtree", 3)
    assert rel[(1, 0)] == ("unrelated", 2) and rel[(5, 2)] == ("unrelated", 4)
    chance = tv.chance_shares(tree, 2)
    assert np.isclose(sum(chance.values()), 1.0)
    assert np.isclose(chance["ancestor"], 0.2) and np.isclose(chance["unrelated"], 0.4)


def test_pick_row_and_summary():
    tv = load_script("ta_val_errors")
    rles = M.encode(np.stack([box(10, 90, 10, 70), box(10, 40, 10, 40), box(50, 80, 10, 40)]))
    tree = T.from_parents(np.array([3, 0, 0, -1]))
    areas = M.areas(rles).astype(float)
    ious = np.array([0.2, 0.9, 0.0])
    rows = [tv.pick_row(f"q{i}", "part", "im", np.array(lg), ious, tree, rles, areas)
            for i, lg in enumerate(([0, 5, 1], [5, 0, 1], [0, 1, 5]))]
    assert [r["tree_relation"] for r in rows] == ["correct", "ancestor", "sibling"]
    assert [r["overlap_relation"] for r in rows] == ["correct", "too_big", "elsewhere"]
    res = tv.summarize(pd.DataFrame(rows))
    assert res["covered"] == 3 and res["wrong"] == 2 and np.isclose(res["success_if_covered"], 1 / 3)
    assert res["wrong_pick_tree_relation"] == {"ancestor": 0.5, "sibling": 0.5}
    assert np.isclose(res["chance_tree_relation"]["sibling"], 0.5)
    assert res["by_kind"]["part"]["wrong"] == 2
