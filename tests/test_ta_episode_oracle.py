import numpy as np
import torch

from test_s2 import load_script
from treeground import masks as M
from treeground import several as SV
from treeground.data import paco


def rect(y0, y1, x0, x1, h=8, w=8):
    m = np.zeros((h, w), np.uint8)
    m[y0:y1, x0:x1] = 1
    return m


def flat(*ms):
    return torch.from_numpy(np.stack(ms)).reshape(len(ms), -1).float()


def test_greedy_gain_adds_until_no_gain_and_shows_the_trap():
    eo = load_script("ta_episode_oracle")
    gt = flat(np.maximum(rect(0, 2, 0, 2), rect(6, 8, 6, 8)))[0]
    pool = flat(rect(0, 2, 0, 2), rect(6, 8, 6, 8), rect(3, 5, 3, 5))
    assert np.allclose(eo.greedy_gain(pool, gt, 8), [0.5, 1.0])
    assert eo.greedy_gain(pool[2:], gt, 8) == [] and eo.greedy_gain(pool[:0], gt, 8) == []
    assert eo.at([0.5, 1.0], 1) == 0.5 and eo.at([0.5, 1.0], 8) == 1.0 and eo.at([], 3) == 0.0
    assert np.allclose(eo.greedy_gain(pool, gt, 1), [0.5])
    part = flat(rect(0, 4, 0, 2))[0]
    big, a, b = rect(0, 5, 0, 2), rect(0, 2, 0, 2), rect(2, 4, 0, 2)
    row = eo.single_row("q", "part", part, flat(big, a, b), eo.cells(flat(big, a, b)))
    assert np.isclose(row["single"], 0.8) and np.isclose(row["greedy"], 0.8) and row["adds"] == 1
    assert np.isclose(row["best_union2"], 1.0) and row["trap"] and not row["minus_better"]
    ring = flat(rect(0, 4, 0, 4) - rect(1, 3, 1, 3))[0]
    pool = flat(rect(0, 4, 0, 4), rect(1, 3, 1, 3))
    row = eo.single_row("q", "part", ring, pool, eo.cells(pool))
    assert np.isclose(row["add_remove"], 1.0) and row["removes"] == 1 and np.isclose(row["cells"], 1.0)
    assert np.isclose(row["greedy"], 0.75)
    cell, sizes = eo.cells(pool)
    assert sorted(sizes.tolist()) == [4.0, 12.0] and int((cell < 0).sum()) == 48
    cross = flat(rect(0, 4, 0, 2), rect(0, 2, 0, 4))
    corner = flat(rect(0, 2, 0, 2))[0]
    assert np.isclose(eo.cell_ceiling(*eo.cells(cross), corner), 1.0)
    assert np.isclose(eo.at(eo.add_remove(cross, corner, 8)[0], 8), 0.5)
    assert eo.add_remove(cross[:0], corner, 8) == ([], 0) and eo.cell_ceiling(*eo.cells(cross[:0]), corner) == 0.0
    assert np.isclose(row["best_minus"], 1.0) and row["minus_better"] and not row["trap"]
    assert eo.best_pairs(flat(big), part) == (0.0, 0.0)


def test_several_targets_and_row():
    eo = load_script("ta_episode_oracle")
    def rle(m):
        return M.encode(m[None])[0]
    img = paco.PacoImage(1, "f.jpg", 8, 8, not_exhaustive={"bowl"})
    img.objects = [paco.Obj(1, "mug", rle(rect(0, 3, 0, 3))), paco.Obj(2, "mug", rle(rect(5, 8, 5, 8))),
                   paco.Obj(3, "bowl", rle(rect(0, 2, 5, 7))), paco.Obj(4, "bowl", rle(rect(3, 5, 5, 7))),
                   paco.Obj(5, "knife", rle(rect(6, 8, 0, 2)))]
    img.parts = [paco.Part(10, 1, "mug", "handle", rle(rect(0, 1, 0, 1))),
                 paco.Part(11, 2, "mug", "handle", rle(rect(5, 6, 5, 6))),
                 paco.Part(12, 1, "mug", "rim", rle(rect(2, 3, 0, 3))),
                 paco.Part(13, 5, "knife", "blade", rle(rect(6, 7, 0, 2)))]
    ts = SV.several_targets(img)
    assert [(t["kind"], t["object"], t["part"], t["gt"]) for t in ts] == [
        ("objects", "mug", None, (1, 2)), ("parts", "mug", "handle", (10, 11))]
    assert eo.target_phrases(ts[1]) == ["the handle of the mug", "the mug"] and eo.target_phrases(ts[0]) == ["the mug"]
    gts = paco.gt_rles(img)
    pool_masks = [rect(0, 1, 0, 1), rect(0, 3, 0, 3)]
    pool = [rle(m) for m in pool_masks]
    row = eo.several_row(ts[1], [gts[a] for a in ts[1]["gt"]], pool, flat(*pool_masks), eo.cells(flat(*pool_masks)), "cpu")
    assert np.isclose(row["cells"], 0.5) and np.isclose(row["add_remove"], 0.5) and row["removes"] == 0
    assert row["masks"] == 2 and row["masks_covered"] == 0.5 and not row["all_masks_covered"]
    assert np.isclose(row["single"], 0.5) and np.isclose(row["greedy"], 0.5) and row["adds"] == 1
    counts = eo.count_targets({1: img})
    assert counts["images_with_targets"] == 1 and counts["objects"]["targets"] == 1
    assert counts["parts"]["by_masks"] == {"2": 1} and counts["parts"]["every_instance_has_target"] == 1.0
