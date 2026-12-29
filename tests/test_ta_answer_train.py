from types import SimpleNamespace

import numpy as np
import pytest
import torch

from test_s2 import load_script
from treeground import answer as AN
from treeground import sampling as S
from treeground.run import ProtocolError, load_config


def test_stage_names_and_settings(monkeypatch):
    for v in ("TG_CACHE", "TG_DATA", "TG_ROOT", "TG_RUNS", "TG_SLURM_ACCOUNT"):
        monkeypatch.setenv(v, "/x")
    ta = load_script("ta_answer_train")
    names = {}
    for arm in ("control", "exact_flat", "exact_lorentz", "sampled_flat", "sampled_lorentz"):
        cfg = load_config(ta.ROOT / "configs" / f"ta_answer_{arm}_check.yaml")
        a, c = ta.settings(cfg)
        names[arm] = ta.stage(cfg)
        assert c["steps"] == 20 and c["eval_images"] == 20 and c["variant"] == "pool_soft_fam"
        assert load_config(ta.ROOT / "configs" / f"ta_answer_{arm}.yaml")["ta_answer"]["steps"] == 3000
    assert names == {"control": "ta_answer_control_check", "exact_flat": "ta_answer_exact_flat_check",
                     "exact_lorentz": "ta_answer_exact_lorentz_check",
                     "sampled_flat": "ta_answer_sampled_flat_check",
                     "sampled_lorentz": "ta_answer_sampled_lorentz_check"}
    bad = load_config(ta.ROOT / "configs" / "ta_answer.yaml")
    bad["ta_answer"]["arm"] = "mock"
    with pytest.raises(ProtocolError):
        ta.settings(bad)


def test_uncovered_queries_and_target_check():
    ta = load_script("ta_answer_train")
    q = ta.S2T.query_from_cache({"qid": "k|part|cup:handle", "kind": "part", "text": "the handle of the cup <SEL>",
                                 "steps": [(np.array([2]), np.array([], np.int64))], "path": None})
    items = [SimpleNamespace(key="k", absent=False, queries=[q]), SimpleNamespace(key="k", absent=True, queries=[])]
    index = {"k": [{"qid": "k|part|cup:handle", "kind": "part", "text": "x", "rle": None},
                   {"qid": "k|part|cup:rim", "kind": "part", "text": "the rim of the cup <SEL>", "rle": None}]}
    assert ta.add_uncovered(items, index) == 1
    assert [x.qid for x in items[0].queries] == ["k|part|cup:handle", "k|part|cup:rim"] and not items[1].queries
    assert items[0].queries[1].steps == [] and items[0].queries[1].kind == "part"
    ta.check_target("k", q, np.array([0.1, 0.4, 0.8]))
    ta.check_target("k", items[0].queries[1], np.array([0.5], np.float32))
    with pytest.raises(ProtocolError):
        ta.check_target("k", q, np.array([0.1, 0.9, 0.8]))
    with pytest.raises(ProtocolError):
        ta.check_target("k", q, np.array([0.1, 0.2, 0.3]))
    ta.check_target("k", items[0].queries[1], np.array([0.1, 0.2, 0.3]))
    with pytest.raises(ProtocolError):
        ta.check_target("k", items[0].queries[1], np.array([0.1, 0.6, 0.3]))
    assert S.IOU_THR == 0.5


@pytest.mark.parametrize("arm", ["exact", "sampled"])
def test_answer_loss_reads_the_replaced_samples(arm):
    ta = load_script("ta_answer_train")
    torch.manual_seed(0)
    n, d, layer = 5, 16, 3
    policy = AN.AnswerPolicy(d, "lorentz", 8, 12, 4.0, 6.0, 0.2)
    hidden = torch.randn(2, 7, d, requires_grad=True)
    nodes = [torch.randn(n, d), torch.randn(n, d)]
    out = SimpleNamespace(hidden={layer: hidden}, nodes={layer: nodes})
    head = torch.nn.Linear(d, d)
    readout = SimpleNamespace(node_logits=lambda k, probe, states, nb: head(probe) @ states.T)
    r = {"stop": torch.rand(n), "join": torch.rand(n, n), "sub": torch.rand(n, n)}
    mb = {"samples": [{"reward": None, "nodes": None}, {"reward": r, "nodes": None}],
          "seqs": [SimpleNamespace(sel=torch.tensor([6])), SimpleNamespace(sel=torch.tensor([4]))]}
    loss, expected, count = ta.answer_loss(policy, readout, out, mb, layer, "cpu", arm, 64)
    assert count == 1 and 0.0 <= expected <= 1.0 and loss.dtype == torch.float32
    if arm == "exact":
        assert np.isclose(float(loss), -expected, atol=1e-6)
    loss.backward()
    assert hidden.grad[1, 4].abs().sum() > 0 and hidden.grad[0].abs().sum() == 0
    none = {"samples": [{"reward": None, "nodes": None}], "seqs": mb["seqs"][:1]}
    assert ta.answer_loss(policy, readout, out, none, layer, "cpu", arm, 4)[2] == 0
    assert np.isnan(ta.spearman(np.ones(4), np.arange(4.0))) and ta.spearman(np.arange(4.0), np.arange(4.0)) == 1.0
