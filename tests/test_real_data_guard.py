import pytest

from scripts import make_tables
from treeground import run as R


def cfg(tmp_path, **over):
    base = {"runs_root": str(tmp_path / "runs"), "cache_root": str(tmp_path / "cache"),
            "data": {"paco_lvis": str(tmp_path / "data" / "paco"), "nested": {"repo": "org/name"}}}
    base.update(over)
    return base


@pytest.mark.parametrize("path", [R.REPO / "tests", R.REPO / "tests" / "x.json", "/d/fixtures/a.json", "/d/Mock/a",
                                  "/d/synthetic/a", "/d/fake/a", "/d/dummy/a"])
def test_fixture_locations_are_recognised(path):
    assert R.is_fixture_path(path)


@pytest.mark.parametrize("path", ["/d/paco/annotations/paco_lvis_v1_test.json", "/d/partedit_bench/data/synth-0.parquet",
                                  R.REPO / "configs" / "paths.yaml"])
def test_dataset_locations_pass(path):
    assert not R.is_fixture_path(path)


def test_assert_real_path_rejects_fixture_and_missing(tmp_path):
    (tmp_path / "fixtures").mkdir()
    f = tmp_path / "fixtures" / "a.json"
    f.write_text("{}")
    with pytest.raises(R.ProtocolError, match="synthetic or fixture"):
        R.assert_real_path(f)
    with pytest.raises(R.ProtocolError, match="missing required input"):
        R.assert_real_path(tmp_path / "absent.json")


@pytest.mark.parametrize("key", ["runs_root", "cache_root"])
def test_start_run_rejects_fixture_roots(tmp_path, key):
    c = cfg(tmp_path, **{key: str(R.REPO / "tests" / "out")})
    with pytest.raises(R.ProtocolError, match=key):
        R.start_run("s0_manifest", c, False)
    assert not (R.REPO / "tests" / "out").exists()


def test_start_run_rejects_fixture_dataset(tmp_path):
    c = cfg(tmp_path)
    c["data"]["paco_lvis"] = str(tmp_path / "synthetic" / "paco")
    with pytest.raises(R.ProtocolError, match="data.paco_lvis"):
        R.start_run("s0_manifest", c, True)
    assert not (tmp_path / "runs").exists()


def test_start_run_records_mode(tmp_path):
    full = R.start_run("s0_manifest", cfg(tmp_path), False)
    smoke = R.start_run("s0_manifest", cfg(tmp_path), True)
    assert R.read_json(full / "meta.json")["smoke"] is False
    assert R.read_json(smoke / "meta.json")["smoke"] is True
    assert "smoke" in smoke.parts and "smoke" not in full.parts
    with pytest.raises(R.ProtocolError):
        R.resolve_run(cfg(tmp_path), "s0_manifest", full.name, True)


def test_tables_refuse_smoke_metrics(tmp_path):
    (tmp_path / "s1.json").write_text('{"smoke": true}')
    (tmp_path / "s2.json").write_text('{"smoke": false, "x": 1}')
    assert make_tables.load(tmp_path, "s2") == {"smoke": False, "x": 1}
    with pytest.raises(SystemExit, match="smoke run"):
        make_tables.load(tmp_path, "s1")
