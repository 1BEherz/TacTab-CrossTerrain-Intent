"""Closed-data guard: Round 3 training and selection code cannot read test-map or planner-shift data."""
import json
import os
from pathlib import Path

import numpy as np
import pytest

from intentcot.round3 import closed as C

ROOT = Path(__file__).resolve().parents[3]
V2 = "sc2_terrain_function_v2_20261030"


@pytest.mark.parametrize("rel", [
    "data/intent/%s/FractureLE/917009000.json" % V2,
    "data/intent/%s/OdysseyLE" % V2,
    "data/intent/%s/RedshiftLE/x/y.json" % V2,
    "reports/%s/plans/FractureLE.jsonl" % V2,
    "reports/%s/plans_eff/OdysseyLE.jsonl" % V2,
    "reports/%s/logs/collect_03.stdout" % V2,
    "reports/%s/logs/collect_06_infra_retry.stderr" % V2,
    "data/intent/sc2_terrain_function_v2_shift_20261031/FractureLE/918000000.json",
    "reports/sc2_terrain_function_v2_shift_20261031/plans/SH1/RedshiftLE.jsonl",
    "data/intent/round3_features_v1/test_full_T16_prompts.jsonl",
])
def test_closed_paths_are_closed(rel):
    assert C.is_closed(ROOT / rel)
    with pytest.raises(C.ClosedDataError):
        C.check(ROOT / rel)


@pytest.mark.parametrize("rel", [
    "data/intent/%s/CatalystLE/917000000.json" % V2,
    "data/intent/%s/YearZeroLE/917008000.json" % V2,
    "reports/%s/plans/CatalystLE.jsonl" % V2,
    "reports/%s/maps/FractureLE/grids_eff.npz" % V2,
    "reports/%s/logs/plan.stdout" % V2,
    "data/intent/round3_features_v1/train_full_T16_prompts.jsonl",
    "data/intent/round3_features_v1/validation_natural_T16.npz",
])
def test_open_paths_are_open(rel):
    assert not C.is_closed(ROOT / rel)
    assert C.check(ROOT / rel) == ROOT / rel


def test_relative_and_dotted_paths_resolve_before_matching():
    sneaky = ROOT / "data/intent" / V2 / "CatalystLE" / ".." / "FractureLE" / "a.json"
    assert C.is_closed(sneaky)
    assert C.is_closed(os.path.relpath(ROOT / "reports" / V2 / "plans" / "RedshiftLE.jsonl"))
    assert not C.is_closed(Path("C:/somewhere/else/FractureLE.jsonl"))


def _fake_tree(tmp_path):
    root = tmp_path / "repo"
    closed_file = root / "data/intent" / V2 / "FractureLE" / "917009000.json"
    closed_npz = root / "data/intent/round3_features_v1/test_full_T16.npz"
    open_file = root / "data/intent" / V2 / "CatalystLE" / "917000000.json"
    for p in (closed_file, open_file):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"x": 1}), encoding="utf-8")
    closed_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(closed_npz, a=np.arange(3))
    return C.Guard(root), closed_file, closed_npz, open_file


def test_enforcing_blocks_every_read_route(tmp_path):
    guard, closed_file, closed_npz, open_file = _fake_tree(tmp_path)
    with C.enforcing(guard):
        with pytest.raises(C.ClosedDataError):
            open(closed_file, encoding="utf-8").read()
        with pytest.raises(C.ClosedDataError):
            closed_file.read_text(encoding="utf-8")
        with pytest.raises(C.ClosedDataError):
            closed_file.read_bytes()
        with pytest.raises(C.ClosedDataError):
            np.load(closed_npz)
        with pytest.raises(C.ClosedDataError):
            os.open(str(closed_file), os.O_RDONLY)
        with pytest.raises(C.ClosedDataError):
            os.listdir(closed_file.parent)
        with pytest.raises(C.ClosedDataError):
            list(os.scandir(closed_file.parent))
        assert json.loads(open_file.read_text(encoding="utf-8")) == {"x": 1}
    assert json.loads(closed_file.read_text(encoding="utf-8")) == {"x": 1}  # guard released after the block


def test_closed_list_is_written_in_claude_md():
    text = (ROOT / "CLAUDE.md").read_text(encoding="utf-8")
    for entry in C.CLOSED_DIRS + C.CLOSED_GLOBS:
        assert entry in text, entry
