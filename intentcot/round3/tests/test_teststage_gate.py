"""Test-stage gate and test feature build (supplement_v1_addendum3 sections 1-2). Synthetic trees only."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from intentcot.round3 import closed
from intentcot.round3.teststage import gate as G

V2 = "sc2_terrain_function_v2_20261030"


def test_test_guard_keeps_logs_plans_and_shift_reports_closed():
    root = closed.ROOT
    for rel in ("reports/%s/logs/collect_03.stdout" % V2, "reports/%s/plans/FractureLE.jsonl" % V2,
                "reports/%s/plans_eff/RedshiftLE.jsonl" % V2,
                "reports/sc2_terrain_function_v2_shift_20261031/plans/SH1/FractureLE.jsonl"):
        assert G.TEST_GUARD.is_closed(root / rel), rel
    for rel in ("data/intent/%s/FractureLE/episodes/917009000.json" % V2,
                "data/intent/round3_features_v1/test_full_T16.npz",
                "data/intent/sc2_terrain_function_v2_shift_20261031/SH1/FractureLE/episodes/918010100.json"):
        assert not G.TEST_GUARD.is_closed(root / rel), rel


def _tree(tmp_path, n=3):
    data = tmp_path / "data"
    files = {}
    for i in range(n):
        p = data / "FractureLE" / "episodes" / ("91700900%d.json" % i)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"{\"i\": %d}" % i)
        files["FractureLE/episodes/%s" % p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    return data, files


def test_verify_files_ok_and_counts(tmp_path):
    data, files = _tree(tmp_path)
    assert G.verify_files(data, files) == {"checked": 3, "extra": []}


def test_verify_files_stops_on_changed_file(tmp_path):
    data, files = _tree(tmp_path)
    (data / "FractureLE/episodes/917009001.json").write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA"):
        G.verify_files(data, files)


def test_verify_files_stops_on_missing_file(tmp_path):
    data, files = _tree(tmp_path)
    (data / "FractureLE/episodes/917009002.json").unlink()
    with pytest.raises(ValueError, match="missing"):
        G.verify_files(data, files)


def test_verify_files_reports_unlisted_episode(tmp_path):
    data, files = _tree(tmp_path)
    extra = data / "FractureLE/episodes/917009099.json"
    extra.write_bytes(b"{}")
    with pytest.raises(ValueError, match="not in the manifest"):
        G.verify_files(data, files, dirs=[data / "FractureLE/episodes"])


def test_registry_check_detects_change(tmp_path):
    f = tmp_path / "a.md"
    f.write_text("x")
    reg = tmp_path / "SHA.json"
    reg.write_text(json.dumps({"files": {str(f): hashlib.sha256(b"x").hexdigest()}}))
    assert G.registry_problems([reg]) == []
    f.write_text("y")
    assert G.registry_problems([reg])


def test_build_test_split_equals_validation_builder(tmp_path):
    """The test-stage builder is the frozen build_split body with allow_test; on a validation map both agree."""
    from intentcot.round3 import build as B
    from intentcot.round3.teststage import build as TB
    split = {"validation": ["AutomatonLE"]}
    a, b = tmp_path / "a", tmp_path / "b"
    n1 = B.build_split("validation", "full", 4, split, B.DATA, B.WORK, a)
    n2, index = TB.build_split("validation", "full", 4, split, B.DATA, B.WORK, b, allow_test=False)
    assert n1 == n2 == len(index)
    za, zb = np.load(a / "validation_full_T4.npz"), np.load(b / "validation_full_T4.npz")
    for k in za.files:
        assert np.array_equal(za[k], zb[k]), k
    assert (a / "validation_full_T4_prompts.jsonl").read_bytes() == (b / "validation_full_T4_prompts.jsonl").read_bytes()
    row = index[0]
    assert set(row) >= {"sample_id", "map", "seed", "arena_id", "label", "ambiguous", "reached"}
