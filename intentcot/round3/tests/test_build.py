"""R3-01 tests for the feature build step (synthetic records only)."""
import json

import numpy as np
import pytest

from intentcot.round3 import build as B
from intentcot.round3 import features as R
from test_features import record, straight


def setup(tmp_path):
    data, work = tmp_path / "data", tmp_path / "work"
    (data / "A" / "episodes").mkdir(parents=True)
    (work / "maps" / "A").mkdir(parents=True)
    for seed in (5, 3):
        rec = record(straight, seen={0, 4})
        rec["seed"], rec["map"] = seed, "A"
        (data / "A" / "episodes" / ("%d.json" % seed)).write_text(json.dumps(rec), encoding="utf-8")
    np.savez_compressed(work / "maps" / "A" / "grids_eff.npz", pathing=np.ones((40, 40), dtype=np.int64),
                        height=np.full((40, 40), 100, dtype=np.int64))
    return data, work, {"train": ["A"], "validation": [], "test": ["T"]}


@pytest.mark.parametrize("condition,T,cp", [("full", 16, 10), ("full", 8, 10), ("natural", 16, 11)])
def test_build_split_arrays_and_prompts(tmp_path, condition, T, cp):
    data, work, split = setup(tmp_path)
    out = tmp_path / "out"
    n = B.build_split("train", condition, T, split, data, work, out)
    assert n == 6
    z = np.load(out / ("train_%s_T%d.npz" % (condition, T)))
    assert list(z["sample_id"]) == ["A/3/0", "A/3/1", "A/3/2", "A/5/0", "A/5/1", "A/5/2"]
    assert list(z["label"]) == [R.LABELS.index(x) for x in ["gain_height", "hold_choke", "open_flank"] * 2]
    assert list(z["ambiguous"]) == [False, True, False] * 2
    assert z["seq"].shape == (6, T, cp) and z["patch"].shape == (6, 162) and z["never_seen"].shape == (6,)
    rows = [json.loads(line) for line in (out / ("train_%s_T%d_prompts.jsonl" % (condition, T))).open(encoding="utf-8")]
    assert [r["sample_id"] for r in rows] == list(z["sample_id"])
    assert all(r["label"] in R.LABELS and r["prompt"].endswith(", ".join(R.LABELS) + ".") for r in rows)
    assert ("prompt_definitions" in rows[0]) == (condition == "full" and T == 16)


def test_build_stops_on_map_name_mismatch(tmp_path):
    data, work, split = setup(tmp_path)
    rec = json.loads((data / "A" / "episodes" / "3.json").read_text(encoding="utf-8"))
    rec["map"] = "B"
    (data / "A" / "episodes" / "3.json").write_text(json.dumps(rec), encoding="utf-8")
    with pytest.raises(ValueError):
        B.build_split("train", "full", 16, split, data, work, tmp_path / "out")


def test_build_refuses_test_maps(tmp_path):
    data, work, split = setup(tmp_path)
    with pytest.raises(PermissionError):
        B.build_split("test", "full", 16, split, data, work, tmp_path / "out")
