"""R3-01 tests for runs/round3/prereg/feature_spec_v1.md. Synthetic records only; no collection data."""
import copy
import json
import math

import numpy as np
import pytest

from intentcot.round3 import features as R

T = 16


def grids(n=40, height=None):
    h = np.full((n, n), 100, dtype=np.int64) if height is None else height
    return {"pathing": np.ones((n, n), dtype=np.int64), "height": h}


def cell(x, y, h=100):
    return {"x": float(x), "y": float(y), "height": h, "pathable": 1, "pathable_frac": 1.0, "ramp": 0,
            "choke": 0.0, "interior": 1, "hp": 175.0, "height_delta": 3}


def record(path, seen=None, blue=((30.0, 20.5),) * 3, heights=None, frames=24):
    """Tank 0 follows path(i) -> (x, y); tanks 1 and 2 stand still. seen: frames where blue sees tank 0."""
    heights = heights or (lambda i: 100)
    red = []
    for i in range(frames):
        x, y = path(i)
        red.append([cell(x, y, heights(i)), cell(5, 5), cell(5, 35)])
    frm = [{"step": i, "blue": [cell(bx, by, 100) for bx, by in blue],
            "red": [copy.deepcopy(red[i][0]) if (seen is None or i in seen) else None, None, None]}
           for i in range(frames)]
    tanks = [{"slot": k, "spawn": [1, 2], "label": lab, "goal": {"x": 1, "y": 2, "cells": 3}, "planned_goal": {},
              "goal_order": [1], "candidates": [], "available": [], "dropped": [], "goal_rank": 0,
              "query_distance": 0.1, "rejected_query_distances": [],
              "ambiguity": {"ambiguous": k == 1, "nearest": None, "distance": None, "d_sep": 6.0}}
             for k, lab in enumerate(["gain_height", "hold_choke", "open_flank"])]
    return {"schema": "terrain_function_v2", "map": "M", "map_sha256": "x", "split": "train", "seed": 7,
            "arena_id": 3, "blue_mode": "hold", "blue_sign": 1, "blue": [[1, 1]] * 3, "blue_targets": None,
            "forward": [1.0, 0.0], "tanks": tanks, "pathing": "p", "labels": [t["label"] for t in tanks],
            "frames": frm, "red_true": red, "observation": {}, "created_at_utc": "t"}


def straight(i):
    return (10.5 + i, 20.5)


def same(a, b):
    assert np.array_equal(a["seq"], b["seq"]) and np.array_equal(a["patch"], b["patch"])
    assert a["never_seen"] == b["never_seen"]


@pytest.mark.parametrize("condition", ["full", "natural"])
def test_forbidden_fields_do_not_change_features(condition):
    rec = record(straight, seen={1, 2, 5, 9})
    base = R.tank_features(rec, 0, grids(), T, condition)
    bad = copy.deepcopy(rec)
    for t in bad["tanks"]:
        for key in ("spawn", "goal", "planned_goal", "goal_order", "candidates", "available", "dropped", "slot",
                    "goal_rank", "query_distance", "rejected_query_distances"):
            t[key] = "garbage"
    for key in ("arena_id", "blue_mode", "blue_sign", "blue", "blue_targets", "forward", "labels", "split",
                "map_sha256", "pathing", "observation"):
        bad[key] = "garbage"
    for frame in bad["red_true"] + [f["red"] for f in bad["frames"]] + [f["blue"] for f in bad["frames"]]:
        for c in frame:
            if c is not None:
                c.update(choke=-9.0, hp=-9.0, height_delta=-9, pathable=-9)
    bad["tanks"][0]["ambiguity"] = "garbage"
    out = R.tank_features(bad, 0, grids(), T, condition, need_ambiguity=False)
    same(base, out)
    assert R.prompt_text(base) == R.prompt_text(out)


def test_forward_motion_channels():
    f = R.tank_features(record(straight), 0, grids(), T, "full")
    s = f["seq"]
    assert s.shape == (T, len(R.CHANNELS))
    col = {c: s[:, j] for j, c in enumerate(R.CHANNELS)}
    assert np.allclose(col["fwd"], np.arange(T)) and np.allclose(col["lat"], 0)
    assert np.allclose(col["dist_blue"], [19.5 - i for i in range(T)])
    assert np.allclose(col["d_dist_blue"], col["dist_blue"] - col["dist_blue"][0])
    assert col["speed"][0] == 0 and np.allclose(col["speed"][1:], 1)
    assert f["label"] == "gain_height" and f["sample_id"] == "M/7/0" and f["ambiguous"] is False


def test_mirror_canonicalisation():
    left = R.tank_features(record(lambda i: (10.5 + i, 20.5 + 0.5 * i)), 0, grids(), T, "full")
    right = R.tank_features(record(lambda i: (10.5 + i, 20.5 - 0.5 * i)), 0, grids(), T, "full")
    same(left, right)
    assert left["seq"][-1, R.CHANNELS.index("lat")] > 0


def test_height_channels():
    rec = record(straight, heights=lambda i: 100 + i)
    rec["frames"][T - 1]["blue"] = [cell(30, 20.5, 108)] * 3
    f = R.tank_features(rec, 0, grids(), T, "full")
    assert f["seq"][T - 1, R.CHANNELS.index("dh")] == pytest.approx((T - 1) / 16)
    assert f["seq"][T - 1, R.CHANNELS.index("dh_blue")] == pytest.approx((100 + T - 1 - 108) / 16)


def test_natural_condition_carries_forward_and_marks_seen():
    f = R.tank_features(record(straight, seen={2, 3, 6}), 0, grids(), T, "natural")
    s = f["seq"]
    j = {c: R.CHANNELS_NATURAL.index(c) for c in R.CHANNELS_NATURAL}
    assert s.shape == (T, len(R.CHANNELS_NATURAL)) and f["never_seen"] == 0
    assert np.array_equal(s[:, j["seen"]], [1 if i in (2, 3, 6) else 0 for i in range(T)])
    assert np.all(s[:2] == 0)  # before the first sighting
    assert s[2, j["fwd"]] == 0 and s[3, j["fwd"]] == 1 and s[3, j["speed"]] == 1
    assert s[4, j["fwd"]] == 1 and s[5, j["fwd"]] == 1 and s[4, j["speed"]] == 0  # carried forward
    assert s[6, j["fwd"]] == 4 and s[6, j["speed"]] == 0  # previous frame unseen
    assert s[15, j["fwd"]] == 4 and s[15, j["seen"]] == 0


def test_never_seen():
    f = R.tank_features(record(straight, seen=set()), 0, grids(), T, "natural")
    assert f["never_seen"] == 1 and not f["seq"].any() and not f["patch"].any()
    assert "not seen in any frame" in R.prompt_text(f)


def test_patch_sampling_and_bounds():
    n = 40
    h = np.tile(100 + np.arange(n), (n, 1))  # height rises with x
    f = R.tank_features(record(straight, heights=lambda i: 110 + i), 0, grids(n, h), T, "full")
    height = f["patch"][:81].reshape(9, 9)
    for row, a in enumerate(range(4, -5, -1)):  # top row is farthest forward
        assert height[row, 4] == pytest.approx(2 * a / 16)
    assert f["patch"][81:].min() == 1
    edge = R.tank_features(record(lambda i: (1.5 + i, 20.5)), 0, grids(n, h), T, "full")
    ep = edge["patch"][81:].reshape(9, 9)
    assert ep[8, 4] == 0 and ep[0, 4] == 1  # behind the tank is off the grid


@pytest.mark.parametrize("condition,cp,extra", [("full", 10, 0), ("natural", 11, 1)])
def test_encoding_dimensions(condition, cp, extra):
    f = R.tank_features(record(straight, seen={0, 1}), 0, grids(), T, condition)
    assert R.encode_lr(f).shape == (T * cp + 162 + extra,)
    assert R.encode_mlp(f).shape == (6 * cp + 162 + extra,)
    seq, static = R.encode_gru(f)
    assert seq.shape == (T, cp) and static.shape == (162 + extra,)
    if condition == "natural":
        assert R.encode_visibility(f).shape == (T + 1,)
    f8 = R.tank_features(record(straight), 0, grids(), 8, condition)
    assert R.encode_lr(f8).shape == (8 * cp + 162 + extra,)


def test_prompt_rows_and_definitions():
    f = R.tank_features(record(straight), 0, grids(), T, "full")
    text = R.prompt_text(f)
    lines = text.splitlines()
    head = [i for i, line in enumerate(lines) if line.startswith("frame fwd")][0]
    assert [line.split()[0] for line in lines[head + 1: head + 1 + T]] == [str(i) for i in range(T)]
    assert lines[-1].endswith(", ".join(R.LABELS) + ".")
    assert "gain_height:" not in text and "gain_height:" in R.prompt_text(f, definitions=True)


def test_test_maps_are_refused_without_gate(tmp_path):
    (tmp_path / "T" / "episodes").mkdir(parents=True)
    (tmp_path / "T" / "episodes" / "1.json").write_text(json.dumps(record(straight)), encoding="utf-8")
    split = {"train": [], "validation": [], "test": ["T"]}
    with pytest.raises(PermissionError):
        R.load_split("test", split, tmp_path)
    assert R.load_split("validation", split, tmp_path) == []


def test_count_check():
    R.check_counts({"train": 3, "validation": 2}, {"train": 3, "validation": 2, "test": 9})
    with pytest.raises(ValueError):
        R.check_counts({"train": 3, "validation": 1}, {"train": 3, "validation": 2, "test": 9})
