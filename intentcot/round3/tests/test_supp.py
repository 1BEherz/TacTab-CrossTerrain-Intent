"""Tests for the train / validation supplement (supplement_v1 + addendum 2): O1 / O2, A8, fixed-epoch fits."""
from __future__ import annotations

import math
import sys

import numpy as np
import pytest

from intentcot.round3 import closed
from intentcot.round3.supp import fixed as FX
from intentcot.round3.supp import oracle as O
from intentcot.round3.supp import static as ST

sys.path[:0] = [str(closed.ROOT / "tools")]
import run_sc2_terrain_function_v1 as F1  # noqa: E402


def _maze(seed=0, H=23, W=31):
    rng = np.random.default_rng(seed)
    inner = rng.random((H, W)) > 0.25
    return inner


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_distance_equals_v1_bfs(seed):
    inner = _maze(seed)
    dist = O.Distances(inner, cap=12)
    for sx, sy in [(0, 0), (5, 7), (30, 22), (15, 11)]:
        ref = F1.bfs(inner, sx, sy, cap=12)
        got = dist.from_cell((sx, sy))
        assert np.array_equal(np.isfinite(ref), np.isfinite(got))
        assert np.array_equal(ref[np.isfinite(ref)], got[np.isfinite(got)])


def test_distance_from_blocked_cell_is_all_inf():
    inner = np.ones((5, 5), bool)
    inner[2, 2] = False
    assert not np.isfinite(O.Distances(inner).from_cell((2, 2))).any()


def _open(H=30, W=30):
    return O.Distances(np.ones((H, W), bool))


def _c(x, y):
    return {"x": x + 0.5, "y": y + 0.5}


def test_decide_picks_smallest_detour():
    dist = _open()
    cands = {"gain_height": [_c(20, 5)], "open_flank": [_c(5, 20)]}
    label, mode = O.decide(["gain_height", "open_flank"], cands, (5, 5), (10, 5), dist)
    assert (label, mode) == ("gain_height", "score")


def test_decide_tie_within_tolerance_uses_euclidean_then_function_order():
    dist = _open()
    # both candidates on the straight continuation: detour 0 for both; nearer one wins
    cands = {"gain_height": [_c(25, 5)], "occupy_high": [_c(15, 5)]}
    assert O.decide(["gain_height", "occupy_high"], cands, (5, 5), (10, 5), dist)[0] == "occupy_high"
    same = {"gain_height": [_c(15, 5)], "occupy_high": [_c(15, 5)]}
    assert O.decide(["gain_height", "occupy_high"], same, (5, 5), (10, 5), dist)[0] == "gain_height"


def test_decide_falls_back_when_unreachable():
    inner = np.ones((30, 30), bool)
    inner[:, 12] = False  # wall between s and p
    dist = O.Distances(inner)
    cands = {"gain_height": [_c(20, 5)], "open_flank": [_c(14, 25)]}
    label, mode = O.decide(["gain_height", "open_flank"], cands, (5, 5), (14, 22), dist)
    assert mode == "fallback_unreachable" and label == "open_flank"


def test_decide_falls_back_when_no_candidate_scores():
    inner = np.ones((30, 30), bool)
    inner[18:23, 18:23] = False
    dist = O.Distances(inner)
    cands = {"gain_height": [_c(20, 20)], "open_flank": [_c(5, 28)]}
    label, mode = O.decide(["gain_height"], cands, (5, 5), (10, 5), dist)
    assert (label, mode) == ("gain_height", "fallback_noscore")


def test_decide_empty_available_predicts_first_function():
    assert O.decide([], {}, (1, 1), (2, 2), _open()) == (O.FUNCTIONS[0], "fallback_empty")


def _rec():
    return {"map": "M", "seed": 1, "blue": [[20.5, 20.5], [22.5, 20.5], [24.5, 20.5]], "forward": [0.0, 1.0],
            "tanks": [{"spawn": [3.5, 4.5], "label": "gain_height", "available": [], "candidates": []}],
            "red_true": [[{"x": 3.2, "y": 4.9}], [{"x": 7.9, "y": 6.1}]],
            "frames": [{"blue": [{"x": 25.0, "y": 21.0}, {"x": 21.0, "y": 20.0}, {"x": 23.0, "y": 22.0}]}]}


def test_o1_inputs_are_plan_inputs_floored():
    s, blue, blues, fwd = O.o1_inputs(_rec(), 0)
    assert s == (3, 4) and blue == (20, 20) and blues == [(20, 20), (22, 20), (24, 20)] and fwd == [0.0, 1.0]


def test_o2_inputs_are_observations_only():
    s, blue, blues, fwd = O.o2_inputs(_rec(), 0)
    assert s == (3, 4)
    assert blues == [(25, 21), (21, 20), (23, 22)]
    assert blue == (21, 20)  # nearest to s
    centre = np.mean(np.array(blues, float), axis=0) - np.array(s, float)
    assert fwd == pytest.approx(list(centre / np.linalg.norm(centre)))


def test_window_end_cell():
    assert O.end_cell(_rec(), 0, 2) == (7, 6)


def test_o1_check_refuses_mismatch():
    with pytest.raises(ValueError, match="O1"):
        O.check_o1({"gain_height": [_c(1, 1)]}, ["gain_height"], _rec()["tanks"][0])


def test_a8_encoding_takes_frame0_channels_and_patch():
    seq = np.arange(2 * 3 * 10, dtype=float).reshape(2, 3, 10)
    patch = np.ones((2, 162))
    x = ST.encode_a8({"seq": seq, "patch": patch})
    assert x.shape == (2, 167)
    assert np.array_equal(x[0, :5], seq[0, 0, [3, 4, 7, 8, 9]])
    assert np.array_equal(x[:, 5:], patch)


def test_a8_refuses_natural_condition():
    with pytest.raises(ValueError):
        ST.encode_a8({"seq": np.zeros((1, 2, 11)), "patch": np.zeros((1, 162))})


def _toy(n=120, d=6, seed=0):
    rng = np.random.default_rng(seed)
    y = np.arange(n) % 6
    X = rng.normal(size=(n, d)) + np.eye(6)[y][:, :d] * 3
    return X, y


def test_fixed_mlp_matches_grid_search_at_same_epoch():
    from intentcot.round3.small import models as M
    X, y = _toy()
    Xv, yv = _toy(seed=1)
    ref = M.fit_mlp(X, y, Xv, yv, seed=0, max_epochs=6, patience=100)
    first = [t for t in ref["trace"] if t["hidden"] == [64]]
    got = FX.mlp_fixed(X, y, hidden=(64,), epochs=4, seed=0)
    pred = got["model"]["estimator"].predict(got["model"]["scaler"].transform(Xv))
    assert M.macro_f1(yv, pred) == pytest.approx(first[3]["validation_macro_f1"])


def test_fixed_gru_matches_grid_search_at_same_epoch():
    from intentcot.round3.small import models as M
    rng = np.random.default_rng(0)
    y = np.arange(90) % 6
    seq = rng.normal(size=(90, 4, 3)) + y[:, None, None]
    st = rng.normal(size=(90, 5))
    ref = M.fit_gru(seq, st, y, seq, st, y, seed=0, max_epochs=3, patience=100, hidden_grid=(8,))
    got = FX.gru_fixed(seq, st, y, hidden=8, epochs=3, seed=0)
    pred = FX.gru_predict(got["model"], seq, st)
    assert M.macro_f1(y, pred) == pytest.approx(ref["trace"][2]["validation_macro_f1"])


def test_fixed_lr_matches_grid_point():
    from intentcot.round3.small import models as M
    X, y = _toy()
    ref = M.fit_lr(X, y, X, y, seed=0)
    got = FX.lr_fixed(X, y, C=0.1, seed=0)
    pred = got["model"]["estimator"].predict(got["model"]["scaler"].transform(X))
    assert M.macro_f1(y, pred) == pytest.approx([t for t in ref["trace"] if t["C"] == 0.1][0]["validation_macro_f1"])


def test_map_of_sample_id():
    from intentcot.round3.supp import trainval as TV
    assert TV.map_of(np.array(["YearZeroLE/1/0", "TurboCruise'84LE/2/1"])).tolist() == ["YearZeroLE", "TurboCruise'84LE"]


def test_seen_strata_nested():
    from intentcot.round3.supp import trainval as TV
    seq = np.zeros((3, 16, 11))
    seq[0, :1, 10] = 1
    seq[1, :5, 10] = 1
    seq[2, :9, 10] = 1
    masks = TV.seen_strata(seq)
    assert masks["seen>=1"].tolist() == [True, True, True]
    assert masks["seen>=4"].tolist() == [False, True, True]
    assert masks["seen>=8"].tolist() == [False, False, True]


def test_trainval_refuses_test_features():
    from intentcot.round3.supp import trainval as TV
    with closed.enforcing():
        with pytest.raises((closed.ClosedDataError, ValueError)):
            TV.load_npz(closed.ROOT / "data/intent/round3_features_v1/test_full_T16.npz")


def test_r3_02_job_name_parts():
    from intentcot.round3.supp import trainval as TV
    assert TV.job_parts("A3_primary_s0") == ("A3", "primary")
    assert TV.job_parts("A2_S4") == ("A2", "S4")
    assert TV.job_parts("A6") == ("A6", None)


def test_oracle_with_default_shift_config_equals_planner_default():
    """O1 under a planner configuration (planner-shift analysis): the default configuration reproduces v2."""
    import json
    sys.path[:0] = [str(closed.ROOT / "experiments")]
    import collect_sc2_terrain_function_v2 as C
    import terrain_function_v2_shift as SH
    m, _ = C.map_ctx("YearZeroLE")
    path = sorted((closed.ROOT / "data/intent/sc2_terrain_function_v2_20261030/YearZeroLE/episodes").glob("*.json"))[0]
    rec = json.loads(path.read_text(encoding="utf-8"))
    for k in range(3):
        a = O.tank_candidates(m, rec, k, "O1")
        b = O.tank_candidates(m, rec, k, "O1", cfg=SH.DEFAULT)
        assert a[0] == b[0] and a[1] == b[1] and a[2] == b[2]
    with pytest.raises(ValueError, match="O1"):
        O.tank_candidates(m, rec, 0, "O1", cfg=SH.SHIFTS["SH2"])
    O.tank_candidates(m, rec, 0, "O1", cfg=SH.SHIFTS["SH2"], check=False)
