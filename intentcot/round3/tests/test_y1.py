"""Y1: A1 / A4 minus O1 (supplement_v1_addendum7 section 2; implementation note section 1)."""
from __future__ import annotations

import pytest

from intentcot.round3.features import LABELS
from intentcot.round3.teststage import metrics as MT
from intentcot.round3.teststage import y1 as Y


def _index():
    idx = []
    for m in MT.TEST_MAPS:
        for e in range(8):
            for k in range(3):
                idx.append({"sample_id": "%s/%d/%d" % (m, e, k), "map": m, "seed": e, "arena_id": e % 4,
                            "label": LABELS[(e + k) % 6], "ambiguous": False})
    return idx


def _arms(idx):
    good = {r["sample_id"]: r["label"] for r in idx}
    half = {r["sample_id"]: (r["label"] if r["seed"] % 2 else LABELS[0]) for r in idx}
    return good, half


@pytest.mark.parametrize("lo,hi,word,below", [
    (0.01, 0.2, "above_O1", False),
    (-0.02, 0.025, "equivalent_to_O1", False),
    (-0.2, -0.05, "below_O1", False),
    (-0.025, -0.001, "equivalent_to_O1", True),   # overlap case: P2 order, flagged
    (-0.1, 0.1, "inconclusive", False),
    (-0.03, 0.03, "equivalent_to_O1", False),
])
def test_reading_follows_the_p2_order_and_flags_the_overlap(lo, hi, word, below):
    r = Y.reading(lo, hi)
    assert r == {"reading": word, "also_below_zero": below}


def test_compare_is_paired_reproducible_and_reads_both_units():
    idx = _index()
    good, half = _arms(idx)
    arms = {"A1": [good] * 3, "A4": [good] * 3, "O1": [half]}
    a = Y.compare(idx, arms, ("A1", "A4"), "O1", B=300)
    b = Y.compare(idx, arms, ("A1", "A4"), "O1", B=300)
    assert a == b
    # identical predictions + shared weights -> identical rows
    assert a["A1_minus_O1"] == a["A4_minus_O1"]
    row = a["A1_minus_O1"]
    assert row["estimate"] == pytest.approx(1.0 - MT.point(idx, half)["macro_f1"])
    assert row["arena_ci"][0] <= row["estimate"] <= row["arena_ci"][1]
    assert set(row) >= {"arena_reading", "episode_reading", "arena_and_episode_agree", "episode_ci", "B"}
    assert row["B"] == 300


def test_compare_matches_metrics_difference_with_fresh_rng():
    idx = _index()
    good, half = _arms(idx)
    arms = {"A1": [half, good, half], "A4": [good] * 3, "O1": [half]}
    r = Y.compare(idx, arms, ("A1",), "O1", B=200)["A1_minus_O1"]
    ar = MT.units(idx, "arena")
    ref = MT.difference(idx, arms["A1"], arms["O1"], ar, MT.boot_weights(ar, 200))
    assert r["arena_ci"] == ref["ci"] and r["estimate"] == ref["estimate"]


def test_descriptive_comparison_has_no_reading():
    idx = _index()
    good, half = _arms(idx)
    res = Y.setting_result(idx, {"A1": [good] * 3, "A4": [half] * 3, "O1": [half], "O1shift": [good]}, B=100,
                           descriptive_against="O1shift")
    assert res["descriptive"]["A1_minus_O1shift"]["reading"] is None
    assert "arena_reading" in res["differences"]["A4_minus_O1"]
    assert res["rows"]["A1"]["pooled"] == pytest.approx(1.0)
    assert res["n_arenas"] == 12 and res["n_episodes"] == 24


def test_self_check_and_committed_value_mapping():
    arm = lambda v: {"pooled": {"mean": v}}  # noqa: E731
    res = {"arms": {c: {"all": {a: arm(0.5) for a in ("A1", "A4", "O1")}} for c in ("primary", "S5", "T4", "T2")},
           "planner_shift": {sh: {"arms": {a: arm(0.4) for a in ("A1", "A4", "O1orig", "O1shift")}} for sh in MT.SHIFTS}}
    xres = {"X2_early": {"T4": {"A1": {"pooled": 0.3}}, "T2": {"A1": {"pooled": 0.2}}}}
    v = Y.committed_values(res, xres)
    assert set(v) == set(Y.SETTINGS)
    assert v["T4"]["A1"] == 0.3 and v["T2"]["A1"] == 0.2 and v["T16"]["O1"] == 0.5 and v["SH2"]["O1"] == 0.4
    recomputed = {s: dict(a) for s, a in v.items()}
    assert Y.self_check(recomputed, v) == []
    recomputed["SH1"]["A4"] += 1e-9
    assert len(Y.self_check(recomputed, v)) == 1


def test_coverage_check_stops_on_missing_rows():
    idx = _index()
    good, _ = _arms(idx)
    bad = dict(good)
    bad.pop(next(iter(bad)))
    with pytest.raises(SystemExit):
        Y.check_coverage(idx, {"A1": [good, bad]})
