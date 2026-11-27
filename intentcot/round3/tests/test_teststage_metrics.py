"""Test-stage metrics (supplement_v1_addendum3 section 3): vectorised macro-F1, paired cluster bootstrap, P1 / P2."""
from __future__ import annotations

import numpy as np
import pytest

from intentcot.round3 import select as SEL
from intentcot.round3.features import LABELS
from intentcot.round3.teststage import metrics as MT


def _index(n_ep=6, maps=("FractureLE", "OdysseyLE")):
    idx = []
    for m in maps:
        for e in range(n_ep):
            for k in range(3):
                idx.append({"sample_id": "%s/%d/%d" % (m, e, k), "map": m, "seed": e, "arena_id": e % 2,
                            "label": LABELS[(e + k) % 6], "ambiguous": k == 2})
    return idx


def test_macro_f1_from_counts_matches_select():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 6, 200)
    p = np.where(rng.random(200) < 0.6, y, rng.integers(0, 6, 200))
    p[p == 5] = 4  # one class never predicted
    counts = np.zeros((6, 6))
    np.add.at(counts, (y, p), 1)
    ref = SEL.f1_report([LABELS[i] for i in y], [LABELS[i] for i in p])["macro_f1"]
    assert MT.macro_f1_counts(counts[None])[0] == pytest.approx(ref)


def test_units_and_weights_shapes_and_unit_totals():
    idx = _index()
    units = MT.units(idx, "episode")
    assert units.n == 12 and len(units.of_sample) == len(idx)
    W = MT.boot_weights(units, B=50, seed=1)
    assert W.shape == (50, 12)
    per_map = [W[:, units.map_of_unit == m].sum(axis=1) for m in range(2)]
    assert all((pm == 6).all() for pm in per_map)
    arenas = MT.units(idx, "arena")
    assert arenas.n == 4


def test_weights_are_reproducible_and_seeded():
    units = MT.units(_index(), "episode")
    assert np.array_equal(MT.boot_weights(units, 20, 20261031), MT.boot_weights(units, 20, 20261031))
    assert not np.array_equal(MT.boot_weights(units, 20, 20261031), MT.boot_weights(units, 20, 7))


def test_identity_weights_give_point_estimate():
    idx = _index()
    preds = {r["sample_id"]: (r["label"] if r["sample_id"].endswith("0") else LABELS[0]) for r in idx}
    units = MT.units(idx, "episode")
    U = MT.unit_confusions(idx, preds, units)
    point = MT.macro_f1_counts(U.sum(axis=0)[None])[0]
    ref = SEL.f1_report([r["label"] for r in idx], [preds[r["sample_id"]] for r in idx])["macro_f1"]
    assert point == pytest.approx(ref)
    ones = np.ones((1, units.n))
    assert MT.macro_f1_counts(MT.resampled(U, ones))[0] == pytest.approx(ref)


def test_unambiguous_mask_drops_rows():
    idx = _index()
    preds = {r["sample_id"]: r["label"] for r in idx}
    units = MT.units(idx, "episode")
    U = MT.unit_confusions(idx, preds, units, keep=[not r["ambiguous"] for r in idx])
    assert U.sum() == sum(not r["ambiguous"] for r in idx)


@pytest.mark.parametrize("lo,hi,reading", [(0.01, 0.05, "llm_better"), (-0.02, 0.02, "equivalent"),
                                           (-0.08, -0.01, "small_better"), (-0.05, 0.02, "inconclusive"),
                                           (-0.03, 0.03, "equivalent")])
def test_p2_reading(lo, hi, reading):
    assert MT.p2_reading(lo, hi) == reading


def test_p1_rule_requires_every_map_and_seed():
    assert MT.p1_pass({"A": [0.6, 0.7, 0.9], "B": [0.61, 0.62, 0.63]})
    assert not MT.p1_pass({"A": [0.6, 0.7, 0.9], "B": [0.61, 0.599, 0.63]})


def test_p2_statistic_is_seed_mean_difference_with_paired_resamples():
    idx = _index(n_ep=10)
    good = {r["sample_id"]: r["label"] for r in idx}
    bad = {r["sample_id"]: LABELS[0] for r in idx}
    units = MT.units(idx, "episode")
    W = MT.boot_weights(units, 200, 20261031)
    res = MT.difference(idx, [good, good, good], [bad, bad, bad], units, W)
    ref = 1.0 - SEL.f1_report([r["label"] for r in idx], [LABELS[0]] * len(idx))["macro_f1"]
    assert res["estimate"] == pytest.approx(ref)
    assert res["ci"][0] <= res["estimate"] <= res["ci"][1]
