"""Uniform-random expectation on the test maps (authorization round3_uniform_random_and_summary.yaml)."""
from __future__ import annotations

import numpy as np
import pytest

from intentcot.round3.features import LABELS
from intentcot.round3.teststage import metrics as MT
from intentcot.round3.teststage import uniform as U


def _index(n_per_map=60, skew=False):
    idx = []
    for m in MT.TEST_MAPS:
        for i in range(n_per_map):
            lab = LABELS[0] if (skew and i % 2) else LABELS[i % 6]
            idx.append({"sample_id": "%s/%d" % (m, i), "map": m, "label": lab, "ambiguous": i % 5 == 0})
    return idx


def test_macro_f1_of_draws_matches_the_metrics_function():
    idx = _index()
    rng = np.random.default_rng(0)
    draws = rng.integers(0, 6, (4, len(idx)))
    y = np.array([MT.LIDX[r["label"]] for r in idx])
    got = U.macro_f1_draws(y, draws)
    for b in range(4):
        preds = {r["sample_id"]: LABELS[int(draws[b, i])] for i, r in enumerate(idx)}
        assert got[b] == pytest.approx(MT.point(idx, preds)["macro_f1"])


def test_balanced_labels_give_about_one_sixth_and_ci_contains_mean():
    idx = _index(200)
    res = U.simulate(idx, R=2000, seed=1)
    pooled = res["all"]["pooled"]
    assert pooled["mean"] == pytest.approx(1 / 6, abs=0.01)
    assert pooled["ci95"][0] < pooled["mean"] < pooled["ci95"][1]
    assert set(res["all"]) == {"pooled", *MT.TEST_MAPS}
    assert res["unambiguous"]["pooled"]["n"] == sum(not r["ambiguous"] for r in idx)


def test_same_seed_same_result_and_close_to_the_analytic_approximation():
    idx = _index(100, skew=True)
    a, b = U.simulate(idx, R=500, seed=7), U.simulate(idx, R=500, seed=7)
    assert a == b
    approx = U.analytic_approximation([r["label"] for r in idx])
    assert a["all"]["pooled"]["mean"] == pytest.approx(approx, abs=0.01)


def test_chunking_does_not_change_the_draws():
    idx = _index(30)
    assert U.simulate(idx, R=300, seed=3, chunk=300) == U.simulate(idx, R=300, seed=3, chunk=64)
