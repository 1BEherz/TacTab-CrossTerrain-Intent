"""S1 descriptive diagnostic (exploratory, post hoc; user request after 595bf93): per-class F1, predicted-label
distribution change, correlation with the k-shot class distribution. Synthetic data only."""
import numpy as np
import pytest

from intentcot.round3.teststage import s1diag as SD

L = SD.LABELS


def test_per_class_f1_fixed_six_classes():
    labels = [L[0], L[0], L[1], L[2]]
    preds = [L[0], L[1], L[1], L[3]]
    f = SD.per_class_f1(labels, preds)
    assert list(f) == list(L)
    assert f[L[0]] == pytest.approx(2 / 3) and f[L[1]] == pytest.approx(2 / 3)
    assert f[L[2]] == 0.0 and f[L[3]] == 0.0 and f[L[4]] == 0.0 and f[L[5]] == 0.0


def test_distribution_sums_to_one_and_counts_absent_classes():
    d = SD.distribution([L[0], L[0], L[5], L[2]])
    assert list(d) == list(L) and sum(d.values()) == pytest.approx(1.0)
    assert d[L[0]] == 0.5 and d[L[1]] == 0.0


def test_pearson_over_six_classes():
    a = {l: v for l, v in zip(L, [0.1, 0.2, 0.3, 0.1, 0.2, 0.1])}
    assert SD.pearson(a, a) == pytest.approx(1.0)
    b = {l: -v for l, v in a.items()}
    assert SD.pearson(a, b) == pytest.approx(-1.0)
    assert SD.pearson(a, {l: 1 / 6 for l in L}) is None  # constant vector: undefined, reported as null
    assert SD.pearson(a, dict(zip(L, [0.3, 0.1, 0.0, 0.2, 0.2, 0.2]))) == pytest.approx(
        float(np.corrcoef([0.1, 0.2, 0.3, 0.1, 0.2, 0.1], [0.3, 0.1, 0.0, 0.2, 0.2, 0.2])[0, 1]))


def test_mean_ignores_undefined_and_reports_count():
    assert SD.mean_defined([0.5, None, 0.1]) == {"mean": pytest.approx(0.3), "n_defined": 2, "n": 3}
    assert SD.mean_defined([None]) == {"mean": None, "n_defined": 0, "n": 1}


# ---------------------------------------------------------------- supplement 3

def test_delta_r_correlates_the_shift_with_the_kshot_excess_over_uniform():
    p0 = dict(zip(L, [1 / 6] * 6))
    pk = dict(zip(L, [0.30, 0.10, 0.15, 0.15, 0.15, 0.15]))
    shot = dict(zip(L, [0.50, 0.00, 0.125, 0.125, 0.125, 0.125]))
    want = float(np.corrcoef([pk[c] - p0[c] for c in L], [shot[c] - 1 / 6 for c in L])[0, 1])
    assert SD.delta_r(pk, p0, shot) == pytest.approx(want)
    assert SD.delta_r(p0, p0, shot) is None  # no shift: undefined


def test_summary_reports_mean_median_min_max_over_defined_values():
    s = SD.summary([0.2, None, -0.4, 0.5])
    assert s == {"mean": pytest.approx(0.1), "median": pytest.approx(0.2), "min": -0.4, "max": 0.5, "n_defined": 3, "n": 4}
    assert SD.summary([None]) == {"mean": None, "median": None, "min": None, "max": None, "n_defined": 0, "n": 1}


def test_definitions_are_an_explicit_dict_and_small_files_come_from_small_only():
    assert isinstance(SD.DEFINITIONS, dict)
    assert {"per_class_f1", "distribution", "correlation", "delta_correlation"} <= set(SD.DEFINITIONS)
    assert SD.small_file("A4_FractureLE_k0.jsonl") == SD.SMALL / "A4_FractureLE_k0.jsonl"
