"""RR-01 (runs/round3/reruns/implementation_note.md section 1): LOMO report from the R3-04 predictions."""
import numpy as np
import pytest

from intentcot.round3.supp import lomo_report as L

LABELS = L.LABELS


def _rows(ids, labels, preds):
    return [{"sample_id": i, "label": LABELS[a], "pred": LABELS[b]} for i, a, b in zip(ids, labels, preds)]


def test_fold_report_fixed_six_classes():
    rows = _rows(["M/1/0", "M/1/1", "M/2/0", "M/2/1"], [0, 1, 0, 1], [0, 0, 0, 1])
    rep = L.fold_report(rows)
    f_gain = 2 * 2 / (3 + 2)
    f_occ = 2 * 1 / (2 + 1)
    assert rep["macro_f1"] == pytest.approx((f_gain + f_occ) / 6)
    assert rep["per_class_f1"]["gain_height"] == pytest.approx(f_gain)
    assert rep["per_class_f1"]["break_contact"] == 0.0
    assert rep["n"] == 4


def test_check_fold_accepts_exact_cover():
    ids = np.array(["A/1/0", "A/1/1", "B/1/0"])
    labels = np.array([0, 1, 2])
    rows = _rows(["A/1/0", "A/1/1"], [0, 1], [0, 0])
    L.check_fold(rows, "A", ids, labels, {"n_held": 2, "n_fit": 1, "fixed": True})


@pytest.mark.parametrize("bad", ["missing", "label", "n_held", "n_fit", "fixed"])
def test_check_fold_stops(bad):
    ids = np.array(["A/1/0", "A/1/1", "B/1/0"])
    labels = np.array([0, 1, 2])
    rows = _rows(["A/1/0", "A/1/1"], [0, 1], [0, 0])
    sel = {"n_held": 2, "n_fit": 1, "fixed": True}
    if bad == "missing":
        rows = rows[:1]
    elif bad == "label":
        rows[0]["label"] = LABELS[3]
    elif bad == "fixed":
        sel["fixed"] = False
    else:
        sel[bad] += 1
    with pytest.raises(ValueError):
        L.check_fold(rows, "A", ids, labels, sel)


def test_summary_stats_and_spearman():
    per = {"m%d" % i: v for i, v in enumerate([0.5, 0.7, 0.6, 0.9])}
    stats = {"m%d" % i: {"high_frac": h, "choke_density": c}
             for i, (h, c) in enumerate([(0.1, 0.4), (0.3, 0.2), (0.2, 0.3), (0.4, 0.1)])}
    s = L.summary(per, list(per), stats)
    assert s["mean"] == pytest.approx(0.675)
    assert s["std_ddof1"] == pytest.approx(np.std([0.5, 0.7, 0.6, 0.9], ddof=1))
    assert s["std_ddof0"] == pytest.approx(np.std([0.5, 0.7, 0.6, 0.9]))
    assert (s["min"], s["max"]) == (0.5, 0.9)
    assert (s["min_map"], s["max_map"]) == ("m0", "m3")
    assert s["spearman_high_frac"]["rho"] == pytest.approx(1.0)
    assert s["spearman_choke_density"]["rho"] == pytest.approx(-1.0)


def test_compare_with_r3_04_stops_on_difference():
    mine = {"mean": 0.8, "spearman_high_frac": {"rho": 0.1, "p": 0.5}, "spearman_choke_density": {"rho": 0.2, "p": 0.6}}
    ref = {"mean": 0.8, "spearman_high_frac": [0.1, 0.5], "spearman_choke_density": [0.2, 0.6]}
    L.compare_with_r3_04(mine, ref)
    with pytest.raises(ValueError):
        L.compare_with_r3_04(dict(mine, mean=0.8000001), ref)
    with pytest.raises(ValueError):
        L.compare_with_r3_04(dict(mine, spearman_high_frac={"rho": 0.11, "p": 0.5}), ref)


def test_registered_hyperparameters_are_checked():
    L.check_hyperparameters("A3", {"hidden": [64], "epoch": 13, "fixed": True})
    with pytest.raises(ValueError):
        L.check_hyperparameters("A3", {"hidden": [64], "epoch": 12, "fixed": True})
