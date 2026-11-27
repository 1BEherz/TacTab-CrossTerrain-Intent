"""Tests for the preregistered Round 3 selection (intentcot/round3/select.py)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from intentcot.round3 import closed
from intentcot.round3 import select as SEL
from intentcot.round3.features import LABELS

IDS = ["YearZeroLE/1/%d" % i for i in range(12)]
TRUTH = [LABELS[i % 6] for i in range(12)]
REF = dict(zip(IDS, TRUTH))


def _jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")


def _scores(pred):
    s = [-5.0] * 6
    s[LABELS.index(pred)] = -0.1
    return s


def _preds(n_wrong):
    """Predictions with the first n_wrong rows shifted by one class."""
    return [LABELS[(LABELS.index(t) + (1 if i < n_wrong else 0)) % 6] for i, t in enumerate(TRUTH)]


def _a1_job(root, name, wrong_by_epoch):
    job = root / "jobs" / name
    for epoch, n_wrong in enumerate(wrong_by_epoch, 1):
        preds = _preds(n_wrong)
        _jsonl(job / "scores" / ("epoch_%d.jsonl" % epoch),
               [{"sample_id": s, "label": t, "scores": _scores(p), "pred": p} for s, t, p in zip(IDS, TRUTH, preds)])
    _json(job / "adapters_sha256.json", {str(e): {"adapter_model.safetensors": "%064d" % e}
                                         for e in range(1, len(wrong_by_epoch) + 1)})
    return job


def _small_job(root, name, condition, n_wrong, selected, trace, model="model.joblib"):
    job = root / "jobs" / name
    preds = _preds(n_wrong)
    _jsonl(job / "val_predictions.jsonl", [{"condition": condition, "sample_id": s, "label": t, "pred": p}
                                           for s, t, p in zip(IDS, TRUTH, preds)])
    sel = dict(selected, validation_macro_f1=SEL.f1_report(TRUTH, preds)["macro_f1"])
    _json(job / "selected.json", sel)
    _json(job / "trace.json", trace)
    if model:
        (job / model).write_bytes(b"weights-" + name.encode())
    return job


def test_macro_f1_fixed_six_classes_with_absent_class_zero():
    rep = SEL.f1_report(["gain_height", "gain_height"], ["gain_height", "occupy_high"])
    assert rep["per_class_f1"]["gain_height"] == pytest.approx(2 / 3)
    assert rep["per_class_f1"]["occupy_high"] == 0.0
    assert rep["per_class_f1"]["break_contact"] == 0.0
    assert rep["macro_f1"] == pytest.approx((2 / 3) / 6)


def test_first_max_ties_go_to_earlier():
    assert SEL.first_max([0.5, 0.7, 0.7, 0.6]) == 1
    assert SEL.first_max([0.9]) == 0


def test_a1_job_selects_best_epoch_and_reports_every_epoch(tmp_path):
    job = _a1_job(tmp_path, "A1_primary_s0", [4, 1, 2])
    rep = SEL.a1_job(job, REF)
    assert rep["selected_epoch"] == 2
    assert set(rep["epochs"]) == {"1", "2", "3"}
    assert rep["epochs"]["2"]["macro_f1"] > rep["epochs"]["3"]["macro_f1"]
    assert rep["validation_macro_f1"] == rep["epochs"]["2"]["macro_f1"]
    assert rep["adapter_sha256"]["adapter_model.safetensors"] == "%064d" % 2


def test_a1_job_epoch_tie_goes_to_earlier_epoch(tmp_path):
    job = _a1_job(tmp_path, "A1_S4_s1", [3, 1, 1])
    assert SEL.a1_job(job, REF)["selected_epoch"] == 2


def test_a1_job_refuses_pred_that_is_not_the_argmax(tmp_path):
    job = _a1_job(tmp_path, "A1_primary_s0", [0, 0, 0])
    path = job / "scores" / "epoch_1.jsonl"
    rows = [json.loads(l) for l in path.read_text().splitlines()]
    rows[0]["pred"] = LABELS[(LABELS.index(rows[0]["pred"]) + 1) % 6]
    _jsonl(path, rows)
    with pytest.raises(ValueError, match="argmax"):
        SEL.a1_job(job, REF)


@pytest.mark.parametrize("mutate", ["drop", "duplicate", "label"])
def test_rows_must_match_validation_reference(tmp_path, mutate):
    job = _a1_job(tmp_path, "A1_primary_s0", [0, 0, 0])
    path = job / "scores" / "epoch_2.jsonl"
    rows = [json.loads(l) for l in path.read_text().splitlines()]
    if mutate == "drop":
        rows = rows[1:]
    elif mutate == "duplicate":
        rows[1] = dict(rows[0])
    else:
        rows[0]["label"] = LABELS[(LABELS.index(rows[0]["label"]) + 1) % 6]
    _jsonl(path, rows)
    with pytest.raises(ValueError):
        SEL.a1_job(job, REF)


def test_small_job_recomputes_and_checks_selected_value(tmp_path):
    trace = [{"C": 0.01, "validation_macro_f1": 0.1}, {"C": 0.1, "validation_macro_f1": SEL.f1_report(TRUTH, _preds(2))["macro_f1"]}]
    job = _small_job(tmp_path, "A2_primary", "primary", 2, {"C": 0.1}, trace)
    rep = SEL.small_job(job, REF, "primary")
    assert rep["validation_macro_f1"] == pytest.approx(SEL.f1_report(TRUTH, _preds(2))["macro_f1"])
    assert rep["selected"]["C"] == 0.1
    assert rep["model_file"] == "model.joblib"
    sel = json.loads((job / "selected.json").read_text())
    sel["validation_macro_f1"] += 0.01
    _json(job / "selected.json", sel)
    with pytest.raises(ValueError, match="selected.json"):
        SEL.small_job(job, REF, "primary")


def test_small_job_refuses_selection_that_is_not_the_first_trace_maximum(tmp_path):
    best = SEL.f1_report(TRUTH, _preds(2))["macro_f1"]
    trace = [{"hidden": [64], "epoch": 1, "validation_macro_f1": best},
             {"hidden": [64], "epoch": 2, "validation_macro_f1": best}]
    job = _small_job(tmp_path, "A3_primary_s0", "primary", 2, {"hidden": [64], "epoch": 2}, trace)
    with pytest.raises(ValueError, match="trace"):
        SEL.small_job(job, REF, "primary")


def test_best_of_uses_seed_means_and_refuses_exact_tie():
    means = {"A1": 0.8, "A2": 0.7, "A3": 0.82, "A4": 0.79}
    assert SEL.best_of(means, ("A2", "A3", "A4")) == "A3"
    assert SEL.best_of(means, ("A1", "A2", "A3", "A4")) == "A3"
    with pytest.raises(ValueError, match="tie"):
        SEL.best_of({"A2": 0.7, "A3": 0.7}, ("A2", "A3"))


def test_verify_files_detects_changed_file(tmp_path):
    (tmp_path / "a.txt").write_bytes(b"x")
    (tmp_path / "FILES.sha256").write_text("%s  a.txt\n" % hashlib.sha256(b"x").hexdigest())
    assert SEL.verify_files(tmp_path) == 1
    (tmp_path / "a.txt").write_bytes(b"y")
    with pytest.raises(ValueError, match="SHA"):
        SEL.verify_files(tmp_path)


def test_load_reference_refuses_test_features(tmp_path):
    with closed.enforcing():
        with pytest.raises(closed.ClosedDataError):
            SEL.load_reference(closed.ROOT / "data/intent/round3_features_v1/test_full_T16.npz")


def test_load_reference_reads_npz(tmp_path):
    path = tmp_path / "validation_full_T16.npz"
    np.savez(path, sample_id=np.array(IDS), label=np.array([LABELS.index(t) for t in TRUTH]))
    assert SEL.load_reference(path) == REF


def test_selection_end_to_end_on_synthetic_runs(tmp_path):
    r2, r3 = tmp_path / "small_01", tmp_path / "formal_01"
    lr_trace = lambda n: [{"C": 0.01, "validation_macro_f1": SEL.f1_report(TRUTH, _preds(n))["macro_f1"]}]
    ep_trace = lambda n, h: [{"hidden": h, "epoch": 1, "validation_macro_f1": SEL.f1_report(TRUTH, _preds(n))["macro_f1"]}]
    for cond in SEL.CONDITIONS:
        _small_job(r2, "A2_%s" % cond, cond, 3, {"C": 0.01}, lr_trace(3))
        for s in SEL.SEEDS:
            _small_job(r2, "A3_%s_s%d" % (cond, s), cond, 2, {"hidden": [64], "epoch": 1}, ep_trace(2, [64]))
            _small_job(r2, "A4_%s_s%d" % (cond, s), cond, 4, {"hidden": 64, "epoch": 1}, ep_trace(4, 64), model="model.pt")
            _a1_job(r3, "A1_%s_s%d" % (cond, s), [3, 1, 2])
    _small_job(r2, "A5_S4", "S4", 5, {"C": 0.01}, lr_trace(5))
    a6 = r2 / "jobs" / "A6"
    _jsonl(a6 / "val_predictions.jsonl", [{"condition": c, "sample_id": s, "label": t, "pred": LABELS[0]}
                                          for c in SEL.CONDITIONS for s, t in zip(IDS, TRUTH)])
    a6_f1 = SEL.f1_report(TRUTH, [LABELS[0]] * 12)["macro_f1"]
    _json(a6 / "selected.json", {c: {"majority_label_index": 0, "validation_macro_f1": a6_f1} for c in SEL.CONDITIONS})
    _json(a6 / "trace.json", {c: [] for c in SEL.CONDITIONS})
    a7 = r3 / "jobs" / "A7_primary" / "scores" / "zero_shot.jsonl"
    _jsonl(a7, [{"sample_id": s, "label": t, "scores": _scores(p), "pred": p} for s, t, p in zip(IDS, TRUTH, _preds(6))])

    sel = SEL.build_selection(r2, r3, REF)
    assert sel["best_small_model"]["arm"] == "A3"
    assert sel["best_arm"]["arm"] == "A1"
    a1 = sel["runs"]["A1"]["primary"]["0"]
    assert a1["selected_epoch"] == 2 and set(a1["epochs"]) == {"1", "2", "3"}
    assert sel["runs"]["A2"]["primary"]["seeds_reported"] == [0, 1, 2]
    assert set(sel["runs"]["A6"]) == set(SEL.CONDITIONS)
    assert sel["runs"]["A7"]["primary"]["source"].endswith("zero_shot.jsonl")
    assert sel["runs"]["A5"]["S4"]["validation_macro_f1"] == pytest.approx(SEL.f1_report(TRUTH, _preds(5))["macro_f1"])
    assert sel["arm_means"]["primary"]["A1"] == pytest.approx(SEL.f1_report(TRUTH, _preds(1))["macro_f1"])
    for run in (sel["runs"]["A3"]["primary"]["0"], a1):
        assert set(run["per_class_f1"]) == set(LABELS)
