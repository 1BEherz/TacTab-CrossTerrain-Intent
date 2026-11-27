"""X1 / X2 tables (supplement_v1_addendum4 section 4)."""
from __future__ import annotations

import pytest

from intentcot.round3.features import LABELS
from intentcot.round3.teststage import metrics as MT
from intentcot.round3.teststage import xmetrics as XM


def _index():
    idx = []
    for m in MT.TEST_MAPS:
        for e in range(8):
            for k in range(3):
                idx.append({"sample_id": "%s/%d/%d" % (m, e, k), "map": m, "seed": e, "arena_id": e % 4,
                            "label": LABELS[(e + k) % 6], "ambiguous": False})
    return idx


def test_scale_table_rows_and_difference_to_a4():
    idx = _index()
    good = {r["sample_id"]: r["label"] for r in idx}
    half = {r["sample_id"]: (r["label"] if r["seed"] % 2 else LABELS[0]) for r in idx}
    arms = {"0.5B": [half] * 3, "1.5B": [good] * 3, "7B": [good] * 3, "A4": [half] * 3}
    t = XM.scale_table(idx, arms, B=200)
    assert list(t) == ["0.5B", "1.5B", "7B", "A4"]
    assert t["1.5B"]["pooled"] == pytest.approx(1.0)
    assert t["0.5B"]["minus_A4"]["estimate"] == pytest.approx(0.0)
    lo, hi = t["7B"]["minus_A4"]["arena_ci"]
    assert lo <= t["7B"]["minus_A4"]["estimate"] <= hi
    assert "minus_A4" not in t["A4"]
    assert set(t["7B"]) >= {"FractureLE", "OdysseyLE", "RedshiftLE", "pooled", "per_seed_pooled", "minus_A4"}


def test_early_table_from_x2_preds_and_registered_results():
    idx = _index()
    good = {r["sample_id"]: r["label"] for r in idx}
    half = {r["sample_id"]: (r["label"] if r["seed"] % 2 else LABELS[0]) for r in idx}
    x2 = {2: [half] * 3, 4: [good] * 3}
    arm = lambda v: {"pooled": {"mean": v, "per_seed": [v] * 3}}
    res = {c: {"all": {a: arm(0.5) for a in ("A1", "A2", "A3", "A4", "O1", "O2")}} for c in ("T2", "T4", "S5", "primary")}
    t = XM.early_table(idx, x2, res)
    assert list(t) == ["T2", "T4", "T8", "T16"]
    assert t["T4"]["A1"]["pooled"] == pytest.approx(1.0)
    assert t["T2"]["A1"]["pooled"] == pytest.approx(MT.point(idx, half)["macro_f1"])
    assert t["T8"]["A1"]["pooled"] == 0.5 and t["T16"]["A2"]["pooled"] == 0.5
    assert set(t["T2"]) == {"A1", "A2", "A3", "A4", "O1", "O2"}


def test_main_without_x1_writes_only_the_early_table(tmp_path, monkeypatch):
    monkeypatch.setattr(XM, "OUT", tmp_path)
    called = {}
    def fake_run(x1, x2):
        called["args"] = (x1, x2)
        return {"X2_early": {}}
    monkeypatch.setattr(XM, "_run", fake_run)
    XM.main(["--x2-run", "r2"])
    assert called["args"] == (None, "r2")
    assert (tmp_path / "x2_results.json").exists() and not (tmp_path / "x_results.json").exists()
