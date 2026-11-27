"""Desktop test-stage predictions: the same predict path reproduces the stored validation predictions."""
from __future__ import annotations

import json

import pytest

from intentcot.round3.teststage import predict as PR


def test_model_registry_covers_every_saved_model():
    models = PR.model_jobs()
    names = {m["name"] for m in models}
    assert {"A2_primary", "A2_S4", "A2_S5", "A5_S4", "A8LR", "A2_T2", "A2_T4"} <= names
    assert sum(n.startswith("A3_") and "_T" not in n for n in names) == 9
    assert sum(n.startswith("A4_") and "_T" not in n for n in names) == 9
    assert sum(n.startswith("A8MLP_") for n in names) == 3
    assert sum(n.startswith(("A3_T", "A4_T")) for n in names) == 12
    for m in models:
        assert m["features"] in PR.FEATURES
        assert m["shift"] == (m["features"] == "full_T16")


@pytest.mark.parametrize("name", ["A8LR", "A8MLP_s1", "A2_T2", "A4_T4_s0", "A3_S5_s2", "A4_primary_s1", "A5_S4"])
def test_predict_reproduces_stored_validation_predictions(name):
    job = {m["name"]: m for m in PR.model_jobs()}[name]
    arr = PR.load_features("validation", job["features"])
    rows = PR.predict_job(job, arr)
    stored = {}
    for line in (job["dir"] / "val_predictions.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r.get("condition", job.get("condition")) == job.get("condition") or "condition" not in r:
            stored[r["sample_id"]] = r["pred"]
    assert len(rows) == len(stored) == 2400
    assert sum(stored[r["sample_id"]] == r["pred"] for r in rows) == 2400


def test_prior_rows_are_constant_majority():
    rows = PR.prior_rows({"sample_id": ["a", "b"], "label": [0, 3]}, majority_index=2)
    assert [r["pred"] for r in rows] == ["exposed_approach"] * 2 and rows[1]["label"] == "open_flank"
