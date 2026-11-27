"""R3-02 small models (A2 LR, A3 MLP, A4 GRU, A5 visibility LR, A6 prior) on dell CPU."""
import json
from pathlib import Path

import numpy as np
import pytest

from intentcot.round3 import closed as C
from intentcot.round3 import features as R
from intentcot.round3.small import data as D
from intentcot.round3.small import job as J
from intentcot.round3.small import models as M
from intentcot.round3.small import run as RUN


def fake_npz(path, n, T, obs, seed=0):
    rng = np.random.default_rng(seed)
    width = 11 if obs == "natural" else 10
    label = rng.integers(0, 6, n)
    seq = rng.normal(size=(n, T, width))
    seq[:, :, 0] += label[:, None]  # separable through the first channel
    if obs == "natural":
        seq[:, :, -1] = rng.integers(0, 2, (n, T))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, sample_id=np.array(["m/%d/%d" % (seed, i) for i in range(n)]), label=label,
                        ambiguous=np.zeros(n, bool), seq=seq, patch=rng.normal(size=(n, 162)),
                        never_seen=(rng.random(n) < 0.3).astype(np.int64) if obs == "natural" else np.zeros(n, np.int64))
    return path


def fake_data(tmp_path, n_train=120, n_val=60):
    d = tmp_path / "data"
    for split, n, s in (("train", n_train, 1), ("validation", n_val, 2)):
        for obs, T in (("full", 16), ("full", 8), ("natural", 16)):
            fake_npz(d / ("%s_%s_T%d.npz" % (split, obs, T)), n, T, obs, seed=s)
    return d


def test_conditions_and_paths(tmp_path):
    assert D.CONDITIONS == {"primary": ("full", 16), "S5": ("full", 8), "S4": ("natural", 16)}
    assert D.npz_path(tmp_path, "validation", "S4").name == "validation_natural_T16.npz"
    with pytest.raises(ValueError):
        D.npz_path(tmp_path, "test", "primary")


def test_load_refuses_closed_paths(tmp_path):
    root = tmp_path / "repo"
    fake_npz(root / "data/intent/round3_features_v1/test_full_T16.npz", 5, 16, "full")
    with pytest.raises(C.ClosedDataError):
        D.load_file(root / "data/intent/round3_features_v1/test_full_T16.npz", "full", guard=C.Guard(root))


@pytest.mark.parametrize("obs,T", [("full", 16), ("natural", 16)])
def test_encodings_equal_the_frozen_per_sample_functions(tmp_path, obs, T):
    arr = D.load_file(fake_npz(tmp_path / "x.npz", 7, T, obs), obs)
    rows = [D.feature_dict(arr, i) for i in range(7)]
    assert np.allclose(D.encode(arr, "lr"), np.stack([R.encode_lr(f) for f in rows]))
    assert np.allclose(D.encode(arr, "mlp"), np.stack([R.encode_mlp(f) for f in rows]))
    seq, static = D.encode(arr, "gru")
    assert np.allclose(seq, np.stack([R.encode_gru(f)[0] for f in rows]))
    assert static.shape[1] == (163 if obs == "natural" else 162)
    if obs == "natural":
        assert np.allclose(D.encode(arr, "vis"), np.stack([R.encode_visibility(f) for f in rows]))


def test_macro_f1_matches_the_project_metric():
    from intentcot.common.metrics import classification_metrics
    rng = np.random.default_rng(4)
    y, p = rng.integers(0, 6, 300), rng.integers(0, 5, 300)
    assert M.macro_f1(y, p) == pytest.approx(classification_metrics(y.tolist(), p.tolist())["macro_f1"])


def test_lr_tries_the_registered_grid_and_keeps_the_earlier_point_on_ties():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 6, 200)
    X = rng.normal(size=(200, 5)) + y[:, None]
    res = M.fit_lr(X, y, X, y, seed=0)
    assert [t["C"] for t in res["trace"]] == list(M.LR_C_GRID)
    best = max(t["validation_macro_f1"] for t in res["trace"])
    assert res["selected"]["C"] == next(t["C"] for t in res["trace"] if t["validation_macro_f1"] == best)


def test_mlp_epoch_selection_with_patience_over_both_grid_points():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 6, 150)
    X = rng.normal(size=(150, 6)) + y[:, None]
    res = M.fit_mlp(X, y, X, y, seed=0, max_epochs=12, patience=3)
    assert {tuple(t["hidden"]) for t in res["trace"]} == set(M.MLP_HIDDEN)
    for h in M.MLP_HIDDEN:
        epochs = [t["epoch"] for t in res["trace"] if tuple(t["hidden"]) == h]
        assert epochs == list(range(1, len(epochs) + 1)) and len(epochs) <= 12
    best = max(t["validation_macro_f1"] for t in res["trace"])
    first = next(t for t in res["trace"] if t["validation_macro_f1"] == best)
    assert (res["selected"]["hidden"], res["selected"]["epoch"]) == (list(first["hidden"]), first["epoch"])


@pytest.mark.parametrize("static_dim", [162, 163])
def test_gru_learns_separable_data_and_is_reproducible(static_dim):
    rng = np.random.default_rng(2)
    y = rng.integers(0, 6, 160)
    seq = rng.normal(size=(160, 8, 4))
    seq[:, :, 0] += y[:, None]
    static = rng.normal(size=(160, static_dim))
    a = M.fit_gru(seq, static, y, seq, static, y, seed=0, max_epochs=40, patience=40, hidden_grid=(8,))
    b = M.fit_gru(seq, static, y, seq, static, y, seed=0, max_epochs=40, patience=40, hidden_grid=(8,))
    assert a["trace"] == b["trace"] and a["selected"]["validation_macro_f1"] > 0.5
    assert a["model"]["static_dim"] == static_dim and a["model"]["state_dict"]["static.weight"].shape == (32, static_dim)


def test_prior_and_uniform_expectation():
    ytr = np.array([0, 0, 0, 1, 2, 3, 4, 5])
    yva = np.array([0, 1, 2, 3, 4, 5])
    res = M.prior(ytr, yva)
    assert (res["val_pred"] == 0).all()
    p = np.bincount(yva, minlength=6) / len(yva)
    assert res["selected"]["uniform_random_expected_macro_f1"] == pytest.approx(float(np.mean(2 * p / 6 / (p + 1 / 6))))


def test_plan_has_the_preregistered_jobs():
    jobs = RUN.plan_jobs()
    ids = {j["job_id"] for j in jobs}
    assert {"A2_%s" % c for c in D.CONDITIONS} <= ids and "A5_S4" in ids and "A6" in ids
    assert {"A3_%s_s%d" % (c, s) for c in D.CONDITIONS for s in (0, 1, 2)} <= ids
    assert {"A4_%s_s%d" % (c, s) for c in D.CONDITIONS for s in (0, 1, 2)} <= ids
    assert len(jobs) == 3 + 9 + 9 + 1 + 1


@pytest.mark.parametrize("arm,condition", [("A2", "primary"), ("A3", "S5"), ("A4", "S4"), ("A5", "S4"), ("A6", None)])
def test_job_writes_trace_selection_predictions_and_model(tmp_path, arm, condition):
    spec = {"job_id": "x", "arm": arm, "condition": condition, "seed": 0, "data_dir": str(fake_data(tmp_path)),
            "out_dir": str(tmp_path / "out"), "max_epochs": 4, "patience": 2, "gru_hidden": [8]}
    status = J.run_job(spec)
    out = Path(spec["out_dir"])
    assert status["state"] == "COMPLETED", status.get("error")
    selected = json.loads((out / "selected.json").read_text(encoding="utf-8"))
    preds = [json.loads(l) for l in (out / "val_predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    assert selected and preds and all({"sample_id", "label", "pred"} <= set(p) for p in preds)
    if arm != "A6":
        assert (out / "model.joblib").is_file() or (out / "model.pt").is_file()
    assert {"validation_macro_f1"} <= set(selected) or arm == "A6"
