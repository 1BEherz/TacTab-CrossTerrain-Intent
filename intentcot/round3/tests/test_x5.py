"""X5 from-scratch baselines (supplement_v1_addendum7 section 3; implementation note section 2)."""
from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pytest

from intentcot.round3 import closed as C
from intentcot.round3.features import LABELS
from intentcot.round3.small import data as D
from intentcot.round3.teststage import metrics as MT
from intentcot.round3.teststage import predict as P
from intentcot.round3.teststage import x5metrics as X5M
from intentcot.round3.x5 import infer as XI
from intentcot.round3.x5 import job as XJ
from intentcot.round3.x5 import models as XM
from intentcot.round3.x5 import run as XR
from intentcot.round3.x5 import select as XS

HAS_VENDOR = (XJ.VENDOR / "sktime").is_dir()
REAL = C.ROOT / "data/intent/round3_features_v1"


def fake_npz(path, n, seed):
    rng = np.random.default_rng(seed)
    label = rng.integers(0, 6, n)
    seq = rng.normal(size=(n, 16, 10))
    seq[:, :, 0] += 2 * label[:, None]  # level signal (MiniRocket kernels sum to zero, so it cannot see this one)
    seq[:, :, 1:] += 3 * np.sin(2 * np.pi * (label[:, None] + 1) * np.arange(16)[None, :] / 16)[:, :, None]  # frequency signal
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, sample_id=np.array(["m/%d/%d" % (seed, i) for i in range(n)]), label=label,
                        ambiguous=np.zeros(n, bool), seq=seq, patch=rng.normal(size=(n, 162)), never_seen=np.zeros(n, np.int64))


def fake_data(tmp_path, n_train=180, n_val=90):
    d = tmp_path / "data"
    fake_npz(d / "train_full_T16.npz", n_train, 1)
    fake_npz(d / "validation_full_T16.npz", n_val, 2)
    return d


def _a4_inputs(data_dir, split):
    arr = D.load(data_dir, split, "primary")
    return D.encode(arr, "gru")


# ---------------------------------------------------------------- registered settings

def test_registered_grid_alphas_and_jobs():
    assert XM.TF_GRID == tuple({"d_model": d, "layers": n, "lr": lr} for d in (32, 64) for n in (1, 2) for lr in (1e-3, 3e-4))
    assert len(XM.TF_GRID) == 8
    assert (XM.TF_HEADS, XM.TF_DROPOUT, XM.TF_STATIC_OUT, XM.TF_BATCH, XM.TF_MAX_EPOCHS, XM.TF_PATIENCE) == (4, 0.1, 32, 128, 100, 10)
    assert XM.MR_ALPHAS == (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0)
    assert XM.MR_NUM_KERNELS == 10000
    jobs = XR.plan_jobs()
    assert sorted(j["job_id"] for j in jobs) == sorted("%s_s%d" % (m, s) for m in ("X5-TF", "X5-MR") for s in (0, 1, 2))


# ---------------------------------------------------------------- inputs identical to A4

def test_inputs_are_byte_identical_to_a4_on_fake_data(tmp_path):
    d = fake_data(tmp_path)
    for split in ("train", "validation"):
        _, s, c = XJ.inputs(d, split)
        s4, c4 = _a4_inputs(d, split)
        assert s.dtype == s4.dtype and c.dtype == c4.dtype
        assert s.tobytes() == s4.tobytes() and c.tobytes() == c4.tobytes()


def test_test_stage_loader_gives_the_same_bytes_as_the_training_loader(tmp_path, monkeypatch):
    d = fake_data(tmp_path)
    monkeypatch.setattr(P, "FEAT", d)
    arr = P.load_features("validation", "full_T16")
    s, c = D.encode(arr, "gru")
    _, s5, c5 = XJ.inputs(d, "validation")
    assert s.tobytes() == s5.tobytes() and c.tobytes() == c5.tobytes()


@pytest.mark.skipif(not (REAL / "validation_full_T16.npz").is_file(), reason="Round 3 features not on this machine")
def test_inputs_are_byte_identical_to_a4_on_the_round3_features(monkeypatch):
    for split in ("train", "validation"):
        _, s, c = XJ.inputs(REAL, split)
        s4, c4 = _a4_inputs(REAL, split)
        assert s.tobytes() == s4.tobytes() and c.tobytes() == c4.tobytes()
        assert s.shape[1:] == (16, 10) and c.shape[1] == 162
    monkeypatch.setattr(P, "FEAT", REAL)
    s, c = D.encode(P.load_features("validation", "full_T16"), "gru")
    _, s5, c5 = XJ.inputs(REAL, "validation")
    assert s.tobytes() == s5.tobytes() and c.tobytes() == c5.tobytes()


def test_training_refuses_test_features(tmp_path):
    d = tmp_path / "data"
    fake_npz(d / "test_full_T16.npz", 10, 3)
    with pytest.raises(ValueError):
        D.load(d, "test", "primary")


def test_standardisation_is_the_a4_rule():
    rng = np.random.default_rng(0)
    s_tr, s_va = rng.normal(size=(20, 16, 10)), rng.normal(size=(5, 16, 10))
    c_tr, c_va = rng.normal(size=(20, 162)), rng.normal(size=(5, 162))
    c_tr[:, 3] = 7.0
    (a, b), (e, f), norm = XM.standardise_inputs(s_tr, c_tr, (s_va,), (c_va,))
    from intentcot.round3.small import models as M
    (a4, b4), _, _ = M._standardise(s_tr, s_va, axes=(0, 1))
    (e4, f4), _, _ = M._standardise(c_tr, c_va, axes=0)
    assert np.array_equal(a, a4) and np.array_equal(b, b4) and np.array_equal(e, e4) and np.array_equal(f, f4)
    assert norm["static_std"][3] == 1.0


# ---------------------------------------------------------------- no pretrained weights

FORBIDDEN_ATTRS = {"load_state_dict", "from_pretrained", "load_from_checkpoint", "from_config"}
LOADERS = {"torch", "joblib", "pickle", "hub"}


def _loading_calls(path):
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    bad = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            f = node.func
            if f.attr in FORBIDDEN_ATTRS:
                bad.append(f.attr)
            if f.attr == "load" and isinstance(f.value, ast.Name) and f.value.id in LOADERS:
                bad.append("%s.load" % f.value.id)
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] + ([node.module] if isinstance(node, ast.ImportFrom) and node.module else [])
            bad += [n for n in names if n and (n.startswith("transformers") or n.startswith("torchvision") or n == "timm")]
    return bad


@pytest.mark.parametrize("module", ["models.py", "job.py", "run.py"])
def test_training_code_loads_no_weights(module):
    path = Path(XM.__file__).parent / module
    assert _loading_calls(path) == []


def test_the_ast_guard_catches_weight_loading(tmp_path):
    p = tmp_path / "m.py"
    p.write_text("import torch\nnet.load_state_dict(torch.load('w.pt'))\n", encoding="utf-8")
    assert sorted(_loading_calls(p)) == ["load_state_dict", "torch.load"]


# ---------------------------------------------------------------- X5-TF

def test_transformer_structure_and_shapes():
    import torch
    net = XM.tf_net(10, 162, 16, 32, 2)
    assert len(net.encoder.layers) == 2
    layer = net.encoder.layers[0]
    assert layer.norm_first is False and layer.linear1.out_features == 64 and layer.self_attn.num_heads == 4
    assert net.encoder.norm is None
    assert tuple(net.pos.shape) == (1, 16, 32)
    out = net(torch.zeros(5, 16, 10), torch.zeros(5, 162))
    assert tuple(out.shape) == (5, 6)
    assert net.static.out_features == 32 and net.out.in_features == 32 + 32


def test_transformer_learns_is_reproducible_and_predicts_from_saved_state(tmp_path):
    d = fake_data(tmp_path)
    tr, s_tr, c_tr = XJ.inputs(d, "train")
    va, s_va, c_va = XJ.inputs(d, "validation")
    grid = XM.TF_GRID[:1]
    a = XM.fit_tf(s_tr, c_tr, tr["label"], s_va, c_va, va["label"], 0, max_epochs=40, patience=40, grid=grid)
    b = XM.fit_tf(s_tr, c_tr, tr["label"], s_va, c_va, va["label"], 0, max_epochs=40, patience=40, grid=grid)
    assert a["trace"] == b["trace"]
    assert a["selected"]["validation_macro_f1"] > 0.5
    assert np.array_equal(XI.tf_predict(a["model"], s_va, c_va), a["val_pred"])


def test_transformer_ties_keep_the_earlier_grid_point_and_epoch(tmp_path, monkeypatch):
    d = fake_data(tmp_path, 60, 30)
    tr, s_tr, c_tr = XJ.inputs(d, "train")
    va, s_va, c_va = XJ.inputs(d, "validation")
    monkeypatch.setattr(XM, "macro_f1", lambda y, p: 0.5)
    r = XM.fit_tf(s_tr, c_tr, tr["label"], s_va, c_va, va["label"], 0, max_epochs=20, patience=2, grid=XM.TF_GRID[:3])
    assert r["selected"]["grid_index"] == 0 and r["selected"]["epoch"] == 1
    # patience: epoch 1 sets the local best, epochs 2 and 3 are stale -> stop after epoch 3 on every grid point
    assert [t["epoch"] for t in r["trace"]] == [1, 2, 3] * 3


# ---------------------------------------------------------------- X5-MR

@pytest.mark.skipif(not HAS_VENDOR, reason="MiniRocket vendor directory missing")
def test_minirocket_versions_features_ties_and_saved_prediction(tmp_path, monkeypatch):
    XJ.add_vendor()
    assert XM.check_mr_versions() == XM.MR_VERSIONS
    d = fake_data(tmp_path, 400, 100)
    tr, s_tr, c_tr = XJ.inputs(d, "train")
    va, s_va, c_va = XJ.inputs(d, "validation")
    r = XM.fit_mr(s_tr, c_tr, tr["label"], s_va, c_va, va["label"], 0, alphas=(100.0, 1000.0))
    assert r["selected"]["n_minirocket_features"] == 9996 and r["selected"]["n_features"] == 9996 + 162
    assert r["selected"]["validation_macro_f1"] > 0.5
    assert np.array_equal(XI.mr_predict(r["model"], s_va, c_va), r["val_pred"])
    r2 = XM.fit_mr(s_tr, c_tr, tr["label"], s_va, c_va, va["label"], 0, alphas=(100.0, 1000.0))
    assert r["trace"] == r2["trace"]
    monkeypatch.setattr(XM, "macro_f1", lambda y, p: 0.5)
    r3 = XM.fit_mr(s_tr, c_tr, tr["label"], s_va, c_va, va["label"], 0, alphas=(1.0, 10.0, 100.0))
    assert r3["selected"]["alpha_index"] == 0 and r3["selected"]["alpha"] == 1.0


def test_minirocket_panel_layout():
    s = np.arange(2 * 16 * 10, dtype=float).reshape(2, 16, 10)
    p = XM.mr_panel(s)
    assert p.shape == (2, 10, 16) and p[1, 3, 5] == s[1, 5, 3] and p.dtype == np.float64


# ---------------------------------------------------------------- job, selection

@pytest.mark.parametrize("model", ["X5-TF"] + (["X5-MR"] if HAS_VENDOR else []))
def test_job_writes_outputs_and_the_saved_model_reproduces_validation(tmp_path, model):
    d = fake_data(tmp_path, 120, 60)
    jdir = tmp_path / "job"
    spec = {"job_id": "%s_s0" % model, "model": model, "seed": 0, "data_dir": str(d), "out_dir": str(jdir),
            "max_epochs": 3, "patience": 2, "grid": list(XM.TF_GRID[:1]), "alphas": [1.0]}
    st = XJ.run_job(spec)
    assert st["state"] == "COMPLETED", st.get("traceback")
    for f in ("status.json", "config.json", "trace.json", "selected.json", "val_predictions.jsonl", "timing.json"):
        assert (jdir / f).is_file()
    kind, m = XI.load(jdir)
    assert kind == model
    _, s_va, c_va = XJ.inputs(d, "validation")
    rows = [json.loads(l) for l in (jdir / "val_predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [LABELS[int(p)] for p in XI.predict(kind, m, s_va, c_va)] == [r["pred"] for r in rows]
    with pytest.raises(FileExistsError):
        XJ.run_job(spec)


def test_better_model_rule_ties_go_to_tf():
    assert XS.better_model({"X5-TF": 0.8, "X5-MR": 0.8}) == "X5-TF"
    assert XS.better_model({"X5-TF": 0.79, "X5-MR": 0.8}) == "X5-MR"
    assert XS.better_model({"X5-TF": 0.81, "X5-MR": 0.8}) == "X5-TF"


def test_selection_build_from_a_completed_run(tmp_path, monkeypatch):
    run = tmp_path / "run"
    monkeypatch.setattr(XS, "ROOT", tmp_path)
    monkeypatch.setattr(XS, "N_VALIDATION", 2)
    (run / "jobs").mkdir(parents=True)
    (run / "run_status.json").write_text(json.dumps({"state": "COMPLETED", "failed": []}))
    (run / "FILES.sha256").write_text("x")
    for m, f in (("X5-TF", [0.7, 0.8, 0.9]), ("X5-MR", [0.6, 0.9, 0.9])):
        for s in (0, 1, 2):
            j = run / "jobs" / ("%s_s%d" % (m, s))
            j.mkdir()
            (j / "status.json").write_text(json.dumps({"state": "COMPLETED"}))
            (j / "selected.json").write_text(json.dumps({"validation_macro_f1": f[s]}))
            (j / "val_predictions.jsonl").write_text('{"a": 1}\n{"a": 2}\n')
            (j / ("model.pt" if m == "X5-TF" else "model.joblib")).write_bytes(b"w")
    out = XS.build(run)
    assert out["seed_mean_validation_macro_f1"]["X5-TF"] == pytest.approx(0.8)
    assert out["better_model"] == "X5-TF" and out["validation_only"] is True
    assert set(out["selected"]) == {"%s_s%d" % (m, s) for m in ("X5-TF", "X5-MR") for s in (0, 1, 2)}


# ---------------------------------------------------------------- report

@pytest.mark.parametrize("lo,hi,word", [(-0.1, -0.01, "below_A1"), (-0.05, 0.02, "comparable_to_A1"), (0.0, 0.1, "comparable_to_A1"),
                                        (0.01, 0.1, "above_A1")])
def test_a1_reading_is_section_3_3(lo, hi, word):
    assert X5M.a1_reading(lo, hi) == word


def test_differences_cover_both_models_and_three_references():
    idx = []
    for m in MT.TEST_MAPS:
        for e in range(6):
            for k in range(3):
                idx.append({"sample_id": "%s/%d/%d" % (m, e, k), "map": m, "seed": e, "arena_id": e % 3, "label": LABELS[(e + k) % 6]})
    good = {r["sample_id"]: r["label"] for r in idx}
    half = {r["sample_id"]: (r["label"] if r["seed"] % 2 else LABELS[0]) for r in idx}
    arms = {"X5-TF": [good] * 3, "X5-MR": [half] * 3, "A1": [good] * 3, "A4": [half] * 3, "O1": [half]}
    d = X5M.differences(idx, arms, B=100)
    assert set(d) == {"%s_minus_%s" % (m, a) for m in ("X5-TF", "X5-MR") for a in ("A1", "A4", "O1")}
    assert d["X5-TF_minus_A1"]["arena_reading"] == "comparable_to_A1"
    assert d["X5-TF_minus_A4"]["reading"] is None
    assert "arena_also_below_zero" in d["X5-MR_minus_O1"]
    assert d["X5-MR_minus_O1"]["estimate"] == pytest.approx(0.0)


def test_test_stage_refuses_an_uncommitted_selection(monkeypatch):
    from intentcot.round3.teststage import x5predict as XP
    from intentcot.round3.teststage import x3metrics as X3M
    monkeypatch.setattr(C, "enforce", lambda *a, **k: None)
    monkeypatch.setattr(X3M, "_committed", lambda p: False)
    with pytest.raises(SystemExit, match="committed"):
        XP.main([])
    with pytest.raises(SystemExit, match="committed"):
        X5M.main([])
