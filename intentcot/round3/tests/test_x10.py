"""X10 unit tests: MetaMLIR (IEEE TAES 2026) and MIC-Net Intention Layer (IEEE TAES 2025)."""
from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pytest

from intentcot.round3.features import LABELS
from intentcot.round3.small import data as D
from intentcot.round3.tests.test_x6 import fake_data
from intentcot.round3.tests.test_x8 import _calls
from intentcot.round3.x10 import infer as XI
from intentcot.round3.x10 import job as XJ
from intentcot.round3.x10 import models as XM
from intentcot.round3.x10 import run as XR
from intentcot.round3.x10 import select as XS

torch = pytest.importorskip("torch")
HAVE_CUDA = torch.cuda.is_available()


def _split(d, condition="primary"):
    tr, s_tr, c_tr = XJ.inputs(d, "train", condition)
    va, s_va, c_va = XJ.inputs(d, "validation", condition)
    return (s_tr, c_tr, tr["label"], s_va, c_va, va["label"]), (s_va, c_va)


def test_grids_and_plan():
    assert len(XM.MM_CNN_GRID) == 6 and len(XM.MM_META_GRID) == 4 and len(XM.MN_GRID) == 8
    jobs = XR.plan_jobs("mu72")
    assert len(jobs) == 12
    assert [j["job_id"] for j in jobs[:6]] == ["X10-MM_%s_s%d" % (c, s) for c in ("primary", "S4") for s in (0, 1, 2)]
    assert [j["job_id"] for j in jobs[6:]] == ["X10-MN_%s_s%d" % (c, s) for c in ("primary", "S4") for s in (0, 1, 2)]


def test_shapes_and_batch_invariance():
    for g in XM.MM_CNN_GRID[:2]:
        net = XM.mm_cnn_net(10, 162, 16, g).eval()
        x = torch.randn(5, 16, 10)
        st = torch.randn(5, 162)
        with torch.no_grad():
            y_batch = net(x, st)
            y_single = torch.cat([net(x[i:i + 1], st[i:i + 1]) for i in range(5)], dim=0)
        assert tuple(y_batch.shape) == (5, 6) and torch.allclose(y_batch, y_single, atol=1e-5)
    for g in XM.MN_GRID[:2]:
        net = XM.mn_net(10, 162, 16, g).eval()
        out = net(torch.randn(5, 16, 10), torch.randn(5, 162))
        assert tuple(out.shape) == (5, 6)


@pytest.mark.parametrize("condition", ["primary", "S4"])
def test_inputs_byte_identical_to_a4(tmp_path, condition):
    d = fake_data(tmp_path)
    for split in ("train", "validation"):
        _, s, c = XJ.inputs(d, split, condition)
        s4, c4 = D.encode(D.load(d, split, condition), "gru")
        assert s.tobytes() == s4.tobytes() and c.tobytes() == c4.tobytes()


def test_training_code_loads_no_weights():
    tree = ast.parse(Path(XM.__file__).read_text(encoding="utf-8"))
    assert _calls(tree) == ["load_state_dict"]
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name != "build":
            assert _calls(node) == [], node.name
    for module in ("job.py", "run.py", "select.py"):
        assert _calls(ast.parse((Path(XM.__file__).parent / module).read_text(encoding="utf-8"))) == [], module


@pytest.mark.parametrize("condition", ["primary", "S4"])
def test_mm_and_mn_learn_reproduce_and_predict(tmp_path, condition):
    d = fake_data(tmp_path, 120, 60)
    args, (s_va, c_va) = _split(d, condition)
    a = XM.fit_mm(*args, 0, cnn_grid=XM.MM_CNN_GRID[:1], meta_grid=XM.MM_META_GRID[:2], max_epochs=4, patience=4, n_folds=3, device="cpu")
    b = XM.fit_mm(*args, 0, cnn_grid=XM.MM_CNN_GRID[:1], meta_grid=XM.MM_META_GRID[:2], max_epochs=4, patience=4, n_folds=3, device="cpu")
    assert a["model"]["kind"] == "X10-MM" and a["trace"] == b["trace"]
    assert np.array_equal(XI.predict("X10-MM", a["model"], s_va, c_va, device="cpu"), a["val_pred"])

    c = XM.fit_mn(*args, 0, grid=XM.MN_GRID[:1], max_epochs=5, patience=5, device="cpu")
    e = XM.fit_mn(*args, 0, grid=XM.MN_GRID[:1], max_epochs=5, patience=5, device="cpu")
    assert c["model"]["kind"] == "X10-MN" and c["trace"] == e["trace"]
    assert np.array_equal(XI.predict("X10-MN", c["model"], s_va, c_va, device="cpu"), c["val_pred"])


@pytest.mark.skipif(not HAVE_CUDA, reason="no CUDA")
def test_gpu_reproduces(tmp_path):
    XJ.deterministic_gpu()
    d = fake_data(tmp_path, 120, 60)
    args, (s_va, c_va) = _split(d, "primary")
    a = XM.fit_mm(*args, 0, cnn_grid=XM.MM_CNN_GRID[:1], meta_grid=XM.MM_META_GRID[:1], max_epochs=2, patience=2, n_folds=2, device="cuda")
    assert np.array_equal(XI.predict("X10-MM", a["model"], s_va, c_va, device="cuda"), a["val_pred"])
    b = XM.fit_mn(*args, 0, grid=XM.MN_GRID[:1], max_epochs=2, patience=2, device="cuda")
    assert np.array_equal(XI.predict("X10-MN", b["model"], s_va, c_va, device="cuda"), b["val_pred"])


def test_job_selection_and_metrics(tmp_path, monkeypatch):
    d = fake_data(tmp_path, 120, 60)
    for model, extra in (
        ("X10-MM", {"cnn_grid": [XM.MM_CNN_GRID[0]], "meta_grid": [XM.MM_META_GRID[0]], "max_epochs": 2, "patience": 2, "n_folds": 2}),
        ("X10-MN", {"grid": [XM.MN_GRID[0]], "max_epochs": 2, "patience": 2}),
    ):
        jdir = tmp_path / model
        spec = dict({"job_id": "%s_primary_s0" % model, "model": model, "condition": "primary", "seed": 0,
                     "data_dir": str(d), "out_dir": str(jdir), "device": "cpu"}, **extra)
        st = XJ.run_job(spec)
        assert st["state"] == "COMPLETED", st.get("traceback")
        kind, m = XI.load(jdir)
        assert kind == model
        _, s_va, c_va = XJ.inputs(d, "validation", "primary")
        rows = [json.loads(l) for l in (jdir / "val_predictions.jsonl").read_text(encoding="utf-8").splitlines()]
        assert [LABELS[int(p)] for p in XI.predict(kind, m, s_va, c_va)] == [r["pred"] for r in rows]

    monkeypatch.setattr(XS, "ROOT", tmp_path)
    monkeypatch.setattr(XS, "N_VALIDATION", 2)
    run = tmp_path / "run_mu72"
    (run / "jobs").mkdir(parents=True)
    plan = XR.plan_jobs("mu72")
    (run / "jobs_plan.json").write_text(json.dumps(plan))
    (run / "FILES.sha256").write_text("mu72")
    for j in plan:
        jd = run / "jobs" / j["job_id"]
        jd.mkdir(parents=True)
        (jd / "spec.json").write_text(json.dumps(j))
        (jd / "status.json").write_text(json.dumps({"state": "COMPLETED"}))
        (jd / "selected.json").write_text(json.dumps({"validation_macro_f1": 0.8}))
        (jd / "val_predictions.jsonl").write_text('{"pred":"gain_height"}\n{"pred":"open_flank"}\n')
        (jd / "model.pt").write_bytes(b"fake")
    (run / "run_status.json").write_text(json.dumps({"state": "COMPLETED", "failed": []}))
    out = XS.build([run])
    assert len(out["selected"]) == 12 and out["validation_only"] is True
    assert out["seed_mean_validation_macro_f1"]["X10-MM"]["primary"] == pytest.approx(0.8)
    assert out["seed_mean_validation_macro_f1"]["X10-MN"]["S4"] == pytest.approx(0.8)
