"""X8: two 2026 top-venue time-series classifiers reimplemented on the A4 inputs (supplement_v1_addendum10;
runs/round3/X8/implementation_note.md).

Run with .venv/x7 (einops and scipy are there; mamba_ssm and causal_conv1d must not be installed). GPU tests skip
without CUDA.
"""
from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pytest

from intentcot.round3 import closed as C
from intentcot.round3.features import LABELS
from intentcot.round3.small import data as D
from intentcot.round3.tests.test_x6 import fake_data
from intentcot.round3.x7 import models as XM7
from intentcot.round3.x8 import infer as XI
from intentcot.round3.x8 import job as XJ
from intentcot.round3.x8 import models as XM
from intentcot.round3.x8 import run as XR
from intentcot.round3.x8 import select as XS
from intentcot.round3.x8 import vendor_loader as VL

torch = pytest.importorskip("torch")
pytest.importorskip("einops", reason="X8 runs in .venv/x7 (einops is not in the Round 3 venv)")
HAVE_CUDA = torch.cuda.is_available()


def _split(d, condition="primary"):
    tr, s_tr, c_tr = XJ.inputs(d, "train", condition)
    va, s_va, c_va = XJ.inputs(d, "validation", condition)
    return (s_tr, c_tr, tr["label"], s_va, c_va, va["label"]), (s_va, c_va)


# ---------------------------------------------------------------- registered settings

def test_registered_grids_and_constants():
    assert [(g["name"], g["dataset"], g["d_model"], g["d_state"], g["tv_dt"], g["tv_B"], g["tv_C"]) for g in XM.MS_GRID] == [
        ("a", "PenDigits", 64, 1, 0, 1, 1), ("b", "InsectWingbeat", 1024, 8, 0, 0, 0),
        ("c", "JapaneseVowels", 128, 8, 1, 1, 0), ("d", "RacketSports", 1024, 4, 1, 0, 1)]
    assert (XM.MS_LR, XM.MS_WEIGHT_DECAY, XM.MS_BATCH, XM.MS_MAX_EPOCHS, XM.MS_PATIENCE, XM.MS_CLIP) == \
        (1e-3, 0.0, 16, 100, 10, 4.0)
    assert XM.MS_FIXED == {"dropout": 0.1, "num_kernels": 3, "n_heads": 8, "expand": 1, "d_conv": 4, "use_D": 0,
                           "use_revin": False, "mamba_projection_type": "gating"}
    # eq. 10 of the paper, k = max(3, ceil(0.02 L)), at L = 16
    assert XM.MS_FIXED["num_kernels"] == max(3, int(np.ceil(0.02 * 16)))
    assert XM.TS_GRID == ({"bins": 10, "lr": 1e-3}, {"bins": 10, "lr": 2e-3}, {"bins": 20, "lr": 1e-3},
                          {"bins": 20, "lr": 2e-3})
    assert (XM.TS_Q, XM.TS_MOTIFS, XM.TS_KERNELS, XM.TS_CNN, XM.TS_PE_DROPOUT, XM.TS_PE_MAX_LEN) == \
        (36, (4, 7), (2, 3), (16, 32), 0.05, 18000)
    assert (XM.TS_BATCH, XM.TS_EPOCHS, XM.STATIC_OUT, XM.EVAL_BATCH, XM.N_CLASSES) == (512, 2500, 32, 512, 6)


def test_job_plan():
    jobs = XR.plan_jobs()
    assert len(jobs) == 12 and [j["model"] for j in jobs[::6]] == ["X8-MS", "X8-TS"]
    assert [j["job_id"] for j in jobs[:6]] == ["X8-MS_%s_s%d" % (c, s) for c in ("primary", "S4") for s in (0, 1, 2)]
    assert {j["queue"] for j in jobs} == {"gpu"} and set(XJ.QUEUE.values()) == {"gpu"}
    assert XJ.device_for({}) == "cuda" and XJ.device_for({"device": "cpu"}) == "cpu"
    assert XR.EXPECTED_VERSIONS["einops"] == "0.8.2" and XR.EXPECTED_VERSIONS["torch"] == "2.11.0+cu128"
    assert XR.GPU_UUID == "688f9602-de99-fa39-bc78-e8b36db058df"
    # supplement 2: the eight jobs the desktop dispatcher had not started run on the two mu72 GPUs, all at once
    mu72 = XR.plan_jobs("mu72")
    assert [j["job_id"] for j in mu72] == list(XR.MU72_JOBS) == ["X8-MS_S4_s1", "X8-MS_S4_s2"] + [
        "X8-TS_%s_s%d" % (c, s) for c in ("primary", "S4") for s in (0, 1, 2)]
    assert {j["queue"] for j in mu72} == {"gpu_mu72"} and {j["queue"] for j in jobs} == {"gpu"}
    assert [XR.visible("mu72", i) for i in range(8)] == ["0", "1"] * 4 and XR.visible("desktop", 5) == "0"
    assert XR.MU72_EXPECTED_VERSIONS["einops"] == "0.8.2" and "torch" not in XR.MU72_EXPECTED_VERSIONS


# ---------------------------------------------------------------- vendored files and the stand-in scan

def test_vendored_files_match_the_upstream_blobs_and_the_stand_in_is_the_reference_scan():
    assert VL.check_blobs() == []
    assert set(VL.BLOBS) == {"mambasl/models/MambaSingleLayer.py", "mambasl/layers/MambaBlock.py",
                             "mambasl/layers/Embed.py", "mambasl/layers/RevIN.py", "mambasl/LICENSE",
                             "mambasl/mamba_ssm/LICENSE"}
    src = VL.shim_function_source()
    assert src.startswith("def selective_scan_ref(u, delta, A, B, C, D=None, z=None, delta_bias=None,")
    assert src.endswith("    return out if not return_last_state else (out, last_state)\n")


def test_stand_in_check_catches_a_changed_function(tmp_path):
    p = tmp_path / "s.py"
    p.write_text((VL.VENDOR / VL.SHIM).read_text(encoding="utf-8").replace("y.real * 2", "y.real * 3"), encoding="utf-8")
    assert any("differs" in x for x in VL.check_shim(p))
    p.write_text((VL.VENDOR / VL.SHIM).read_text(encoding="utf-8") + "\nselective_scan_fn = None\n", encoding="utf-8")
    assert any("assignments" in x for x in VL.check_shim(p))


def test_mamba_packages_are_not_installed():
    assert importlib.util.find_spec("mamba_ssm") is None and importlib.util.find_spec("causal_conv1d") is None


def test_loader_uses_the_stand_in_and_keeps_the_vendors_apart():
    from intentcot.round3.x7 import vendor_loader as VL7
    ms = VL.mambasl()
    tn = VL7.timesnet()
    assert ms.Mamba_TimeVariant.__module__ == "layers.MambaBlock"
    assert ms.Mamba_TimeVariant.__module__ not in sys.modules  # removed from sys.modules after the load
    g = ms.Mamba_TimeVariant.forward.__globals__
    assert g["selective_scan_fn"].__name__ == "selective_scan_ref"
    assert g["selective_scan_fn"].__module__ == "mamba_ssm.ops.selective_scan_interface"
    assert g["causal_conv1d_fn"] is None                      # the official nn.Conv1d branch
    assert hasattr(tn, "TimesBlock") and hasattr(ms, "Model")
    assert not any(k.split(".")[0] in ("layers", "models", "mamba_ssm") for k in sys.modules)


# ---------------------------------------------------------------- inputs identical to A4

@pytest.mark.parametrize("condition", ["primary", "S4"])
def test_inputs_are_byte_identical_to_a4_on_fake_data(tmp_path, condition):
    d = fake_data(tmp_path)
    for split in ("train", "validation"):
        _, s, c = XJ.inputs(d, split, condition)
        s4, c4 = D.encode(D.load(d, split, condition), "gru")
        assert s.tobytes() == s4.tobytes() and c.tobytes() == c4.tobytes()


# ---------------------------------------------------------------- no saved weights loaded

def _calls(node):
    found = []
    for n in ast.walk(node):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute):
            f = n.func
            if f.attr in ("load_state_dict", "from_pretrained", "load_from_checkpoint"):
                found.append(f.attr)
            if f.attr == "load" and isinstance(f.value, ast.Name) and f.value.id in ("torch", "joblib", "pickle"):
                found.append("%s.load" % f.value.id)
    return found


def test_training_code_loads_no_weights():
    tree = ast.parse(Path(XM.__file__).read_text(encoding="utf-8"))
    assert _calls(tree) == ["load_state_dict"]                # the inference rebuild only
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name != "build":
            assert _calls(node) == [], node.name
    for module in ("job.py", "run.py", "select.py", "vendor_loader.py"):
        assert _calls(ast.parse((Path(XM.__file__).parent / module).read_text(encoding="utf-8"))) == [], module


# ---------------------------------------------------------------- X8-MS

@pytest.mark.parametrize("gi", [0, 1, 2, 3])
def test_ms_matches_the_official_forward_when_the_terrain_weights_are_zero(gi):
    g = XM.MS_GRID[gi]
    torch.manual_seed(0)
    net = XM.ms_net(10, 162, 16, g).eval()
    official = VL.mambasl().Model(XM.ms_configs(10, 16, g)).eval()
    state = {k[len("base."):]: v for k, v in net.state_dict().items() if k.startswith("base.") and "out_layer.1" not in k}
    missing, unexpected = official.load_state_dict(state, strict=False)
    assert missing == ["out_layer.1.weight"] and not unexpected
    d = g["d_model"]
    with torch.no_grad():
        net.base.out_layer[1].weight[:, d:] = 0
        official.out_layer[1].weight.copy_(net.base.out_layer[1].weight[:, :d])
        x = torch.randn(5, 16, 10)
        ours = net(x, torch.randn(5, 162))
        theirs = official(x, torch.ones(5, 16), None, None)
    assert torch.allclose(ours, theirs, atol=1e-5)
    assert net.base.out_layer[1].bias is None and net.base.out_layer[1].in_features == d + 32


def test_ms_time_variance_switches_reach_the_block():
    for g in XM.MS_GRID:
        blk = XM.ms_net(10, 162, 16, g).base.mamba[0]
        assert (blk.tv_dt, blk.tv_B, blk.tv_C) == (bool(g["tv_dt"]), bool(g["tv_B"]), bool(g["tv_C"]))
        assert blk.d_state == g["d_state"] and blk.d_inner == g["d_model"] and blk.D is None
        rank = -(-g["d_model"] // 16)
        dims = [rank if g["tv_dt"] else 0, g["d_state"] if g["tv_B"] else 0, g["d_state"] if g["tv_C"] else 0]
        assert blk.tv_proj_dim == dims
        assert (blk.x_proj is None) == (sum(dims) == 0)
        assert hasattr(blk, "B") == (not g["tv_B"]) and hasattr(blk, "C") == (not g["tv_C"])


def test_reference_scan_equals_a_direct_recurrence():
    ms = VL.mambasl()
    scan = ms.Mamba_TimeVariant.forward.__globals__["selective_scan_fn"]
    torch.manual_seed(1)
    b, dim, n, L = 2, 3, 4, 5
    u, delta, z = torch.randn(b, dim, L), torch.randn(b, dim, L), torch.randn(b, dim, L)
    A, bias = -torch.rand(dim, n), torch.randn(dim)
    for B, C_ in ((torch.randn(dim, n), torch.randn(dim, n)), (torch.randn(b, n, L), torch.randn(b, n, L))):
        y = scan(u, delta, A, B, C_, None, z=z, delta_bias=bias, delta_softplus=True)
        dt = torch.nn.functional.softplus(delta + bias[:, None])
        out = torch.zeros(b, dim, L)
        for i in range(b):
            for d in range(dim):
                s = torch.zeros(n)
                for t in range(L):
                    Bt = B[i, :, t] if B.dim() == 3 else B[d]
                    Ct = C_[i, :, t] if C_.dim() == 3 else C_[d]
                    s = torch.exp(dt[i, d, t] * A[d]) * s + dt[i, d, t] * Bt * u[i, d, t]
                    out[i, d, t] = (s * Ct).sum()
        assert torch.allclose(y, out * torch.nn.functional.silu(z), atol=1e-5)


# ---------------------------------------------------------------- X8-TS

def _official_sax(x, n):
    """The official tokenizer (TimeSliver data/sax.py, word_length 1) and convert_to_sax, per sample and variate."""
    from scipy.stats import norm
    bp = norm.ppf(np.linspace(0, 1, n + 1)[1:-1])
    out = np.zeros(x.shape, dtype=np.int64)
    for i in range(x.shape[0]):
        for j in range(x.shape[2]):
            s = (x[i, :, j] - np.mean(x[i, :, j])) / np.std(x[i, :, j])
            out[i, :, j] = [np.sum(v > bp) for v in s]
    return out


@pytest.mark.parametrize("n", [10, 20])
def test_ts_sax_matches_the_official_tokenizer_and_constant_channels_get_the_middle_symbol(n):
    rng = np.random.default_rng(3)
    x = rng.normal(size=(6, 16, 10))
    net = XM.ts_net(10, 162, 16, {"bins": n, "lr": 1e-3})
    ours = net.sax_symbols(torch.tensor(x, dtype=torch.float32)).numpy()
    assert np.array_equal(ours, _official_sax(x.astype(np.float32).astype(np.float64), n))
    x[:, :, 7] = 1.25                                        # constant over the window (D8)
    x[2, :, 3] = -4.0
    ours = net.sax_symbols(torch.tensor(x, dtype=torch.float32)).numpy()
    middle = int(np.sum(0.0 > XM.breakpoints(n)))
    assert (ours[:, :, 7] == middle).all() and (ours[2, :, 3] == middle).all()
    oh = net.sax_onehot(torch.tensor(x, dtype=torch.float32)).numpy()
    assert oh.shape == (6, 16, 10 * n) and (oh.sum(2) == 10).all()
    j, i, t = 4, 1, 9
    assert oh[i, t, j * n + ours[i, t, j]] == 1                # official column layout: symbol + j * n


def test_ts_composition_and_shapes_follow_the_official_network():
    net = XM.ts_net(11, 163, 16, {"bins": 10, "lr": 1e-3}).eval()
    assert net.out.in_features == 18 * 10 * 11 + 32
    assert XM.ts_net(10, 162, 16, {"bins": 20, "lr": 1e-3}).out.in_features == 18 * 20 * 10 + 32
    # three AvgPool1d(2, stride 1) = weights 1, 3, 3, 1 over 8; three AvgPool1d(3) = the cube of (1, 1, 1) / 27
    sax = torch.rand(2, 5, 16)
    w2 = torch.tensor([1., 3., 3., 1.]) / 8
    w3 = torch.tensor(np.convolve(np.convolve([1, 1, 1], [1, 1, 1]), [1, 1, 1]) / 27, dtype=torch.float32)
    for pool, w, m in ((net.pool1, w2, 4), (net.pool2, w3, 7)):
        ref = torch.stack([(sax[..., t:t + len(w)] * w).sum(-1) for t in range(16 - len(w) + 1)], -1)
        assert torch.allclose(pool(sax), ref, atol=1e-6) and pool(sax).shape[-1] == 16 - m + 1
    # positional encoding of the official class at an odd width
    pe = net.positional_encoding.pe[:16, 0]
    assert pe.shape == (16, 11) and torch.allclose(pe[3, 0], torch.sin(torch.tensor(3.0)))
    assert torch.allclose(pe[3, 10], torch.sin(torch.tensor(3.0) * torch.exp(torch.tensor(10 * -np.log(10000.0) / 11, dtype=torch.float32))))
    out = net(torch.randn(4, 16, 11), torch.randn(4, 163))
    assert tuple(out.shape) == (4, 6)
    with pytest.raises(ValueError):
        XM.ts_net(11, 163, 16, {"bins": 15, "lr": 1e-3})


# ---------------------------------------------------------------- learning, reproducibility, saved state

def _check_fit(fit, d, condition, kind, device="cpu", **kw):
    args, (s_va, c_va) = _split(d, condition)
    a = fit(*args, 0, device=device, **kw)
    b = fit(*args, 0, device=device, **kw)
    assert a["model"]["kind"] == kind and a["trace"] == b["trace"]
    assert np.array_equal(XI.predict(kind, a["model"], s_va, c_va, device=device), a["val_pred"])
    return a


@pytest.mark.parametrize("condition", ["primary", "S4"])
def test_ms_learns_is_reproducible_and_predicts_from_saved_state(tmp_path, condition):
    # 12 epochs: with 8 steps per epoch on 120 toy rows, RAdam's rectification keeps the first epochs flat (4 epochs gave
    # 0.18 under S4; 15 epochs reach above 0.9)
    a = _check_fit(XM.fit_ms, fake_data(tmp_path, 120, 60), condition, "X8-MS", grid=(XM.MS_GRID[0], XM.MS_GRID[2]),
                   max_epochs=12, patience=12)
    assert {t["grid_index"] for t in a["trace"]} == {0, 1} and a["selected"]["validation_macro_f1"] > 0.25


@pytest.mark.parametrize("condition", ["primary", "S4"])
def test_ts_learns_is_reproducible_and_predicts_from_saved_state(tmp_path, condition):
    a = _check_fit(XM.fit_ts, fake_data(tmp_path, 120, 60), condition, "X8-TS", grid=({"bins": 10, "lr": 2e-3},),
                   epochs=30)
    assert len(a["trace"]) == 30 and a["selected"]["validation_macro_f1"] > 0.25


@pytest.mark.skipif(not HAVE_CUDA, reason="no CUDA")
def test_both_methods_on_the_gpu_reproduce_and_predict_from_saved_state(tmp_path):
    from intentcot.round3.x7.job import deterministic_gpu
    deterministic_gpu()
    d = fake_data(tmp_path, 120, 60)
    _check_fit(XM.fit_ms, d, "primary", "X8-MS", device="cuda", grid=(XM.MS_GRID[3],), max_epochs=2, patience=2)
    _check_fit(XM.fit_ts, d, "S4", "X8-TS", device="cuda", grid=({"bins": 20, "lr": 1e-3},), epochs=5)


def test_ties_keep_the_earlier_grid_point_and_epoch(tmp_path, monkeypatch):
    args, _ = _split(fake_data(tmp_path, 60, 30))
    monkeypatch.setattr(XM7, "macro_f1", lambda y, p: 0.5)
    r = XM.fit_ts(*args, 0, grid=XM.TS_GRID[:2], epochs=3)
    assert (r["selected"]["grid_index"], r["selected"]["epoch"]) == (0, 1)
    assert [t["epoch"] for t in r["trace"]] == [1, 2, 3] * 2
    r = XM.fit_ms(*args, 0, grid=XM.MS_GRID[:1], max_epochs=10, patience=2)
    assert (r["selected"]["grid_index"], r["selected"]["epoch"]) == (0, 1) and len(r["trace"]) == 3


# ---------------------------------------------------------------- job, selection

@pytest.mark.parametrize("model,condition,extra", [
    ("X8-MS", "primary", {"grid": [XM.MS_GRID[0]], "max_epochs": 2, "patience": 2}),
    ("X8-TS", "S4", {"grid": [{"bins": 10, "lr": 2e-3}], "epochs": 3})])
def test_job_writes_outputs_and_the_saved_model_reproduces_validation(tmp_path, model, condition, extra):
    d = fake_data(tmp_path, 120, 60)
    jdir = tmp_path / "job"
    spec = dict({"job_id": "%s_%s_s0" % (model, condition), "model": model, "condition": condition, "seed": 0,
                 "data_dir": str(d), "out_dir": str(jdir), "device": "cpu"}, **extra)
    st = XJ.run_job(spec)
    assert st["state"] == "COMPLETED", st.get("traceback")
    for f in ("status.json", "config.json", "trace.json", "selected.json", "val_predictions.jsonl", "timing.json", "model.pt"):
        assert (jdir / f).is_file()
    kind, m = XI.load(jdir)
    assert kind == model
    _, s_va, c_va = XJ.inputs(d, "validation", condition)
    rows = [json.loads(l) for l in (jdir / "val_predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [LABELS[int(p)] for p in XI.predict(kind, m, s_va, c_va)] == [r["pred"] for r in rows]
    with pytest.raises(FileExistsError):
        XJ.run_job(spec)
    with pytest.raises(ValueError):
        XJ.run_job(dict(spec, model="X7-GR", out_dir=str(tmp_path / "other")))


def test_selection_build_from_the_completed_run(tmp_path, monkeypatch):
    monkeypatch.setattr(XS, "ROOT", tmp_path)
    monkeypatch.setattr(XS, "N_VALIDATION", 2)
    from intentcot.round3.tests.test_x7 import _fake_job
    from intentcot.round3.x7 import close_run as CR
    runs = []
    for host in ("desktop", "mu72"):
        run = tmp_path / ("run_" + host)
        (run / "jobs").mkdir(parents=True)
        plan = XR.plan_jobs(host)
        (run / "jobs_plan.json").write_text(json.dumps(plan))
        (run / "FILES.sha256").write_text(host)
        for j in plan:
            if host == "mu72" or j["job_id"] not in XR.MU72_JOBS:
                _fake_job(run, j)
        (run / "run_status.json").write_text(json.dumps({"state": "RUNNING" if host == "desktop" else "COMPLETED",
                                                         "failed": []}))
        runs.append(run)
    with pytest.raises(SystemExit, match="not completed"):
        XS.build(runs)
    monkeypatch.setattr("intentcot.round3.llm.run.make_tar", lambda out: (Path(out).with_suffix(".tar"), "d"))
    CR.close(runs[0], "authorization.yaml")
    out = XS.build(runs)
    assert len(out["selected"]) == 12 and out["validation_only"] is True
    assert out["registration"] == "supplement_v1_addendum10.md"
    assert out["seed_mean_validation_macro_f1"]["X8-TS"]["S4"] == pytest.approx(0.8)
    assert out["selected"]["X8-MS_S4_s0"]["queue"] == "gpu" and out["selected"]["X8-MS_S4_s1"]["queue"] == "gpu_mu72"
    assert {v["queue"] for j, v in out["selected"].items() if j.startswith("X8-TS")} == {"gpu_mu72"}
    (runs[1] / "run_status.json").write_text(json.dumps({"state": "FAILED", "failed": ["x"]}))
    with pytest.raises(SystemExit):
        XS.build(runs)


def test_training_refuses_test_features(tmp_path):
    from intentcot.round3.tests.test_x6 import fake_npz
    fake_npz(tmp_path / "data" / "test_full_T16.npz", 10, 3)
    with pytest.raises(ValueError):
        D.load(tmp_path / "data", "test", "primary")
    assert C.ROOT.is_dir()


# ---------------------------------------------------------------- test stage and report

def test_test_stage_uses_the_registered_tolerance_and_files():
    from intentcot.round3.teststage import x7predict as XP7
    from intentcot.round3.teststage import x8predict as XP
    assert XP.TOLERANCE == 12 and XP.rescore_check is XP7.rescore_check and XP.FEATURE_FILES == XP7.FEATURE_FILES
    rows = [{"sample_id": s, "pred": LABELS[0]} for s in "abcd"]
    assert XP.rescore_check("job", list("abcd"), np.array([0, 1, 1, 0]), rows, XP.TOLERANCE) == 2
    assert XP.SELECTION.name == "selection_x8.json" and XP.MANIFEST_OUT.parent.name == "X8"
    assert XP.QUEUE == "gpu" and XP.MANIFEST_OUT.name == "predictions_manifest_gpu.json"
    from intentcot.round3.teststage import x8metrics as X8M
    assert sorted(X8M.PRED_MANIFESTS) == ["gpu", "gpu_mu72"]


def test_differences_and_wording_follow_the_registration():
    from threadpoolctl import threadpool_limits
    from intentcot.round3.teststage import x8metrics as X8M
    from intentcot.round3.tests.test_x6 import _index
    with threadpool_limits(limits=1):
        idx = _index()
        good = {r["sample_id"]: r["label"] for r in idx}
        half = {r["sample_id"]: (r["label"] if r["seed"] % 2 else LABELS[0]) for r in idx}
        arms = {"X8-MS": [half] * 3, "X8-TS": [good] * 3, "A1": [good] * 3, "A4": [half] * 3, "O1": [half]}
        d = X8M.differences(idx, arms, B=100)
        assert set(d) == {"%s_minus_%s" % (m, a) for m in X8M.MODELS for a in ("A1", "A4", "O1")}
        assert d["X8-TS_minus_A1"]["arena_reading"] == "comparable_to_A1"
        assert d["X8-MS_minus_A4"]["arena_reading"] == "equivalent_to_A4"
        w = X8M.headline_wording(d)
        assert w["all_below_A1"] is False and w["not_below"] == ["X8-TS"] and w["registered_sentence"] is None
        arms.pop("O1")
        assert set(X8M.differences(idx, arms, B=100)) == {"%s_minus_%s" % (m, a) for m in X8M.MODELS for a in ("A1", "A4")}
    below = {"%s_minus_A1" % m: {"arena_reading": "below_A1"} for m in X8M.MODELS}
    x7_below = {"readings_minus_A1": {m: "below_A1" for m in ("X7-GR", "X7-GM", "X7-TN", "X7-MT", "X7-OF", "X7-PF")}}
    w = X8M.headline_wording(below, x7_below)
    assert w["registered_sentence"] == "在完全观测、16 帧条件下，两种 2026 年的顶会方法的 macro-F1 均低于 TacTab"
    assert w["with_x7"]["registered_sentence"] == "在完全观测、16 帧条件下，八种顶会、顶刊方法的 macro-F1 均低于 TacTab"
    x7_one = {"readings_minus_A1": dict(x7_below["readings_minus_A1"], **{"X7-PF": "comparable_to_A1"})}
    w = X8M.headline_wording(below, x7_one)
    assert w["registered_sentence"] is not None and w["with_x7"]["registered_sentence"] is None
    assert w["with_x7"]["not_below"] == ["X7-PF"] and X8M.headline_wording(below)["with_x7"] is None
    with pytest.raises(ValueError):
        X8M.headline_wording(below, {"readings_minus_A1": {"X7-GR": "below_A1"}})


def test_test_stage_refuses_an_uncommitted_selection(monkeypatch):
    from intentcot.round3.teststage import x3metrics as X3M
    from intentcot.round3.teststage import x8metrics as X8M
    from intentcot.round3.teststage import x8predict as XP
    monkeypatch.setattr(C, "enforce", lambda *a, **k: None)
    monkeypatch.setattr(X3M, "_committed", lambda p: False)
    with pytest.raises(SystemExit, match="committed"):
        XP.main([])
    with pytest.raises(SystemExit, match="committed"):
        X8M.main([])
