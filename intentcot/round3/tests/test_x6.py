"""X6: two 2025-2026 intent-recognition models reimplemented from their papers (supplement_v1_addendum8;
runs/round3/X6/implementation_note.md)."""
from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pytest

from intentcot.round3 import closed as C
from intentcot.round3.features import CHANNELS, LABELS
from intentcot.round3.small import data as D
from intentcot.round3.teststage import metrics as MT
from intentcot.round3.teststage import predict as P
from intentcot.round3.teststage import x6metrics as X6M
from intentcot.round3.x6 import infer as XI
from intentcot.round3.x6 import job as XJ
from intentcot.round3.x6 import models as XM
from intentcot.round3.x6 import run as XR
from intentcot.round3.x6 import select as XS

REAL = C.ROOT / "data/intent/round3_features_v1"


def fake_npz(path, n, seed, natural=False):
    rng = np.random.default_rng(seed)
    label = rng.integers(0, 6, n)
    seq = rng.normal(size=(n, 16, 11 if natural else 10))
    seq[:, :, 0] += 2 * label[:, None]
    seq[:, :, 4] -= np.linspace(0, 1, 16)[None, :] * label[:, None]
    never = np.zeros(n, np.int64)
    if natural:
        seen = (rng.random((n, 16)) < 0.6).astype(float)
        never = (rng.random(n) < 0.2).astype(np.int64)
        seen[never == 1] = 0
        seq[:, :, -1] = seen
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, sample_id=np.array(["m/%d/%d" % (seed, i) for i in range(n)]), label=label,
                        ambiguous=np.zeros(n, bool), seq=seq, patch=rng.normal(size=(n, 162)), never_seen=never)


def fake_data(tmp_path, n_train=180, n_val=90):
    d = tmp_path / "data"
    for nat, obs in ((False, "full"), (True, "natural")):
        fake_npz(d / ("train_%s_T16.npz" % obs), n_train, 1, nat)
        fake_npz(d / ("validation_%s_T16.npz" % obs), n_val, 2, nat)
    return d


def _a4_inputs(data_dir, split, condition):
    return D.encode(D.load(data_dir, split, condition), "gru")


# ---------------------------------------------------------------- registered settings

def test_registered_settings_and_jobs():
    assert XM.ID_GRID == tuple({"kernel": k, "lr": lr} for k in (2, 4, 6) for lr in (1e-3, 1e-4))
    assert XM.ID_DILATIONS == (1, 2, 4, 8)
    assert (XM.ID_BRANCH_FILTERS, XM.ID_NODE_DIM, XM.ID_HEADS, XM.ID_HEAD_DIM, XM.ID_THRESHOLD) == (8, 16, 4, 8, 0.5)
    assert (XM.ID_BATCH, XM.ID_MAX_EPOCHS, XM.ID_PATIENCE, XM.ID_DROPOUT, XM.STATIC_OUT) == (256, 200, 10, 0.1, 32)
    assert XM.TG_GRID == ({"hidden": 32}, {"hidden": 64}, {"hidden": 128})
    assert (XM.TG_LR, XM.TG_BATCH, XM.TG_EPOCHS, XM.TG_EVAL_EVERY, XM.TG_ALPHA, XM.TG_T0, XM.TG_ETA_MIN) == \
        (1e-3, 32, 200, 5, 0.1, 10, 1e-5)
    assert XM.THREAT_CHANNELS == ("fwd", "dh_blue", "dist_blue", "d_dist_blue", "speed")
    assert XM.THREAT_IDX == tuple(CHANNELS.index(c) for c in XM.THREAT_CHANNELS) == (0, 3, 4, 5, 6)
    jobs = XR.plan_jobs()
    assert sorted(j["job_id"] for j in jobs) == sorted("%s_%s_s%d" % (m, c, s) for m in ("X6-ID", "X6-TG")
                                                       for c in ("primary", "S4") for s in (0, 1, 2))
    assert jobs[0]["model"] == "X6-TG"  # longest first
    assert set(XR.FILES) == {"train_full_T16.npz", "validation_full_T16.npz", "train_natural_T16.npz",
                             "validation_natural_T16.npz"}


# ---------------------------------------------------------------- inputs identical to A4

@pytest.mark.parametrize("condition", ["primary", "S4"])
def test_inputs_are_byte_identical_to_a4_on_fake_data(tmp_path, condition):
    d = fake_data(tmp_path)
    for split in ("train", "validation"):
        _, s, c = XJ.inputs(d, split, condition)
        s4, c4 = _a4_inputs(d, split, condition)
        assert s.dtype == s4.dtype and s.tobytes() == s4.tobytes() and c.tobytes() == c4.tobytes()
    assert s.shape[2] == (11 if condition == "S4" else 10) and c.shape[1] == (163 if condition == "S4" else 162)


@pytest.mark.parametrize("condition,feat", [("primary", "full_T16"), ("S4", "natural_T16")])
def test_test_stage_loader_gives_the_same_bytes_as_the_training_loader(tmp_path, monkeypatch, condition, feat):
    d = fake_data(tmp_path)
    monkeypatch.setattr(P, "FEAT", d)
    s, c = D.encode(P.load_features("validation", feat), "gru")
    _, s6, c6 = XJ.inputs(d, "validation", condition)
    assert s.tobytes() == s6.tobytes() and c.tobytes() == c6.tobytes()


@pytest.mark.skipif(not (REAL / "validation_natural_T16.npz").is_file(), reason="Round 3 features not on this machine")
def test_inputs_are_byte_identical_to_a4_on_the_round3_features(monkeypatch):
    monkeypatch.setattr(P, "FEAT", REAL)
    for condition, feat in (("primary", "full_T16"), ("S4", "natural_T16")):
        for split in ("train", "validation"):
            _, s, c = XJ.inputs(REAL, split, condition)
            s4, c4 = _a4_inputs(REAL, split, condition)
            assert s.tobytes() == s4.tobytes() and c.tobytes() == c4.tobytes()
        s, c = D.encode(P.load_features("validation", feat), "gru")
        _, s6, c6 = XJ.inputs(REAL, "validation", condition)
        assert s.tobytes() == s6.tobytes() and c.tobytes() == c6.tobytes()


def test_training_refuses_test_features(tmp_path):
    d = tmp_path / "data"
    fake_npz(d / "test_natural_T16.npz", 10, 3, True)
    with pytest.raises(ValueError):
        D.load(d, "test", "S4")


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
    assert _loading_calls(Path(XM.__file__).parent / module) == []


# ---------------------------------------------------------------- X6-ID structure

@pytest.mark.parametrize("kernel", [2, 4, 6])
def test_temporal_module_is_causal_keeps_length_and_has_four_dilated_branches(kernel):
    import torch
    torch.manual_seed(0)
    mod = XM.temporal_module(1, kernel)
    assert [b.dilation[0] for b in mod.branches] == [1, 2, 4, 8]
    assert all(b.kernel_size[0] == kernel and b.out_channels == 8 for b in mod.branches)
    x = torch.randn(3, 1, 16)
    y = mod(x)
    assert tuple(y.shape) == (3, 32, 16)
    for t in (0, 5, 14):
        x2 = x.clone()
        x2[..., t + 1:] = torch.randn_like(x2[..., t + 1:]) * 10
        assert torch.allclose(mod(x2)[..., :t + 1], y[..., :t + 1])
    # gated activation S = tanh(F) + sigmoid(F): values lie in (-1, 2)
    assert float(y.min()) > -1 and float(y.max()) < 2


def test_adjacency_is_the_cosine_threshold_with_self_loops():
    import torch
    H = torch.tensor([[[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [-1.0, 0.0], [0.0, 0.0]]])
    A = XM.adjacency(H)
    expected = torch.tensor([[1, 1, 0, 0, 0], [1, 1, 0, 0, 0], [0, 0, 1, 0, 0], [0, 0, 0, 1, 0], [0, 0, 0, 0, 1]], dtype=torch.bool)
    assert torch.equal(A[0], expected)


def test_gat_with_only_self_loops_uses_each_node_alone():
    import torch
    torch.manual_seed(0)
    gat = XM.GAT(16, 4, 8)
    h = torch.randn(2, 5, 16)
    eye = torch.eye(5, dtype=torch.bool).expand(2, 5, 5)
    out = gat(h, eye)
    assert tuple(out.shape) == (2, 5, 32)
    h2 = h.clone()
    h2[:, 1:] = torch.randn_like(h2[:, 1:])
    assert torch.allclose(gat(h2, eye)[:, 0], out[:, 0])


@pytest.mark.parametrize("channels,static_dim", [(10, 162), (11, 163)])
def test_id_net_shapes(channels, static_dim):
    import torch
    net = XM.id_net(channels, static_dim, 16, 4)
    assert tuple(net(torch.zeros(5, 16, channels), torch.zeros(5, static_dim)).shape) == (5, 6)
    assert net.static.out_features == 32 and net.out.in_features == 32 * channels + 32


# ---------------------------------------------------------------- X6-TG structure

def test_tg_cell_initialisation_and_gates():
    import torch
    torch.manual_seed(0)
    net = XM.tg_net(10, 162, 16, 64)
    for W in (net.W_r, net.W_z):
        w = W.weight.detach()
        assert tuple(w.shape) == (64, 64 + 10)
        assert torch.allclose(w @ w.T, torch.eye(64), atol=1e-4)  # orthogonal rows
    assert abs(float(net.W_h.weight.std()) - (1 / (64 + 10)) ** 0.5) < 0.01
    for W in (net.W_r, net.W_z, net.W_h):
        assert float(W.bias.abs().max()) == 0.0
    assert (net.in_gate.in_features, net.in_gate.out_features) == (5, 10)
    assert (net.threat.in_features, net.threat.out_features) == (5, 64)
    assert (net.fuse_gate.in_features, net.fuse_gate.out_features) == (64, 64)
    assert net.out.in_features == 64 + 32
    assert tuple(net(torch.zeros(4, 16, 10), torch.zeros(4, 162)).shape) == (4, 6)


def test_tg_uses_only_the_threat_channels_for_the_gates():
    import torch
    torch.manual_seed(0)
    net = XM.tg_net(10, 162, 16, 32)
    z = torch.randn(3, 16, 10)
    assert torch.equal(net.threat_inputs(z), z[:, :, [0, 3, 4, 5, 6]])


def test_tg_loss_is_cross_entropy_plus_entropy_term():
    import torch
    logits = torch.tensor([[2.0, 0.0, -1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0, 0.0, 3.0]])
    y = torch.tensor([0, 5])
    p = torch.softmax(logits, 1)
    expected = torch.nn.functional.cross_entropy(logits, y) + 0.1 * (p * torch.log(p)).sum(1).mean()
    assert torch.allclose(XM.tg_loss(logits, y), expected)


def test_tg_learning_rate_restarts_every_ten_epochs():
    import torch
    opt, sched = XM.tg_optimizer([torch.nn.Parameter(torch.zeros(1))])
    lrs = []
    for _ in range(21):
        lrs.append(opt.param_groups[0]["lr"])
        sched.step()
    assert lrs[0] == pytest.approx(1e-3) and lrs[10] == pytest.approx(1e-3) and lrs[20] == pytest.approx(1e-3)
    assert lrs[9] < 1e-4 and lrs[9] > 1e-5
    assert isinstance(opt, torch.optim.SGD) and opt.defaults["momentum"] == 0


# ---------------------------------------------------------------- training

@pytest.mark.parametrize("condition", ["primary", "S4"])
def test_id_learns_is_reproducible_and_predicts_from_saved_state(tmp_path, condition):
    d = fake_data(tmp_path)
    tr, s_tr, c_tr = XJ.inputs(d, "train", condition)
    va, s_va, c_va = XJ.inputs(d, "validation", condition)
    kw = dict(max_epochs=30, patience=30, grid=({"kernel": 2, "lr": 1e-2},))
    a = XM.fit_id(s_tr, c_tr, tr["label"], s_va, c_va, va["label"], 0, **kw)
    b = XM.fit_id(s_tr, c_tr, tr["label"], s_va, c_va, va["label"], 0, **kw)
    assert a["trace"] == b["trace"]
    assert a["selected"]["validation_macro_f1"] > 0.4
    assert np.array_equal(XI.predict("X6-ID", a["model"], s_va, c_va), a["val_pred"])


@pytest.mark.parametrize("condition", ["primary", "S4"])
def test_tg_learns_is_reproducible_evaluates_every_fifth_epoch_and_predicts_from_saved_state(tmp_path, condition):
    d = fake_data(tmp_path)
    tr, s_tr, c_tr = XJ.inputs(d, "train", condition)
    va, s_va, c_va = XJ.inputs(d, "validation", condition)
    kw = dict(epochs=20, grid=({"hidden": 32},), lr=0.3)
    a = XM.fit_tg(s_tr, c_tr, tr["label"], s_va, c_va, va["label"], 0, **kw)
    b = XM.fit_tg(s_tr, c_tr, tr["label"], s_va, c_va, va["label"], 0, **kw)
    assert a["trace"] == b["trace"]
    assert [t["epoch"] for t in a["trace"]] == [5, 10, 15, 20]
    # plain SGD on 180 toy samples: clearly above the 1/6 chance level is the check (0.43 / 0.34 observed)
    assert a["selected"]["validation_macro_f1"] > 0.25
    assert np.array_equal(XI.predict("X6-TG", a["model"], s_va, c_va), a["val_pred"])


def test_ties_keep_the_earlier_grid_point_and_epoch_and_id_patience(tmp_path, monkeypatch):
    d = fake_data(tmp_path, 60, 30)
    tr, s_tr, c_tr = XJ.inputs(d, "train", "primary")
    va, s_va, c_va = XJ.inputs(d, "validation", "primary")
    monkeypatch.setattr(XM, "macro_f1", lambda y, p: 0.5)
    r = XM.fit_id(s_tr, c_tr, tr["label"], s_va, c_va, va["label"], 0, max_epochs=20, patience=2, grid=XM.ID_GRID[:3])
    assert r["selected"]["grid_index"] == 0 and r["selected"]["epoch"] == 1
    assert [t["epoch"] for t in r["trace"]] == [1, 2, 3] * 3
    r = XM.fit_tg(s_tr, c_tr, tr["label"], s_va, c_va, va["label"], 0, epochs=10, grid=XM.TG_GRID[:2])
    assert r["selected"]["grid_index"] == 0 and r["selected"]["epoch"] == 5


# ---------------------------------------------------------------- job, selection

@pytest.mark.parametrize("model,condition", [("X6-ID", "primary"), ("X6-TG", "S4")])
def test_job_writes_outputs_and_the_saved_model_reproduces_validation(tmp_path, model, condition):
    d = fake_data(tmp_path, 120, 60)
    jdir = tmp_path / "job"
    spec = {"job_id": "%s_%s_s0" % (model, condition), "model": model, "condition": condition, "seed": 0,
            "data_dir": str(d), "out_dir": str(jdir), "max_epochs": 3, "patience": 2, "epochs": 5,
            "grid": [XM.ID_GRID[0]] if model == "X6-ID" else [XM.TG_GRID[0]]}
    st = XJ.run_job(spec)
    assert st["state"] == "COMPLETED", st.get("traceback")
    for f in ("status.json", "config.json", "trace.json", "selected.json", "val_predictions.jsonl", "timing.json", "model.pt"):
        assert (jdir / f).is_file()
    kind, m = XI.load(jdir)
    assert kind == model
    _, s_va, c_va = XJ.inputs(d, "validation", condition)
    rows = [json.loads(l) for l in (jdir / "val_predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [LABELS[int(p)] for p in XI.predict(kind, m, s_va, c_va)] == [r["pred"] for r in rows]
    assert all(r["condition"] == condition for r in rows)
    with pytest.raises(FileExistsError):
        XJ.run_job(spec)


def test_selection_build_from_a_completed_run(tmp_path, monkeypatch):
    run = tmp_path / "run"
    monkeypatch.setattr(XS, "ROOT", tmp_path)
    monkeypatch.setattr(XS, "N_VALIDATION", 2)
    (run / "jobs").mkdir(parents=True)
    (run / "run_status.json").write_text(json.dumps({"state": "COMPLETED", "failed": []}))
    (run / "FILES.sha256").write_text("x")
    for m in ("X6-ID", "X6-TG"):
        for c in ("primary", "S4"):
            for s, f in zip((0, 1, 2), (0.7, 0.8, 0.9)):
                j = run / "jobs" / ("%s_%s_s%d" % (m, c, s))
                j.mkdir()
                (j / "status.json").write_text(json.dumps({"state": "COMPLETED"}))
                (j / "selected.json").write_text(json.dumps({"validation_macro_f1": f}))
                (j / "val_predictions.jsonl").write_text('{"a": 1}\n{"a": 2}\n')
                (j / "model.pt").write_bytes(b"w")
    out = XS.build(run)
    assert out["seed_mean_validation_macro_f1"]["X6-ID"]["S4"] == pytest.approx(0.8)
    assert out["validation_only"] is True and len(out["selected"]) == 12
    assert out["selected"]["X6-TG_S4_s2"]["condition"] == "S4"


# ---------------------------------------------------------------- test stage and report

def _index():
    idx = []
    for m in MT.TEST_MAPS:
        for e in range(6):
            for k in range(3):
                idx.append({"sample_id": "%s/%d/%d" % (m, e, k), "map": m, "seed": e, "arena_id": e % 3, "label": LABELS[(e + k) % 6]})
    return idx


def test_differences_follow_the_registration():
    # After torch has run in this process, MKL's multithreaded path aborts (two OpenMP runtimes, libiomp5md, "OMP Error
    # #15"); the production metrics step never imports torch. One BLAS thread here avoids the clash.
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        _differences_follow_the_registration()


def _differences_follow_the_registration():
    idx = _index()
    good = {r["sample_id"]: r["label"] for r in idx}
    half = {r["sample_id"]: (r["label"] if r["seed"] % 2 else LABELS[0]) for r in idx}
    arms = {"X6-ID": [good] * 3, "X6-TG": [half] * 3, "A1": [good] * 3, "A4": [half] * 3, "O1": [half]}
    d = X6M.differences(idx, arms, B=100)
    assert set(d) == {"%s_minus_%s" % (m, a) for m in ("X6-ID", "X6-TG") for a in ("A1", "A4", "O1")}
    assert d["X6-ID_minus_A1"]["arena_reading"] == "comparable_to_A1"
    assert d["X6-TG_minus_A4"]["arena_reading"] == "equivalent_to_A4"  # identical predictions
    assert d["X6-ID_minus_A4"]["arena_reading"] in ("above_A4", "inconclusive")
    assert d["X6-TG_minus_O1"]["arena_reading"] == "equivalent_to_O1"
    assert "arena_also_below_zero" in d["X6-TG_minus_A4"] and "arena_also_below_zero" in d["X6-TG_minus_O1"]
    assert [X6M.reading_vs("A4", lo, hi)["reading"] for lo, hi in ((0.01, 0.05), (-0.02, 0.02), (-0.1, -0.05), (-0.05, 0.01))] \
        == ["above_A4", "equivalent_to_A4", "below_A4", "inconclusive"]
    arms.pop("O1")
    d = X6M.differences(idx, arms, B=100)  # natural visibility: no O1
    assert set(d) == {"%s_minus_%s" % (m, a) for m in ("X6-ID", "X6-TG") for a in ("A1", "A4")}


def test_rescore_check_stops_on_any_changed_validation_prediction():
    from intentcot.round3.teststage import x6predict as XP
    rows = [{"sample_id": "a", "pred": LABELS[0]}, {"sample_id": "b", "pred": LABELS[1]}]
    XP.rescore_check("job", ["a", "b"], np.array([0, 1]), rows)
    with pytest.raises(SystemExit, match="STOP"):
        XP.rescore_check("job", ["a", "b"], np.array([0, 2]), rows)
    with pytest.raises(SystemExit, match="STOP"):
        XP.rescore_check("job", ["b", "a"], np.array([1, 0]), rows)


def test_test_stage_refuses_an_uncommitted_selection(monkeypatch):
    from intentcot.round3.teststage import x6predict as XP
    from intentcot.round3.teststage import x3metrics as X3M
    monkeypatch.setattr(C, "enforce", lambda *a, **k: None)
    monkeypatch.setattr(X3M, "_committed", lambda p: False)
    with pytest.raises(SystemExit, match="committed"):
        XP.main([])
    with pytest.raises(SystemExit, match="committed"):
        X6M.main([])
