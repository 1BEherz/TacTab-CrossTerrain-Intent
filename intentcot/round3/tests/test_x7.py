"""X7: six top-venue methods reimplemented on the A4 inputs (supplement_v1_addendum9; runs/round3/X7/implementation_note.md).

Run with .venv/x7 (tabpfn and the GPT-2 / TabPFN checkpoints are only there and on this desktop; those tests skip
elsewhere).
"""
from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from intentcot.round3 import closed as C
from intentcot.round3.features import LABELS
from intentcot.round3.small import data as D
from intentcot.round3.teststage import metrics as MT
from intentcot.round3.teststage import predict as P
from intentcot.round3.teststage import x7metrics as X7M
from intentcot.round3.tests.test_x6 import fake_data, fake_npz, _index
from intentcot.round3.x7 import infer as XI
from intentcot.round3.x7 import job as XJ
from intentcot.round3.x7 import models as XM
from intentcot.round3.x7 import pfn
from intentcot.round3.x7 import run as XR
from intentcot.round3.x7 import select as XS
from intentcot.round3.x7 import vendor_loader as VL

REAL = C.ROOT / "data/intent/round3_features_v1"
HAVE_GPT2 = not XM.check_gpt2_files()
HAVE_TABPFN = importlib.util.find_spec("tabpfn") is not None and not pfn.check_checkpoint()


def _a4_inputs(data_dir, split, condition):
    return D.encode(D.load(data_dir, split, condition), "gru")


def _split(d, condition="primary"):
    tr, s_tr, c_tr = XJ.inputs(d, "train", condition)
    va, s_va, c_va = XJ.inputs(d, "validation", condition)
    return (s_tr, c_tr, tr["label"], s_va, c_va, va["label"]), (s_va, c_va)


# ---------------------------------------------------------------- registered settings

def test_registered_grids_and_constants():
    assert XM.GR_GRID == tuple({"E": e, "H": h, "dropout": p} for e in (100, 200) for h in (256, 512) for p in (0.0, 0.15))
    assert (XM.GR_LR, XM.GR_BETAS, XM.GR_EPS, XM.GR_BATCH, XM.GR_MAX_EPOCHS, XM.GR_PATIENCE) == \
        (1e-3, (0.9, 0.99), 1e-7, 64, 100, 10)
    assert (XM.GM_HIDDEN, XM.GM_LIBRARY, XM.GM_PAIRS, XM.GM_BATCH, XM.GM_MAX_EPOCHS, XM.GM_PATIENCE) == \
        ((8, 32, 128), (5, 50), 40000, 32, 20, 5)
    assert XM.GM_ADADELTA == {"lr": 1.0, "rho": 0.9, "eps": 1e-6, "weight_decay": 0.1}
    assert [tuple(g[k] for k in ("e_layers", "d_model", "d_ff", "top_k")) for g in XM.TN_GRID] == \
        [(2, 16, 32, 3), (2, 32, 64, 3), (2, 64, 256, 3)]
    assert (XM.TN_LR, XM.TN_BATCH, XM.TN_MAX_EPOCHS, XM.TN_PATIENCE, XM.TN_CLIP, XM.TN_DROPOUT, XM.TN_NUM_KERNELS,
            XM.TN_EVAL_BATCH) == (1e-3, 16, 30, 10, 4.0, 0.1, 6, 16)
    a, b, c = XM.MT_GRID
    assert (a["patch_size"], a["dims"], a["ffn_ratio"], a["lr"], a["batch"]) == (1, [32], 1, 1e-3, 32)
    assert (b["patch_size"], b["dims"], b["ffn_ratio"], b["class_dropout"]) == (1, [256], 4, 0.1)
    assert (c["patch_size"], c["patch_stride"], c["num_blocks"], c["dims"], c["class_dropout"], c["lr"], c["batch"]) == \
        (8, 4, [1, 1], [32, 64], 0.0, 5e-4, 64)
    assert (XM.MT_MAX_EPOCHS, XM.MT_PATIENCE, XM.MT_CLIP, XM.MT_PCT_START, XM.MT_ADJUST_EVERY) == (100, 10, 4.0, 0.3, 5)
    assert XM.OF_GRID == ({"patch": 4, "stride": 2, "lr": 1e-3}, {"patch": 4, "stride": 2, "lr": 1e-4},
                          {"patch": 8, "stride": 4, "lr": 1e-3}, {"patch": 8, "stride": 4, "lr": 1e-4})
    assert (XM.OF_BATCH, XM.OF_EPOCHS, XM.OF_LAYERS, XM.OF_D, XM.OF_DROPOUT) == (64, 50, 6, 768, 0.1)
    assert pfn.PF_GRID == ({"context": 10000, "ignore_pretraining_limits": False},
                           {"context": "all", "ignore_pretraining_limits": True})
    assert (XM.STATIC_OUT, XM.EVAL_BATCH) == (32, 512)


def test_job_plan():
    # supplement 3: the desktop GPU queue runs X7-OF only, X7-PF runs as queue "pf" on mu72
    mu72 = XR.plan_jobs("cpu_mu72")
    assert [j["job_id"] for j in mu72] == list(XR.MU72_CPU_JOBS) and len(mu72) == 14
    assert {j["queue"] for j in mu72} == {"cpu_mu72"} and XR.VISIBLE["cpu_mu72"] == "-1"
    assert "cpu_mu72" not in XR.GPU_QUEUES and not any(j["model"] in ("X7-TN", "X7-OF", "X7-PF") for j in mu72)
    cpu, gpu, pf = XR.plan_jobs("cpu"), XR.plan_jobs("gpu"), XR.plan_jobs("pf")
    assert len(cpu) == 24 and len(gpu) == 6 and len(pf) == 6
    assert {j["job_id"] for j in cpu + gpu + pf} == {"%s_%s_s%d" % (m, c, s) for m in XJ.MODELS for c in ("primary", "S4")
                                                    for s in (0, 1, 2)}
    assert [j["model"] for j in cpu[::6]] == ["X7-TN", "X7-MT", "X7-GR", "X7-GM"]
    assert {j["model"] for j in gpu} == {"X7-OF"} and {j["model"] for j in pf} == {"X7-PF"}
    for queue, jobs in (("cpu", cpu), ("gpu", gpu), ("pf", pf)):
        assert {XJ.QUEUE[j["model"]] for j in jobs} == {queue}
    assert XJ.device_for("X7-PF") == XJ.device_for("X7-OF") == "cuda" and XJ.device_for("X7-GR") == "cpu"
    assert XR.VISIBLE == {"cpu": "-1", "gpu": "0", "pf": "0", "cpu_mu72": "-1"}


def test_training_package_has_no_test_or_shift_file(tmp_path):
    from intentcot.round3.x7 import remote
    names = [p.relative_to(C.ROOT).as_posix() for p in remote.code_files()]
    assert "intentcot/round3/x7/pfn.py" in names and not any("/tests/" in n for n in names)
    assert remote.FEATURES == ("train_full_T16.npz", "validation_full_T16.npz", "train_natural_T16.npz",
                               "validation_natural_T16.npz")


def test_vendored_files_match_the_upstream_blobs():
    assert VL.check_blobs() == []
    assert set(VL.BLOBS) == {"tslib/models/TimesNet.py", "tslib/layers/Embed.py", "tslib/layers/Conv_Blocks.py",
                             "tslib/LICENSE", "moderntcn/models/ModernTCN.py", "moderntcn/models/ModernTCN_Layer.py",
                             "moderntcn/layers/RevIN.py", "moderntcn/LICENSE"}


def test_vendor_loader_keeps_the_two_upstreams_apart():
    import sys
    tn, mt = VL.timesnet(), VL.moderntcn()
    assert hasattr(tn, "TimesBlock") and hasattr(mt, "ModernTCN")
    assert not any(k.split(".")[0] in ("layers", "models") for k in sys.modules)


# ---------------------------------------------------------------- inputs identical to A4

@pytest.mark.parametrize("condition", ["primary", "S4"])
def test_inputs_are_byte_identical_to_a4_on_fake_data(tmp_path, condition):
    d = fake_data(tmp_path)
    for split in ("train", "validation"):
        _, s, c = XJ.inputs(d, split, condition)
        s4, c4 = _a4_inputs(d, split, condition)
        assert s.dtype == s4.dtype and s.tobytes() == s4.tobytes() and c.tobytes() == c4.tobytes()


@pytest.mark.skipif(not (REAL / "validation_natural_T16.npz").is_file(), reason="Round 3 features not on this machine")
def test_inputs_are_byte_identical_to_a4_on_the_round3_features(monkeypatch):
    monkeypatch.setattr(P, "FEAT", REAL)
    for condition, feat in (("primary", "full_T16"), ("S4", "natural_T16")):
        for split in ("train", "validation"):
            _, s, c = XJ.inputs(REAL, split, condition)
            s4, c4 = _a4_inputs(REAL, split, condition)
            assert s.tobytes() == s4.tobytes() and c.tobytes() == c4.tobytes()
        s, c = D.encode(P.load_features("validation", feat), "gru")
        _, s7, c7 = XJ.inputs(REAL, "validation", condition)
        assert s.tobytes() == s7.tobytes() and c.tobytes() == c7.tobytes()


def test_training_refuses_test_features(tmp_path):
    d = tmp_path / "data"
    fake_npz(d / "test_full_T16.npz", 10, 3)
    with pytest.raises(ValueError):
        D.load(d, "test", "primary")


# ---------------------------------------------------------------- no saved weights loaded

def _calls(path):
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            f = node.func
            if f.attr in ("load_state_dict", "from_pretrained", "load_from_checkpoint"):
                found.append(f.attr)
            if f.attr == "load" and isinstance(f.value, ast.Name) and f.value.id in ("torch", "joblib", "pickle"):
                found.append("%s.load" % f.value.id)
    return found


def test_training_code_loads_only_gpt2():
    # models.py: GPT-2 from the fixed local directory (from_pretrained) and the inference rebuild (load_state_dict in build
    # and gm_predict); training never reads a saved X7 model
    assert sorted(_calls(Path(XM.__file__))) == ["from_pretrained", "load_state_dict", "load_state_dict", "load_state_dict"]
    for module in ("job.py", "run.py", "pfn.py", "select.py"):
        assert _calls(Path(XM.__file__).parent / module) == [], module
    tree = ast.parse(Path(XM.__file__).read_text(encoding="utf-8"))
    fit_names = {n.name for n in tree.body if isinstance(n, ast.FunctionDef) and n.name.startswith("fit")}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in fit_names:
            assert [c for c in _calls_in(node) if c == "load_state_dict"] == [], node.name


def _calls_in(fn):
    return [n.func.attr for n in ast.walk(fn) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)]


# ---------------------------------------------------------------- X7-GR

def test_gr_attention_is_the_official_formula():
    import torch
    torch.manual_seed(0)
    att = XM.WordAttention(5, 4)
    with torch.no_grad():
        att.b.copy_(torch.tensor([0.1, -0.2, 0.0, 0.3]))
    h = torch.randn(2, 4, 5)
    e = torch.tanh(h @ att.w + att.b)
    a = torch.exp(e) / (torch.exp(e).sum(1, keepdim=True) + 1e-7)
    assert torch.allclose(att(h), (a.unsqueeze(-1) * h).sum(1))
    assert abs(float(att.w.abs().max())) <= (6 / 6) ** 0.5


def test_gr_initialisation_dropout_and_loss():
    import torch
    torch.manual_seed(0)
    net = XM.gr_net(10, 162, 16, {"E": 100, "H": 256, "dropout": 0.15})
    H = 256
    assert torch.all(net.lstm.bias_ih_l0[H:2 * H] == 1) and torch.all(net.lstm.bias_ih_l0[:H] == 0)
    assert torch.all(net.lstm.bias_hh_l0 == 0)
    w = net.lstm.weight_hh_l0[:H].detach()
    assert torch.allclose(w @ w.T, torch.eye(H), atol=1e-4)
    assert net.head.out.in_features == 256 + 32 and tuple(net(torch.zeros(3, 16, 10), torch.zeros(3, 162)).shape) == (3, 6)
    drop = XM.TimeSharedDropout(0.5).train()
    y = drop(torch.ones(4, 16, 7))
    assert torch.equal(y, y[:, :1, :].expand_as(y))                    # one mask per sample and feature
    logits, target = torch.tensor([[1.0, -1.0, 0, 0, 0, 0]]), torch.tensor([0])
    assert torch.allclose(XM.gr_loss(logits, target), torch.nn.functional.binary_cross_entropy(
        torch.sigmoid(logits), torch.tensor([[1.0, 0, 0, 0, 0, 0]])))


# ---------------------------------------------------------------- X7-GM

def test_gm_pairs_library_similarity_and_recognition():
    import torch
    y = np.repeat(np.arange(6), 60)
    a, b, same = XM.make_pairs(y, 0, 1000)
    assert same.sum() == 500 and np.all(same[0::2] == 1) and np.all(same[1::2] == 0)
    assert np.all(y[a[0::2]] == y[b[0::2]]) and np.all(a[0::2] != b[0::2]) and np.all(y[a[1::2]] != y[b[1::2]])
    a2, b2, _ = XM.make_pairs(y, 0, 1000)
    assert np.array_equal(a, a2) and np.array_equal(b, b2)
    lib = XM.library(y, 0, 50)
    assert lib.shape == (6, 50) and all(np.all(y[lib[c]] == c) for c in range(6)) and len(set(lib.ravel())) == 300
    v1, v2 = torch.tensor([[0.0, 1.0]]), torch.tensor([[1.0, -1.0]])
    assert torch.allclose(XM.similarity(v1, v2), torch.exp(torch.tensor([-3.0])))

    class Ident(torch.nn.Module):
        def embed(self, x):
            return x[:, -1, :]

    lib_inputs = torch.zeros(6, 2, 1, 1)
    for c in range(6):
        lib_inputs[c, :, 0, 0] = float(c)
    q = torch.tensor([[[2.1]], [[4.9]], [[2.5]]])
    scores = XM.recognise(Ident(), q, lib_inputs, 2)
    assert scores.argmax(1).tolist() == [2, 5, 2]                     # 2.5 is a tie between 2 and 3 -> lower class


# ---------------------------------------------------------------- X7-TN / X7-MT against the official forward

def test_tn_features_match_the_official_classification_forward():
    import torch
    torch.manual_seed(0)
    g = XM.TN_GRID[1]
    net = XM.tn_net(10, 162, 16, g).eval()
    official = VL.timesnet().Model(XM.tn_configs(10, 16, g)).eval()
    state = {k[len("core."):]: v for k, v in net.state_dict().items() if k.startswith("core.")}
    official.load_state_dict(state, strict=False)
    x = torch.randn(4, 16, 10)
    proj = official.projection
    with torch.no_grad():
        ours = proj(net.features(x))
        theirs = official(x, torch.ones(4, 16), None, None)
    assert torch.allclose(ours, theirs, atol=1e-6)
    assert tuple(net(x, torch.zeros(4, 162)).shape) == (4, 6) and net.head.out.in_features == 16 * 32 + 32


@pytest.mark.parametrize("gi", [0, 1, 2])
def test_mt_features_match_the_official_classification_forward(gi):
    import torch
    torch.manual_seed(0)
    g = XM.MT_GRID[gi]
    net = XM.mt_net(10, 162, 16, g).eval()
    official = VL.moderntcn().Model(XM.mt_configs(10, 16, g)).eval()
    state = {k[len("core."):]: v for k, v in net.state_dict().items() if k.startswith("core.")}
    missing, unexpected = official.load_state_dict(state, strict=False)
    assert unexpected == [] and all(k.startswith("model.head_class") for k in missing)
    x = torch.randn(3, 16, 10)
    with torch.no_grad():
        ours = official.model.head_class(net.features(x))
        theirs = official(x, None, None, None)
    assert torch.allclose(ours, theirs, atol=1e-5)
    assert tuple(net(x, torch.zeros(3, 162)).shape) == (3, 6)


def test_mt_learning_rate_follows_the_official_code():
    import torch
    net = torch.nn.Linear(2, 2)
    opt, state = XM.mt_optimiser(net, {"lr": 1e-3}, n_batches=10)
    lrs = []
    for epoch in range(1, 16):
        lrs.append(opt.param_groups[0]["lr"])
        XM.mt_epoch_end(opt, state, epoch)
    assert lrs[0] == pytest.approx(1e-3 / 25) and lrs[4] == pytest.approx(1e-3 / 25)
    assert lrs[5] == pytest.approx(1e-3 / 16) and lrs[9] == pytest.approx(1e-3 / 16)
    assert lrs[10] == pytest.approx(1e-3 / 512) and lrs[14] == pytest.approx(1e-3 / 512)


# ---------------------------------------------------------------- X7-OF

def test_patchify_matches_the_official_rearrangement():
    import torch
    x = torch.arange(2 * 16 * 3, dtype=torch.float32).reshape(2, 16, 3)
    for patch, stride in ((4, 2), (8, 4)):
        p = XM.patchify(x, patch, stride)
        N = XM.n_patches(16, patch, stride)
        assert tuple(p.shape) == (2, N, patch * 3)
        padded = torch.cat([x, x[:, -1:].expand(2, stride, 3)], dim=1)
        for k in range(N):
            block = padded[:, k * stride:k * stride + patch, :]            # (n, patch, C)
            assert torch.equal(p[:, k], block.reshape(2, -1))           # (p m): patch index outer, channel inner
    assert XM.n_patches(16, 4, 2) == 8 and XM.n_patches(16, 8, 4) == 4


@pytest.mark.skipif(not HAVE_GPT2, reason="GPT-2 not in the fixed local directory")
def test_of_freezes_all_but_layer_norms_and_position_embeddings():
    net = XM.of_net(10, 162, 16, XM.OF_GRID[0])
    assert len(net.gpt2.h) == 6
    trainable = [n for n, p in net.named_parameters() if p.requires_grad]
    gpt = [n for n in trainable if n.startswith("gpt2.")]
    assert gpt and all("ln" in n or "wpe" in n for n in gpt)
    assert "gpt2.wte.weight" not in trainable and any(n.startswith("token.") for n in trainable)
    assert net.ln_proj.normalized_shape == (768 * 8,)


# ---------------------------------------------------------------- X7-PF

def test_context_rows_are_stratified_and_reproducible():
    y = np.array([0] * 300 + [1] * 250 + [2] * 200 + [3] * 150 + [4] * 60 + [5] * 40)
    idx = XM_idx = pfn.context_rows(y, 0, 500)
    assert len(idx) == 500 and len(set(idx)) == 500 and np.all(np.diff(idx) > 0)
    counts = np.bincount(y[idx], minlength=6)
    exact = 500 * np.bincount(y) / len(y)
    assert np.all(np.abs(counts - exact) < 1)
    assert np.array_equal(XM_idx, pfn.context_rows(y, 0, 500)) and not np.array_equal(idx, pfn.context_rows(y, 1, 500))
    assert np.array_equal(pfn.context_rows(y, 0, 5000), np.arange(len(y)))
    s, c = np.zeros((3, 16, 2)), np.ones((3, 4))
    s[0, 1, 0] = 7
    r = pfn.rows(s, c)
    assert r.shape == (3, 36) and r[0, 2] == 7                          # time-major: t1, channel 0 is column 2


@pytest.mark.skipif(not HAVE_TABPFN, reason="tabpfn or the v2 checkpoint not available")
def test_pf_fits_and_the_saved_context_reproduces_validation(tmp_path):
    d = fake_data(tmp_path, 120, 60)
    args, (s_va, c_va) = _split(d)
    r = pfn.fit_pf(*args, 0, device="cpu", context_size=100)
    assert [t["context_rows"] for t in r["trace"]] == [100, 120]
    assert r["selected"]["validation_macro_f1"] > 0.4
    assert np.array_equal(pfn.predict_pf(r["model"], s_va, c_va, device="cpu"), r["val_pred"])


# ---------------------------------------------------------------- training on fake data

def _check_fit(fit, d, condition, kind, **kw):
    args, (s_va, c_va) = _split(d, condition)
    a = fit(*args, 0, **kw)
    b = fit(*args, 0, **kw)
    assert a["trace"] == b["trace"]
    assert np.array_equal(XI.predict(kind, a["model"], s_va, c_va), a["val_pred"])
    return a


@pytest.mark.parametrize("condition", ["primary", "S4"])
def test_gr_learns_is_reproducible_and_predicts_from_saved_state(tmp_path, condition):
    a = _check_fit(XM.fit_gr, fake_data(tmp_path), condition, "X7-GR", grid=({"E": 32, "H": 32, "dropout": 0.15},),
                   max_epochs=20, patience=20)
    # 180 toy samples, small net: clearly above the 1/6 chance level is the check (0.35 / 0.31 observed)
    assert a["selected"]["validation_macro_f1"] > 0.25


@pytest.mark.parametrize("condition", ["primary", "S4"])
def test_gm_learns_is_reproducible_and_predicts_from_saved_state(tmp_path, condition):
    # libraries (5, 20): the toy training set has about 30 rows per class, too few for the registered 50
    a = _check_fit(XM.fit_gm, fake_data(tmp_path), condition, "X7-GM", hidden=(16,), libraries=(5, 20), n_pairs=2000,
                   max_epochs=4, patience=4)
    assert {t["library"] for t in a["trace"]} == {5, 20} and a["selected"]["validation_macro_f1"] > 0.25


@pytest.mark.parametrize("condition", ["primary", "S4"])
def test_tn_learns_is_reproducible_and_predicts_from_saved_state(tmp_path, condition):
    a = _check_fit(XM.fit_tn, fake_data(tmp_path), condition, "X7-TN", grid=(XM.TN_GRID[0],), max_epochs=6, patience=6)
    assert a["selected"]["validation_macro_f1"] > 0.25


@pytest.mark.parametrize("gi", [0, 2])
def test_mt_learns_is_reproducible_and_predicts_from_saved_state(tmp_path, gi):
    a = _check_fit(XM.fit_mt, fake_data(tmp_path), "primary", "X7-MT", grid=(dict(XM.MT_GRID[gi], lr=1e-2),),
                   max_epochs=8, patience=8)
    assert a["selected"]["validation_macro_f1"] > 0.3


@pytest.mark.skipif(not HAVE_GPT2, reason="GPT-2 not in the fixed local directory")
def test_of_learns_is_reproducible_and_predicts_from_saved_state(tmp_path):
    a = _check_fit(XM.fit_of, fake_data(tmp_path, 96, 48), "S4", "X7-OF", grid=(XM.OF_GRID[2],), epochs=3)
    assert not any(k.startswith("gpt2.h.0.attn.c_attn") for k in a["model"]["state_dict"])   # frozen weights not saved
    assert any(k.startswith("gpt2.h.0.ln_1") for k in a["model"]["state_dict"])


def test_ties_keep_the_earlier_grid_point_and_epoch_and_patience(tmp_path, monkeypatch):
    d = fake_data(tmp_path, 120, 30)
    args, _ = _split(d)
    monkeypatch.setattr(XM, "macro_f1", lambda y, p: 0.5)
    r = XM.fit_gr(*args, 0, grid=XM.GR_GRID[:2], max_epochs=20, patience=2)
    assert r["selected"]["grid_index"] == 0 and r["selected"]["epoch"] == 1
    assert [t["epoch"] for t in r["trace"]] == [1, 2, 3] * 2
    r = XM.fit_gm(*args, 0, hidden=(8, 16), libraries=(5, 10), n_pairs=200, max_epochs=10, patience=2)
    assert (r["selected"]["grid_index"], r["selected"]["epoch"], r["selected"]["library"]) == (0, 1, 5)
    assert [t["epoch"] for t in r["trace"] if t["grid_index"] == 0] == [1, 1, 2, 2, 3, 3]


# ---------------------------------------------------------------- job, selection

@pytest.mark.parametrize("model,condition,extra", [
    ("X7-GR", "primary", {"grid": [{"E": 16, "H": 16, "dropout": 0.0}], "max_epochs": 2, "patience": 2}),
    ("X7-TN", "S4", {"grid": [XM.TN_GRID[0]], "max_epochs": 2, "patience": 2}),
    ("X7-GM", "S4", {"grid": [8], "libraries": [5, 10], "n_pairs": 200, "max_epochs": 2, "patience": 2})])
def test_job_writes_outputs_and_the_saved_model_reproduces_validation(tmp_path, model, condition, extra):
    d = fake_data(tmp_path, 120, 60)
    jdir = tmp_path / "job"
    spec = dict({"job_id": "%s_%s_s0" % (model, condition), "model": model, "condition": condition, "seed": 0,
                 "data_dir": str(d), "out_dir": str(jdir)}, **extra)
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


def _fake_job(run, j, state="COMPLETED"):
    jd = run / "jobs" / j["job_id"]
    jd.mkdir(parents=True)
    (jd / "spec.json").write_text(json.dumps(j))
    (jd / "status.json").write_text(json.dumps({"state": state}))
    (jd / "selected.json").write_text(json.dumps({"validation_macro_f1": 0.7 + 0.1 * j["seed"]}))
    (jd / "val_predictions.jsonl").write_text('{"a": 1}\n{"a": 2}\n')
    (jd / "model.pt").write_bytes(b"w")


def test_selection_build_from_completed_and_closed_runs(tmp_path, monkeypatch):
    # supplement 4: the desktop cpu run is closed after its dispatcher was stopped; the rest ran as cpu_mu72
    from intentcot.round3.x7 import close_run as CR
    monkeypatch.setattr(XS, "ROOT", tmp_path)
    monkeypatch.setattr(XS, "N_VALIDATION", 2)
    runs = []
    for queue in ("cpu", "gpu", "pf", "cpu_mu72"):
        run = tmp_path / ("run_" + queue)
        (run / "jobs").mkdir(parents=True)
        plan = XR.plan_jobs(queue)
        (run / "jobs_plan.json").write_text(json.dumps(plan))
        (run / "FILES.sha256").write_text(queue)
        for j in plan:
            if queue != "cpu" or j["job_id"] not in XR.MU72_CPU_JOBS:
                _fake_job(run, j)
        state = "RUNNING" if queue == "cpu" else "COMPLETED"
        (run / "run_status.json").write_text(json.dumps({"state": state, "failed": []}))
        runs.append(run)
    with pytest.raises(SystemExit, match="not completed"):
        XS.build(runs)
    monkeypatch.setattr("intentcot.round3.llm.run.make_tar", lambda out: (Path(out).with_suffix(".tar"), "d"))
    record, _, _ = CR.close(runs[0], "authorization.yaml")
    assert record["state"] == "DISPATCH_STOPPED" and record["failed"] == []
    assert record["not_started"] == list(XR.MU72_CPU_JOBS) and len(record["completed"]) == 10
    out = XS.build(runs)
    assert len(out["selected"]) == 36 and out["validation_only"] is True
    assert out["seed_mean_validation_macro_f1"]["X7-PF"]["S4"] == pytest.approx(0.8)
    assert out["selected"]["X7-OF_primary_s1"]["queue"] == "gpu" and out["selected"]["X7-GM_S4_s0"]["queue"] == "cpu_mu72"
    assert out["selected"]["X7-PF_S4_s2"]["queue"] == "pf" and out["selected"]["X7-MT_S4_s0"]["queue"] == "cpu"
    assert out["selected"]["X7-MT_S4_s1"]["queue"] == "cpu_mu72"


def test_close_run_refuses_running_jobs_and_normal_runs(tmp_path, monkeypatch):
    from intentcot.round3.x7 import close_run as CR
    run = tmp_path / "run"
    (run / "jobs").mkdir(parents=True)
    plan = XR.plan_jobs("cpu")[:3]
    (run / "jobs_plan.json").write_text(json.dumps(plan))
    (run / "run_status.json").write_text(json.dumps({"state": "RUNNING", "failed": []}))
    _fake_job(run, plan[0])
    _fake_job(run, plan[1], state="RUNNING")
    with pytest.raises(SystemExit, match="still running"):
        CR.close(run, "a.yaml")
    (run / "jobs" / plan[1]["job_id"] / "status.json").write_text(json.dumps({"state": "FAILED"}))
    monkeypatch.setattr("intentcot.round3.llm.run.make_tar", lambda out: (Path(out).with_suffix(".tar"), "d"))
    record, _, _ = CR.close(run, "a.yaml")
    assert record["failed"] == [plan[1]["job_id"]] and record["not_started"] == [plan[2]["job_id"]]
    assert CR.run_ok(run) == (False, "DISPATCH_STOPPED")
    with pytest.raises(SystemExit, match="already closed"):
        CR.close(run, "a.yaml")
    done = tmp_path / "done"
    done.mkdir()
    (done / "run_status.json").write_text(json.dumps({"state": "COMPLETED", "failed": []}))
    assert CR.run_ok(done) == (True, "COMPLETED")
    with pytest.raises(SystemExit, match="ended normally"):
        CR.close(done, "a.yaml")


# ---------------------------------------------------------------- test stage and report

def test_rescore_check_tolerance():
    from intentcot.round3.teststage import x7predict as XP
    rows = [{"sample_id": s, "pred": LABELS[0]} for s in "abcd"]
    assert XP.rescore_check("job", list("abcd"), np.array([0, 0, 0, 0]), rows) == 0
    with pytest.raises(SystemExit, match="STOP"):
        XP.rescore_check("job", list("abcd"), np.array([0, 1, 0, 0]), rows, tolerance=0)
    assert XP.rescore_check("job", list("abcd"), np.array([0, 1, 1, 0]), rows, tolerance=2) == 2
    with pytest.raises(SystemExit, match="STOP"):
        XP.rescore_check("job", list("abdc"), np.array([0, 0, 0, 0]), rows, tolerance=12)
    assert XP.TOLERANCE == {"cpu": 0, "gpu": 12}


def test_differences_and_wording_follow_the_registration():
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        idx = _index()
        good = {r["sample_id"]: r["label"] for r in idx}
        half = {r["sample_id"]: (r["label"] if r["seed"] % 2 else LABELS[0]) for r in idx}
        arms = {m: [half] * 3 for m in X7M.MODELS}
        arms.update({"X7-PF": [good] * 3, "A1": [good] * 3, "A4": [half] * 3, "O1": [half]})
        d = X7M.differences(idx, arms, B=100)
        assert set(d) == {"%s_minus_%s" % (m, a) for m in X7M.MODELS for a in ("A1", "A4", "O1")}
        assert d["X7-PF_minus_A1"]["arena_reading"] == "comparable_to_A1"
        assert d["X7-GR_minus_A4"]["arena_reading"] == "equivalent_to_A4"
        w = X7M.headline_wording(d)
        assert w["all_below_A1"] is False and "X7-PF" in w["not_below"] and w["registered_sentence"] is None
        arms.pop("O1")
        assert set(X7M.differences(idx, arms, B=100)) == {"%s_minus_%s" % (m, a) for m in X7M.MODELS for a in ("A1", "A4")}
    below = {"%s_minus_A1" % m: {"arena_reading": "below_A1"} for m in X7M.MODELS}
    assert X7M.headline_wording(below)["registered_sentence"].startswith("在完全观测、16 帧条件下，六种顶会、顶刊方法")


def test_test_stage_refuses_an_uncommitted_selection(monkeypatch):
    from intentcot.round3.teststage import x7predict as XP
    from intentcot.round3.teststage import x3metrics as X3M
    monkeypatch.setattr(C, "enforce", lambda *a, **k: None)
    monkeypatch.setattr(X3M, "_committed", lambda p: False)
    with pytest.raises(SystemExit, match="committed"):
        XP.main(["--queue", "cpu"])
    with pytest.raises(SystemExit, match="committed"):
        X7M.main([])
