"""Exploratory X3: random-init Qwen2.5-0.5B architecture, full-parameter training (supplement_v1_addendum5)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import torch

from intentcot.round3.features import LABELS
from intentcot.round3.tests.test_llm import fake_rows, needs_tok, tiny, write_rows


@pytest.fixture(scope="module")
def tok():
    from intentcot.round3.tests.test_llm import SNAPSHOT
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(SNAPSHOT), local_files_only=True)


def _loaders(tok, built=None):
    def model(model_dir, seed):
        m = tiny(len(tok), dtype=torch.float32, seed=seed)
        if built is not None:
            built.append(seed)
        return m
    return {"tokenizer": lambda d: tok, "model": model}


def _train_spec(tmp_path, lr=1e-3, seed=0, epochs=2):
    data = tmp_path / "data"
    write_rows(data / "train_full_T16_prompts.jsonl", fake_rows(5, seed=1))
    write_rows(data / "validation_full_T16_prompts.jsonl", fake_rows(4, seed=2))
    return {"job_id": "X3_lr1e-3_s%d" % seed, "kind": "scratch_train_score", "condition": "primary", "seed": seed,
            "lr": lr, "model_dir": "unused", "data_dir": str(data), "out_dir": str(tmp_path / "out"), "device": "cpu",
            "epochs": epochs, "max_train": None, "max_val": None}


def test_plan_has_nine_runs_on_dell_with_the_registered_grid():
    from intentcot.round3.llm import xscratch as X
    plan = X.train_plan()
    assert X.LRS == (1e-4, 3e-4, 1e-3) and X.GRAD_CLIP == 1.0
    assert plan["host"] == "dell" and len(plan["jobs"]) == 9
    assert {(j["lr"], j["seed"]) for j in plan["jobs"]} == {(lr, s) for lr in X.LRS for s in (0, 1, 2)}
    assert all(j["kind"] == "scratch_train_score" and j["condition"] == "primary" and j["epochs"] == 3 for j in plan["jobs"])
    assert plan["models"]["0.5B-scratch"]["dir"] == "model"
    assert X.job_id(3e-4, 2) == "X3_lr3e-4_s2"


@needs_tok
def test_scratch_train_is_full_parameter_from_config_and_scores_each_epoch(tmp_path, tok):
    from intentcot.round3.llm import xscratch as X
    built = []
    spec = _train_spec(tmp_path)
    status = X.run_job(spec, loaders=_loaders(tok, built))
    assert status["state"] == "COMPLETED", status.get("error")
    assert status["diverged"] is False and built == [0]
    out = tmp_path / "out"
    cfg = json.loads((out / "config.json").read_text())
    assert cfg["full_parameter"] is True and cfg["pretrained_weights"] is None and cfg["learning_rate"] == 1e-3
    assert cfg["gradient_clip_norm"] == 1.0 and cfg["effective_batch"] == 16 and cfg["init_seed"] == 0
    shas = json.loads((out / "weights_sha256.json").read_text())
    for e in ("1", "2"):
        rows = [json.loads(l) for l in (out / "scores" / ("epoch_%s.jsonl" % e)).read_text().splitlines()]
        assert len(rows) == 4 and all(len(r["scores"]) == 6 for r in rows)
        w = out / "train" / ("epoch_%s" % e) / "model.safetensors"
        assert hashlib.sha256(w.read_bytes()).hexdigest() == shas[e]
    log = [json.loads(l) for l in (out / "train_log.jsonl").read_text().splitlines()]
    assert all("grad_norm" in r for r in log) and len(log) == 2


@needs_tok
def test_all_parameters_change(tmp_path, tok):
    from intentcot.round3.llm import xscratch as X
    from safetensors.torch import load_file
    spec = _train_spec(tmp_path, epochs=2)  # the first update has lr 0 (warmup), as in A1
    X.run_job(spec, loaders=_loaders(tok))
    trained = load_file(str(tmp_path / "out" / "train" / "epoch_2" / "model.safetensors"))
    init = tiny(len(tok), dtype=torch.float32, seed=0).state_dict()
    changed = [k for k in trained if not torch.equal(trained[k], init[k])]
    assert len(changed) == len(trained)


@needs_tok
def test_divergence_is_recorded_not_a_failure(tmp_path, tok, monkeypatch):
    from intentcot.round3.llm import xscratch as X
    calls = {"n": 0}
    orig = X.ScratchTrainer.sample_loss

    def nan_late(self, index):
        calls["n"] += 1
        loss = orig(self, index)
        return loss * float("nan") if calls["n"] > 5 else loss
    monkeypatch.setattr(X.ScratchTrainer, "sample_loss", nan_late)
    status = X.run_job(_train_spec(tmp_path, epochs=2), loaders=_loaders(tok))
    assert status["state"] == "COMPLETED" and status["diverged"] is True
    assert status["epochs_completed"] == 1
    metrics = json.loads((tmp_path / "out" / "metrics.json").read_text())
    assert list(metrics["validation_macro_f1"]) == ["1"]


@needs_tok
def test_scratch_test_reloads_weights_reproduces_validation_and_checks_sha(tmp_path, tok):
    from intentcot.round3.llm import xscratch as X
    spec = _train_spec(tmp_path, epochs=1)
    X.run_job(spec, loaders=_loaders(tok))
    out = tmp_path / "out"
    data = tmp_path / "tdata"
    val = [json.loads(l) for l in (tmp_path / "data" / "validation_full_T16_prompts.jsonl").read_text().splitlines()]
    write_rows(data / "valcheck_primary_prompts.jsonl", val)
    stored = (out / "scores" / "epoch_1.jsonl").read_text()
    (data / "valcheck_X3_lr1e-3_s0_scores.jsonl").write_text(stored)
    write_rows(data / "test_full_T16_prompts.jsonl.xz", fake_rows(3, seed=9), xz=True)
    w = out / "train" / "epoch_1" / "model.safetensors"
    tspec = {"job_id": "X3_lr1e-3_s0", "kind": "scratch_test", "condition": "primary", "seed": 0, "model_dir": "unused",
             "data_dir": str(data), "out_dir": str(tmp_path / "test"), "device": "cpu", "weights_path": str(w),
             "weights_sha256": hashlib.sha256(w.read_bytes()).hexdigest()}
    status = X.run_job(tspec, loaders=_loaders(tok))
    assert status["state"] == "COMPLETED", status.get("error")
    check = json.loads((tmp_path / "test" / "valcheck.json").read_text())
    assert check["pred_mismatches"] == 0 and check["max_abs_score_diff"] < 1e-4
    assert len((tmp_path / "test" / "scores" / "test.jsonl").read_text().splitlines()) == 3
    bad = dict(tspec, out_dir=str(tmp_path / "test_bad"), weights_sha256="0" * 64)
    assert X.run_job(bad, loaders=_loaders(tok))["state"] == "FAILED"


def _job_dir(root, job, epoch_f1s, diverged=False):
    """epoch_f1s: {epoch: n correct out of 6} written as score rows."""
    d = root / job
    (d / "scores").mkdir(parents=True)
    ref = {}
    for e, k in epoch_f1s.items():
        rows = []
        for i in range(6):
            sid = "V/%d" % i
            ref[sid] = LABELS[i]
            pred = LABELS[i] if i < k else LABELS[(i + 1) % 6]
            sc = [0.0] * 6
            sc[LABELS.index(pred)] = 1.0
            rows.append({"sample_id": sid, "label": LABELS[i], "scores": sc, "pred": pred})
        (d / "scores" / ("epoch_%d.jsonl" % e)).write_text("".join(json.dumps(r) + "\n" for r in rows))
    (d / "weights_sha256.json").write_text(json.dumps({str(e): "%064d" % e for e in epoch_f1s}))
    (d / "status.json").write_text(json.dumps({"state": "COMPLETED", "diverged": diverged}))
    return ref


def test_selection_epoch_ties_earlier_lr_by_seed_mean_ties_smaller(tmp_path):
    from intentcot.round3.llm import x3select as XS
    from intentcot.round3.llm import xscratch as X
    ref = {}
    # lr 1e-4: seeds best 4,4,4 ; lr 3e-4: 6,2,4 (mean 4, tie -> smaller lr wins); lr 1e-3: one run diverged with no epoch
    spec = {1e-4: [{1: 4, 2: 4, 3: 3}] * 3, 3e-4: [{1: 6, 2: 6, 3: 6}, {1: 2}, {1: 4, 2: 4}], 1e-3: [{1: 6}, {}, {1: 6}]}
    for lr, runs in spec.items():
        for s, eps in enumerate(runs):
            ref.update(_job_dir(tmp_path, X.job_id(lr, s), eps, diverged=len(eps) < 3))
    reps = {X.job_id(lr, s): XS.run_report(tmp_path / X.job_id(lr, s), ref) for lr in X.LRS for s in range(3)}
    assert reps["X3_lr1e-4_s0"]["selected_epoch"] == 1
    assert reps["X3_lr1e-3_s1"]["selected_epoch"] is None and reps["X3_lr1e-3_s1"]["validation_macro_f1"] == 0.0
    lr, means = XS.choose_lr(reps)
    f4 = reps["X3_lr1e-4_s0"]["validation_macro_f1"]
    assert means["1e-4"] == pytest.approx(f4)
    assert lr == 1e-4 or means[X.lr_tag(lr)] > means["1e-4"]
    # build an exact tie between 1e-4 and 3e-4 and check the smaller wins
    tie = {k: dict(v) for k, v in reps.items()}
    for s in range(3):
        tie[X.job_id(3e-4, s)]["validation_macro_f1"] = f4
        tie[X.job_id(1e-3, s)]["validation_macro_f1"] = 0.0
    assert XS.choose_lr(tie)[0] == 1e-4


def test_xrun_dispatches_scratch_kinds_and_resolves_package_relative_model_dir(tmp_path):
    from intentcot.round3.llm import xrun as XR
    assert XR.module_for("train_score") == "intentcot.round3.llm.job"
    assert XR.module_for("a1_test") == "intentcot.round3.llm.testjob"
    assert XR.module_for("scratch_train_score") == XR.module_for("scratch_test") == "intentcot.round3.llm.xscratch"
    assert XR.model_dir(tmp_path, "model") == str(tmp_path / "model")
    assert XR.model_dir(tmp_path, "/abs/models/x") == "/abs/models/x"
    assert XR.TRAIN_KINDS == ("train_score", "scratch_train_score")


def test_tar_leaves_out_full_weights():
    from intentcot.round3.llm import run as RUN
    assert "model.safetensors" in RUN.EXCLUDE_FROM_TAR and "adapter_model.safetensors" in RUN.EXCLUDE_FROM_TAR


def test_train_package_ships_config_and_tokenizer_but_no_weights_and_no_test(tmp_path, monkeypatch):
    from intentcot.round3.llm import x3package as XP
    feat = tmp_path / "feat"
    for split in ("train", "validation", "test"):
        write_rows(feat / ("%s_full_T16_prompts.jsonl" % split), fake_rows(2))
    model = tmp_path / "m"
    model.mkdir()
    lines = []
    for name in XP.MODEL_FILES + ("model.safetensors",):
        (model / name).write_bytes(name.encode())
        lines.append("%s  %s" % (hashlib.sha256(name.encode()).hexdigest(), name))
    sha = tmp_path / "sha.txt"
    sha.write_text("\n".join(lines) + "\n")
    monkeypatch.setattr(XP, "FEAT", feat)
    monkeypatch.setattr(XP.closed, "check", lambda p: p)
    pkg = XP.build_train(tmp_path / "pkg", model_src=model, model_sha=sha)
    names = sorted(p.name for p in (pkg / "data").iterdir())
    assert names == ["train_full_T16_prompts.jsonl.xz", "validation_full_T16_prompts.jsonl.xz"]
    assert sorted(p.name for p in (pkg / "model").iterdir()) == sorted(XP.MODEL_FILES)
    expected = (pkg / "model_expected_0.5B-scratch.sha256").read_text()
    assert "model.safetensors" not in expected and len(expected.splitlines()) == len(XP.MODEL_FILES)
    plan = json.loads((pkg / "plan.json").read_text())
    assert plan["exp"] == "X3" and len(plan["jobs"]) == 9
    assert (pkg / "code/intentcot/round3/llm/xscratch.py").is_file()


def test_x3_table_rows_and_differences():
    from intentcot.round3.teststage import metrics as MT
    from intentcot.round3.teststage import x3metrics as X3M
    idx = []
    for m in MT.TEST_MAPS:
        for e in range(8):
            for k in range(3):
                idx.append({"sample_id": "%s/%d/%d" % (m, e, k), "map": m, "seed": e, "arena_id": e % 4,
                            "label": LABELS[(e + k) % 6], "ambiguous": False})
    good = {r["sample_id"]: r["label"] for r in idx}
    half = {r["sample_id"]: (r["label"] if r["seed"] % 2 else LABELS[0]) for r in idx}
    t = X3M.table(idx, {"0.5B_scratch": [half] * 3, "0.5B_LoRA": [good] * 3, "A4": [half] * 3}, B=200)
    assert list(t["rows"]) == ["0.5B_scratch", "0.5B_LoRA", "A4"]
    assert t["rows"]["0.5B_LoRA"]["pooled"] == pytest.approx(1.0)
    assert t["differences"]["0.5B_scratch_minus_A4"]["estimate"] == pytest.approx(0.0)
    d = t["differences"]["0.5B_LoRA_minus_0.5B_scratch"]
    assert d["estimate"] > 0 and d["arena_ci"][0] <= d["estimate"] <= d["arena_ci"][1]
    assert set(t["differences"]) == {"0.5B_scratch_minus_A4", "0.5B_LoRA_minus_A4", "0.5B_LoRA_minus_0.5B_scratch"}
