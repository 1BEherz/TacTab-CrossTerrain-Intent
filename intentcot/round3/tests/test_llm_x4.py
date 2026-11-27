"""Exploratory X4: the X3 random-init 0.5B trained longer with early stopping (supplement_v1_addendum6)."""
from __future__ import annotations

import json

import pytest
import torch

from intentcot.round3.features import LABELS
from intentcot.round3.tests.test_llm import fake_rows, needs_tok, tiny, write_rows
from intentcot.round3.tests.test_llm_x3 import _job_dir


@pytest.fixture(scope="module")
def tok():
    from intentcot.round3.tests.test_llm import SNAPSHOT
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(SNAPSHOT), local_files_only=True)


def _loaders(tok):
    return {"tokenizer": lambda d: tok, "model": lambda model_dir, seed: tiny(len(tok), dtype=torch.float32, seed=seed)}


def test_x4_plan_follows_the_registration_and_x3_is_unchanged():
    from intentcot.round3.llm import xscratch as X
    p4 = X.train_plan("X4")
    assert p4["exp"] == "X4" and p4["host"] == "dell" and len(p4["jobs"]) == 6
    assert {(j["lr"], j["seed"]) for j in p4["jobs"]} == {(lr, s) for lr in (3e-5, 1e-4) for s in (0, 1, 2)}
    assert all(j["epochs"] == 15 and j["patience"] == 3 and j["keep"] == "best_last" and j["exp"] == "X4" for j in p4["jobs"])
    assert X.job_id(3e-5, 1, "X4") == "X4_lr3e-5_s1"
    p3 = X.train_plan()
    assert len(p3["jobs"]) == 9 and all(j["epochs"] == 3 and j.get("patience") is None for j in p3["jobs"])
    assert X.EXPS["X3"]["lrs"] == (1e-4, 3e-4, 1e-3)


@needs_tok
def test_early_stop_after_three_epochs_without_a_new_best_keeps_best_and_last(tmp_path, tok, monkeypatch):
    from intentcot.round3.llm import xscratch as X
    seq = iter([0.5, 0.6, 0.6, 0.55, 0.59, 0.9, 0.9])
    monkeypatch.setattr(X.S, "macro_f1", lambda labels, preds: next(seq))
    data = tmp_path / "data"
    write_rows(data / "train_full_T16_prompts.jsonl", fake_rows(5, seed=1))
    write_rows(data / "validation_full_T16_prompts.jsonl", fake_rows(4, seed=2))
    spec = {"job_id": "X4_lr1e-4_s0", "kind": "scratch_train_score", "exp": "X4", "condition": "primary", "seed": 0,
            "lr": 1e-4, "model_dir": "unused", "data_dir": str(data), "out_dir": str(tmp_path / "out"), "device": "cpu",
            "epochs": 10, "patience": 3, "keep": "best_last", "max_train": None, "max_val": None}
    status = X.run_job(spec, loaders=_loaders(tok))
    assert status["state"] == "COMPLETED", status.get("error")
    assert status["epochs_completed"] == 5 and status["stopped_early"] is True and status["best_epoch"] == 2
    out = tmp_path / "out"
    kept = sorted(p.parent.name for p in (out / "train").glob("epoch_*/model.safetensors"))
    assert kept == ["epoch_2", "epoch_5"]
    assert sorted(json.loads((out / "weights_sha256.json").read_text())) == ["1", "2", "3", "4", "5"]
    assert len(list((out / "scores").glob("epoch_*.jsonl"))) == 5
    cfg = json.loads((out / "config.json").read_text())
    assert cfg["epochs"] == 10 and cfg["total_updates"] == 10 and cfg["early_stopping_patience"] == 3
    assert cfg["learning_rate_grid"] == [3e-5, 1e-4]


@needs_tok
def test_x4_refuses_an_unregistered_lr(tmp_path, tok):
    from intentcot.round3.llm import xscratch as X
    data = tmp_path / "data"
    write_rows(data / "train_full_T16_prompts.jsonl", fake_rows(2))
    write_rows(data / "validation_full_T16_prompts.jsonl", fake_rows(2))
    spec = {"job_id": "X4_bad", "kind": "scratch_train_score", "exp": "X4", "condition": "primary", "seed": 0, "lr": 3e-4,
            "model_dir": "unused", "data_dir": str(data), "out_dir": str(tmp_path / "out"), "device": "cpu", "epochs": 1}
    assert X.run_job(spec, loaders=_loaders(tok))["state"] == "FAILED"


def test_x4_selection_handles_more_epochs_and_ties_to_smaller_lr(tmp_path):
    from intentcot.round3.llm import x3select as XS
    from intentcot.round3.llm import xscratch as X
    ref = {}
    runs = {3e-5: [{1: 2, 2: 3, 3: 5, 4: 5, 5: 4, 6: 4, 7: 4}] * 3, 1e-4: [{1: 5, 2: 4, 3: 4, 4: 4}] * 3}
    for lr, rr in runs.items():
        for s, eps in enumerate(rr):
            ref.update(_job_dir(tmp_path, X.job_id(lr, s, "X4"), eps))
    reps = {X.job_id(lr, s, "X4"): XS.run_report(tmp_path / X.job_id(lr, s, "X4"), ref, exp="X4") for lr in (3e-5, 1e-4) for s in range(3)}
    assert reps["X4_lr3e-5_s0"]["selected_epoch"] == 3 and reps["X4_lr3e-5_s0"]["epochs_completed"] == 7
    assert reps["X4_lr1e-4_s0"]["selected_epoch"] == 1
    lr, means = XS.choose_lr(reps, exp="X4")
    assert means["3e-5"] == pytest.approx(means["1e-4"]) and lr == 3e-5


def test_first_epoch_reaching_a_threshold():
    from intentcot.round3.teststage import x3metrics as M
    eps = {"1": {"macro_f1": 0.5}, "2": {"macro_f1": 0.87}, "3": {"macro_f1": 0.9}}
    assert M.first_epoch_reaching(eps, 0.866) == 2
    assert M.first_epoch_reaching(eps, 0.95) is None


def test_x4_table_rows_and_differences():
    from intentcot.round3.teststage import metrics as MT
    from intentcot.round3.teststage import x3metrics as M
    idx = []
    for m in MT.TEST_MAPS:
        for e in range(8):
            for k in range(3):
                idx.append({"sample_id": "%s/%d/%d" % (m, e, k), "map": m, "seed": e, "arena_id": e % 4,
                            "label": LABELS[(e + k) % 6], "ambiguous": False})
    good = {r["sample_id"]: r["label"] for r in idx}
    half = {r["sample_id"]: (r["label"] if r["seed"] % 2 else LABELS[0]) for r in idx}
    arms = {"X4": [good] * 3, "0.5B_scratch": [half] * 3, "0.5B_LoRA": [good] * 3, "A4": [half] * 3}
    t = M.table(idx, arms, B=200, pairs=M.PAIRS_X4)
    assert set(t["differences"]) == {"X4_minus_A4", "X4_minus_0.5B_LoRA", "X4_minus_0.5B_scratch"}
    assert t["differences"]["X4_minus_0.5B_LoRA"]["estimate"] == pytest.approx(0.0)
    assert t["differences"]["X4_minus_A4"]["estimate"] > 0
