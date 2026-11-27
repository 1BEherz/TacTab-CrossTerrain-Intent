"""RR-02 R-S1 A1 job (implementation_note.md section 2.4): continue LoRA from the selected adapter on the k-shot tanks
only (5 epochs, lr 5e-5 constant, accumulation min(8, n)), then label-score the evaluation pool; k = 0 re-scores and
must reproduce the committed predictions exactly. CPU, tiny random Qwen2, real Qwen tokenizer."""
import hashlib
import json

import pytest
import torch

from intentcot.round3.llm import s1a1job as A
from intentcot.round3.llm import score as S
from intentcot.round3.llm import xrun as XR
from intentcot.round3.tests.test_llm import fake_rows, needs_tok, tiny, write_rows

pytestmark = needs_tok


@pytest.fixture(scope="module")
def tok():
    from intentcot.round3.tests.test_llm import SNAPSHOT
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(SNAPSHOT), local_files_only=True)


def _adapter(tmp_path, tok):
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(7)
    model = get_peft_model(tiny(len(tok)), LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                                                      target_modules=list(A.TARGET_MODULES), task_type="CAUSAL_LM"))
    for n, p in model.named_parameters():
        if "lora_B" in n:
            torch.nn.init.normal_(p, std=0.5)
    out = tmp_path / "adapter"
    model.save_pretrained(str(out))
    return out, {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.iterdir())}


def _loaders(tok):
    return {"tokenizer": lambda d: tok, "model": lambda d: tiny(len(tok))}


def _spec(tmp_path, tok, kind="s1_a1", train_ids=None, eval_ids=None, epochs=None, **kw):
    rows = fake_rows(40, seed=3)
    write_rows(tmp_path / "data" / "test_full_T16_prompts.jsonl", rows)
    adapter, sha = _adapter(tmp_path, tok)
    spec = {"job_id": "S1_A1_FractureLE_k8_j0", "kind": kind, "map": "FractureLE", "k": 8, "j": 0,
            "train_ids": train_ids if train_ids is not None else [r["sample_id"] for r in rows[:12]],
            "eval_ids": eval_ids if eval_ids is not None else [r["sample_id"] for r in rows[20:30]],
            "adapter_dir": str(adapter), "adapter_sha256": sha, "data_dir": str(tmp_path / "data"),
            "out_dir": str(tmp_path / "job"), "device": "cpu", "model_dir": "unused"}
    if epochs is not None:
        spec["epochs"] = epochs
    spec.update(kw)
    return spec, rows


def test_constants_follow_the_registered_recipe():
    assert A.EPOCHS == 5 and A.LR == 5e-5 and A.MAX_ACCUMULATION == 8
    assert A.TARGET_MODULES == ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    assert XR.module_for("s1_a1") == XR.module_for("s1_a1_k0") == "intentcot.round3.llm.s1a1job"


def test_adapt_config_constant_lr_and_accumulation():
    c = A.adapt_config(24, "FractureLE", 8, 0)
    assert c["learning_rate"] == 5e-5 and c["schedule"] == "constant" and c["warmup_updates"] == 0
    assert c["gradient_accumulation_steps"] == 8 and c["effective_batch"] == 8
    assert c["total_updates"] == 5 * 3 and c["epochs"] == 5 and c["seed"] == 0
    assert c["optimizer_kwargs"] == {"lr": 5e-5, "betas": [0.9, 0.999], "eps": 1e-8, "weight_decay": 0.01}
    small = A.adapt_config(5, "FractureLE", 8, 0)
    assert small["gradient_accumulation_steps"] == 5 and small["total_updates"] == 5


def test_zero_epochs_reproduces_scoring_with_the_selected_adapter(tmp_path, tok):
    from peft import PeftModel
    spec, rows = _spec(tmp_path, tok, epochs=0)
    status = A.run_job(spec, loaders=_loaders(tok))
    assert status["state"] == "COMPLETED", status.get("traceback")
    got = [json.loads(l) for l in (tmp_path / "job" / "scores" / "eval.jsonl").read_text().splitlines()]
    ref_model = PeftModel.from_pretrained(tiny(len(tok)), spec["adapter_dir"]).eval()
    ref = S.score_rows(ref_model, tok, rows[20:30], device="cpu")
    assert [g["sample_id"] for g in got] == spec["eval_ids"]
    for g, r in zip(got, ref):
        assert g["pred"] == r["pred"]
        assert max(abs(a - b) for a, b in zip(g["scores"], r["scores"])) < 1e-4


def test_training_runs_epochs_with_constant_lr_and_changes_the_adapter(tmp_path, tok):
    spec, rows = _spec(tmp_path, tok)
    status = A.run_job(spec, loaders=_loaders(tok))
    assert status["state"] == "COMPLETED", status.get("traceback")
    job = tmp_path / "job"
    log = [json.loads(l) for l in (job / "train_log.jsonl").read_text().splitlines()]
    assert len(log) == 5 * 2  # 12 tanks, accumulation 8 -> updates of 8 and 4
    assert [r["n_samples"] for r in log[:2]] == [8, 4]
    assert all(r["lr"] == pytest.approx(5e-5) for r in log)
    cfg = json.loads((job / "config.json").read_text())
    assert cfg["n_train"] == 12 and cfg["train_ids"] == spec["train_ids"]
    from safetensors.torch import load_file
    start = load_file(str(tmp_path / "adapter" / "adapter_model.safetensors"))
    final = load_file(str(job / "adapter_final" / "adapter_model.safetensors"))
    assert set(final) == set(start)
    assert any(not torch.equal(final[k], start[k].to(final[k].dtype)) for k in start)
    sha = json.loads((job / "adapter_final_sha256.json").read_text())
    assert sha["adapter_model.safetensors"] == hashlib.sha256((job / "adapter_final" / "adapter_model.safetensors").read_bytes()).hexdigest()
    assert len((job / "scores" / "eval.jsonl").read_text().splitlines()) == 10


def test_training_is_deterministic(tmp_path, tok):
    a, _ = _spec(tmp_path / "a", tok, epochs=1)
    b, _ = _spec(tmp_path / "b", tok, epochs=1)
    A.run_job(a, loaders=_loaders(tok))
    A.run_job(b, loaders=_loaders(tok))
    ra = (tmp_path / "a" / "job" / "scores" / "eval.jsonl").read_text()
    rb = (tmp_path / "b" / "job" / "scores" / "eval.jsonl").read_text()
    assert ra == rb


def test_overlap_between_training_and_evaluation_fails(tmp_path, tok):
    rows = fake_rows(40, seed=3)
    ids = [r["sample_id"] for r in rows]
    spec, _ = _spec(tmp_path, tok, train_ids=ids[:12], eval_ids=ids[10:20])
    status = A.run_job(spec, loaders=_loaders(tok))
    assert status["state"] == "FAILED" and "disjoint" in status["error"]


def test_changed_adapter_fails(tmp_path, tok):
    spec, _ = _spec(tmp_path, tok)
    spec["adapter_sha256"] = dict(spec["adapter_sha256"], **{"adapter_model.safetensors": "0" * 64})
    status = A.run_job(spec, loaders=_loaders(tok))
    assert status["state"] == "FAILED" and "SHA" in status["error"]


def test_k0_reproduces_committed_predictions_or_fails(tmp_path, tok):
    from peft import PeftModel
    spec, rows = _spec(tmp_path / "ok", tok, kind="s1_a1_k0", train_ids=[], k=0)
    ref_model = PeftModel.from_pretrained(tiny(len(tok)), spec["adapter_dir"]).eval()
    ref = S.score_rows(ref_model, tok, rows[20:30], device="cpu")
    write_rows(tmp_path / "ok" / "data" / "s1_k0_committed_FractureLE.jsonl", ref)
    status = A.run_job(spec, loaders=_loaders(tok))
    assert status["state"] == "COMPLETED", status.get("traceback")
    check = json.loads((tmp_path / "ok" / "job" / "k0check.json").read_text())
    assert check["pred_mismatches"] == 0 and check["n"] == 10

    spec, rows = _spec(tmp_path / "bad", tok, kind="s1_a1_k0", train_ids=[], k=0)
    flipped = [dict(r, pred=S.LABELS[(S.LABELS.index(r["pred"]) + 1) % 6]) if i == 0 else r for i, r in enumerate(ref)]
    write_rows(tmp_path / "bad" / "data" / "s1_k0_committed_FractureLE.jsonl", flipped)
    status = A.run_job(spec, loaders=_loaders(tok))
    assert status["state"] == "FAILED" and "k = 0" in status["error"]


def test_selftest_limits_updates_and_scored_rows(tmp_path, tok):
    spec, _ = _spec(tmp_path, tok, selftest={"max_updates": 2, "max_eval": 3})
    status = A.run_job(spec, loaders=_loaders(tok))
    assert status["state"] == "COMPLETED", status.get("traceback")
    assert len((tmp_path / "job" / "train_log.jsonl").read_text().splitlines()) == 2
    assert len((tmp_path / "job" / "scores" / "eval.jsonl").read_text().splitlines()) == 3
    assert json.loads((tmp_path / "job" / "status.json").read_text())["selftest"] is True


def test_k0_stop_reports_top1_top2_gap_of_the_committed_scores(tmp_path, tok):
    from peft import PeftModel
    spec, rows = _spec(tmp_path, tok, kind="s1_a1_k0", train_ids=[], k=0)
    ref_model = PeftModel.from_pretrained(tiny(len(tok)), spec["adapter_dir"]).eval()
    ref = S.score_rows(ref_model, tok, rows[20:30], device="cpu")
    flipped = [dict(r, pred=S.LABELS[(S.LABELS.index(r["pred"]) + 1) % 6]) if i == 0 else r for i, r in enumerate(ref)]
    write_rows(tmp_path / "data" / "s1_k0_committed_FractureLE.jsonl", flipped)
    status = A.run_job(spec, loaders=_loaders(tok))
    assert status["state"] == "FAILED"
    check = json.loads((tmp_path / "job" / "k0check.json").read_text())
    assert check["pred_mismatches"] == 1 and check["stop_rule"].startswith("labels only")
    m = check["mismatches"][0]
    top = sorted(flipped[0]["scores"], reverse=True)
    assert m["sample_id"] == ref[0]["sample_id"] and m["committed_pred"] == flipped[0]["pred"] and m["new_pred"] == ref[0]["pred"]
    assert m["committed_top1_minus_top2"] == pytest.approx(top[0] - top[1])
    assert "max_abs_score_diff" in check  # reported only
