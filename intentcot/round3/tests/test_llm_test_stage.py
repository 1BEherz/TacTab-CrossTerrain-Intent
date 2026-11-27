"""R3-05 LLM test stage: package-2 job (selected adapter, SHA check, reproduction check), A7-cal, plan."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from intentcot.round3 import features as R
from intentcot.round3.llm import calibration as CAL
from intentcot.round3.llm import data as D
from intentcot.round3.llm import score as S
from intentcot.round3.tests.test_llm import fake_rows, needs_tok, tiny, write_rows


@pytest.fixture(scope="module")
def tok():
    from intentcot.round3.tests.test_llm import SNAPSHOT
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(SNAPSHOT), local_files_only=True)


def test_content_free_prompts_keep_definitions_and_question():
    rows = CAL.content_free_prompts()
    assert [r["sample_id"] for r in rows] == ["cf_na", "cf_empty", "cf_mask"]
    for r, (_, text) in zip(rows, CAL.CONTENT_FREE):
        lines = r["prompt_definitions"].split("\n")
        assert lines[0] == "A red tank was observed for 16 frames (about 0.71 s apart)."
        assert lines[1] == text and lines[2] == "Definitions:"
        assert lines[-1].startswith("Which terrain function")
        assert all(("- %s: " % lab) in r["prompt_definitions"] for lab in R.LABELS)


def test_content_free_prompt_matches_real_prompt_outside_the_observation_block():
    f = {"T": 16, "never_seen": 1, "seq": np.zeros((16, 10)), "patch": np.zeros(162), "channels": R.CHANNELS}
    real = R.prompt_text(f, definitions=True).split("\n")
    cf = CAL.content_free_prompts()[0]["prompt_definitions"].split("\n")
    assert real[0] == cf[0] and real[2:] == cf[2:]


def test_calibration_removes_a_constant_label_bias():
    bias = np.array([0.0, 0.0, 3.0, 0.0, 0.0, 0.0])
    q = CAL.prior([bias, bias + 0.0, bias])
    rows = [{"sample_id": "a", "scores": list(bias + np.eye(6)[0] * 1.0)},
            {"sample_id": "b", "scores": list(bias + np.eye(6)[4] * 1.0)}]
    out = CAL.calibrate(rows, q)
    assert [r["pred"] for r in out] == ["gain_height", "hold_choke"]
    assert np.isclose(q.sum(), 1.0)


def _adapter(tmp_path, tok):
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(7)
    model = get_peft_model(tiny(len(tok)), LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"],
                                                      task_type="CAUSAL_LM"))
    for n, p in model.named_parameters():
        if "lora_B" in n:
            torch.nn.init.normal_(p, std=0.5)
    d = tmp_path / "adapter"
    model.save_pretrained(str(d))
    shas = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in d.iterdir() if f.is_file()}
    return d, shas, model


def _data(tmp_path, tok, model, n_test=5):
    data = tmp_path / "data"
    test = fake_rows(n_test, seed=3, definitions=True)
    write_rows(data / "test_full_T16_prompts.jsonl", test)
    for sh in ("SH1", "SH2", "SH3"):
        write_rows(data / ("shift_%s_full_T16_prompts.jsonl" % sh), fake_rows(2, seed=4, definitions=True))
    val = fake_rows(4, seed=5, definitions=True)
    write_rows(data / "valcheck_primary_prompts.jsonl", val)
    stored = S.score_rows(model.eval(), tok, val, device="cpu")
    write_rows(data / "valcheck_A1_primary_s0_scores.jsonl", stored)
    write_rows(data / "cf_prompts.jsonl", CAL.content_free_prompts())
    return data


def _spec(tmp_path, data, kind, adapter=None, shas=None):
    return {"job_id": "A1_primary_s0", "kind": kind, "condition": "primary", "seed": 0,
            "adapter_dir": str(adapter) if adapter else None, "adapter_sha256": shas, "model_dir": "unused",
            "data_dir": str(data), "out_dir": str(tmp_path / ("out_" + kind)), "device": "cpu"}


def _loaders(tok):
    return {"tokenizer": lambda d: tok, "model": lambda d: tiny(len(tok))}


@needs_tok
def test_a1_test_job_scores_test_and_shift_and_reproduces_validation(tmp_path, tok):
    from intentcot.round3.llm import testjob as TJ
    adapter, shas, model = _adapter(tmp_path, tok)
    data = _data(tmp_path, tok, model)
    spec = _spec(tmp_path, data, "a1_test", adapter, shas)
    status = TJ.run_job(spec, loaders=_loaders(tok))
    assert status["state"] == "COMPLETED", status.get("error")
    out = Path(spec["out_dir"])
    rows = [json.loads(l) for l in (out / "scores/test.jsonl").read_text().splitlines()]
    assert len(rows) == 5 and all(len(r["scores"]) == 6 for r in rows)
    for sh in ("SH1", "SH2", "SH3"):
        assert (out / "scores" / ("shift_%s.jsonl" % sh)).is_file()
    check = json.loads((out / "valcheck.json").read_text())
    assert check["n"] == 4 and check["pred_mismatches"] == 0 and check["max_abs_score_diff"] < 1e-3


@needs_tok
def test_a1_test_job_refuses_changed_adapter(tmp_path, tok):
    from intentcot.round3.llm import testjob as TJ
    adapter, shas, model = _adapter(tmp_path, tok)
    data = _data(tmp_path, tok, model)
    bad = dict(shas, **{"adapter_model.safetensors": "0" * 64})
    status = TJ.run_job(_spec(tmp_path, data, "a1_test", adapter, bad), loaders=_loaders(tok))
    assert status["state"] == "FAILED" and "SHA" in status["error"]


@needs_tok
def test_a1_test_job_fails_when_validation_is_not_reproduced(tmp_path, tok):
    from intentcot.round3.llm import testjob as TJ
    adapter, shas, model = _adapter(tmp_path, tok)
    data = _data(tmp_path, tok, model)
    rows = [json.loads(l) for l in (data / "valcheck_A1_primary_s0_scores.jsonl").read_text().splitlines()]
    for r in rows:
        r["pred"] = D.LABELS[(D.LABELS.index(r["pred"]) + 1) % 6]
        r["scores"] = [s + 5.0 for s in r["scores"]]
    write_rows(data / "valcheck_A1_primary_s0_scores.jsonl", rows)
    status = TJ.run_job(_spec(tmp_path, data, "a1_test", adapter, shas), loaders=_loaders(tok))
    assert status["state"] == "FAILED" and "validation" in status["error"]


@needs_tok
def test_a7_test_job_scores_definitions_shift_and_content_free(tmp_path, tok):
    from intentcot.round3.llm import testjob as TJ
    data = tmp_path / "data"
    base = tiny(len(tok)).eval()
    write_rows(data / "test_full_T16_prompts.jsonl", fake_rows(3, seed=3, definitions=True))
    for sh in ("SH1", "SH2", "SH3"):
        write_rows(data / ("shift_%s_full_T16_prompts.jsonl" % sh), fake_rows(2, seed=4, definitions=True))
    val = fake_rows(3, seed=5, definitions=True)
    write_rows(data / "valcheck_primary_prompts.jsonl", val)
    write_rows(data / "valcheck_A7_primary_scores.jsonl", S.score_rows(base, tok, val, field="prompt_definitions", device="cpu"))
    write_rows(data / "cf_prompts.jsonl", CAL.content_free_prompts())
    spec = _spec(tmp_path, data, "a7_test")
    spec.update(job_id="A7_primary", seed=None)
    status = TJ.run_job(spec, loaders=_loaders(tok))
    assert status["state"] == "COMPLETED", status.get("error")
    out = Path(spec["out_dir"])
    cf = [json.loads(l) for l in (out / "scores/cf.jsonl").read_text().splitlines()]
    assert [r["sample_id"] for r in cf] == ["cf_na", "cf_empty", "cf_mask"] and all(len(r["scores"]) == 6 for r in cf)
    assert json.loads((out / "config.json").read_text())["prompt_field"] == "prompt_definitions"


def test_plan_covers_selected_runs_and_a7():
    from intentcot.round3.llm import testrun as TR
    sel = json.loads((Path(__file__).resolve().parents[3] / "runs/round3/selection/selection_v1.json").read_text(encoding="utf-8"))
    adapters = TR.adapters_from_selection(sel)
    assert len(adapters) == 9
    a = adapters["A1_primary_s0"]
    assert a["epoch"] == sel["runs"]["A1"]["primary"]["0"]["selected_epoch"]
    assert a["adapter_dir"].endswith("/jobs/A1_primary_s0/train/epoch_%d/adapter" % a["epoch"])
    assert set(a["adapter_sha256"]) == {"adapter_config.json", "adapter_model.safetensors"}
    jobs = TR.plan_jobs(adapters, {"primary": 1700, "S5": 1340, "S4": 910}, n_test=3537, n_shift=3963)
    ids = [j["job_id"] for j in jobs]
    assert sorted(ids) == sorted(list(adapters) + ["A7_primary"])
    assert ids[0] == "A7_primary"


def test_package2_ships_no_train_prompts_and_matches_the_plan(tmp_path):
    from intentcot.round3 import closed
    from intentcot.round3.llm import package2 as P2
    from intentcot.round3.llm import run as RUN
    from intentcot.round3.teststage import gate as G
    if not (P2.FEAT / "test_full_T16_prompts.jsonl").is_file():
        pytest.skip("test features not built")
    with closed.enforcing(G.TEST_GUARD):
        pkg = P2.build(tmp_path / "pkg2")
    names = {p.relative_to(pkg).as_posix() for p in pkg.rglob("*") if p.is_file()}
    assert not any(n.startswith("data/train") for n in names)
    assert {"data/test_full_T16_prompts.jsonl.xz", "data/cf_prompts.jsonl", "plan.json", "start2.sh",
            "model_expected.sha256", "MANIFEST.sha256"} <= names
    assert RUN.verify_manifest(pkg, pkg / "MANIFEST.sha256") == []
    plan = json.loads((pkg / "plan.json").read_text())
    assert plan["expected"] == {"test": 3537, "shift": 3963} and len(plan["adapters"]) == 9
    for job in plan["adapters"]:
        rows = (pkg / "data" / ("valcheck_%s_scores.jsonl" % job)).read_text().splitlines()
        assert len(rows) == 48
    assert b"\r\n" not in (pkg / "start2.sh").read_bytes()
