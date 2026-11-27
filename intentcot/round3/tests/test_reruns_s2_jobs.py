"""RR-03 R-S2 (implementation_note.md section 3): sampling, counterfactual rows, flip statistics with the episode
bootstrap, and the dell jobs (constrained generation, counterfactual scoring). CPU, tiny random Qwen2, real Qwen
tokenizer, a stand-in for the constraint; synthetic data only."""
import json
import random

import numpy as np
import pytest
import torch

from intentcot.round3 import features as R
from intentcot.round3.llm import s2job as J
from intentcot.round3.llm import score as S
from intentcot.round3.llm import xrun as XR
from intentcot.round3.teststage import s2 as S2
from intentcot.round3.tests.test_llm import fake_rows, needs_tok, tiny, write_rows


# ---------------------------------------------------------------- desktop pure parts

def test_sample_ids_sorts_then_draws_with_a_fresh_rng():
    ids = ["b/2/0", "a/1/1", "a/1/0", "c/9/2"] + ["d/%d/0" % i for i in range(400)]
    got = S2.sample_ids(ids, 300)
    assert got == random.Random(20261031).sample(sorted(ids), 300)
    assert S2.sample_ids(list(reversed(ids)), 300) == got  # input order does not matter


def _arr(n=3, seed=0):
    rng = np.random.default_rng(seed)
    seq = rng.normal(size=(n, 16, len(R.CHANNELS))).round(2)
    seq[:, 0, :] = 0.0
    j = R.CHANNELS.index("ramp")
    seq[:, :, j] = rng.integers(0, 2, size=(n, 16))
    j = R.CHANNELS.index("interior")
    seq[:, :, j] = rng.integers(0, 2, size=(n, 16))
    return {"sample_id": np.array(["M/%d/0" % i for i in range(n)]), "seq": seq,
            "patch": rng.integers(0, 2, size=(n, 162)).astype(float), "never_seen": np.zeros(n, int)}


def test_counterfactual_rows_score_original_cf_and_control_per_correct_claim():
    arr = _arr()
    pos = {str(s): i for i, s in enumerate(arr["sample_id"])}
    prompt0 = S2.prompt_from_arrays(arr, 0)
    t = S2.table_from_prompt(prompt0)
    jd = R.CHANNELS.index("dh")
    good = {"channel": "dh", "frame": 4, "value": float(t[4, jd])}
    bad = {"channel": "fwd", "frame": 3, "value": 999.0}
    parsed = {"M/0/0": {"status": "ok", "claims": [good, bad]}, "M/1/0": {"status": "empty", "claims": []}}
    labels = {"M/0/0": "climb", "M/1/0": "climb"}
    rows, scope = S2.counterfactual_rows(parsed, {"M/0/0": prompt0, "M/1/0": S2.prompt_from_arrays(arr, 1)},
                                         arr, pos, labels)
    kinds = [(r["sample_id"], r["variant"], r.get("claim")) for r in rows]
    assert ("M/0/0", "orig", None) in kinds and ("M/1/0", "orig", None) in kinds
    assert ("M/0/0", "cf", 0) in kinds and ("M/0/0", "ctl", 0) in kinds
    assert not any(k[2] == 1 for k in kinds)  # the wrong claim is out of scope
    cf = next(r for r in rows if r["variant"] == "cf")
    ctl = next(r for r in rows if r["variant"] == "ctl")
    assert cf["prompt"] == S2.prompt_from_arrays(arr, 0, seq=S2.edit_seq(arr["seq"][0], good))
    assert ctl["control_channel"] not in ("dh", "fwd")
    assert ctl["prompt"] == S2.prompt_from_arrays(arr, 0, seq=S2.edit_seq(arr["seq"][0], good, channel=ctl["control_channel"]))
    assert scope == [("M/0/0", 0, ctl["control_channel"])]
    assert len({r["row_id"] for r in rows}) == len(rows)


def test_flip_rates_and_paired_episode_bootstrap():
    claims = [{"map": "A", "episode": ("A", 1), "cf_flip": 1, "ctl_flip": 0},
              {"map": "A", "episode": ("A", 1), "cf_flip": 0, "ctl_flip": 0},
              {"map": "A", "episode": ("A", 2), "cf_flip": 1, "ctl_flip": 1},
              {"map": "B", "episode": ("B", 7), "cf_flip": 0, "ctl_flip": 0}]
    episodes = [("A", 1), ("A", 2), ("A", 3), ("B", 7), ("B", 8)]  # episodes without claims stay in the resampling
    st = S2.flip_stats(claims, episodes, B=200)
    assert st["n_claims"] == 4 and st["cf_flip_rate"] == 0.5 and st["ctl_flip_rate"] == 0.25
    assert st["difference"] == 0.25 and len(st["ci"]) == 2 and st["ci"][0] <= 0.25 <= st["ci"][1]
    again = S2.flip_stats(claims, episodes, B=200)
    assert again["ci"] == st["ci"]  # default_rng(20261031) each call


# ---------------------------------------------------------------- dell jobs



@pytest.fixture(scope="module")
def tok():
    from intentcot.round3.tests.test_llm import SNAPSHOT
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(SNAPSHOT), local_files_only=True)


def _forced(tok, text):
    """Stand-in constraint: force the given text, then end of sequence."""
    ids = tok(text, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]

    def make():
        state = {"start": None}

        def fn(batch_id, sent):
            if state["start"] is None:
                state["start"] = sent.shape[-1]
            k = sent.shape[-1] - state["start"]
            return [ids[k]] if k < len(ids) else [tok.eos_token_id]
        return fn
    return make


def _gen_spec(tmp_path, n=6, **kw):
    rows = [{"sample_id": "validation/%d/0" % i, "message": "table %d\n" % i + S2.request("climb")} for i in range(n)]
    write_rows(tmp_path / "data" / "s2_inputs_validation.jsonl", rows)
    spec = {"job_id": "S2_gen_validation", "kind": "s2_gen", "group": "validation", "data_dir": str(tmp_path / "data"),
            "out_dir": str(tmp_path / "job"), "device": "cpu", "model_dir": "unused", "vendor_dir": "unused"}
    spec.update(kw)
    return spec


@needs_tok
def test_gen_job_writes_one_output_per_row(tmp_path, tok):
    text = '[{"channel": "dh", "frame": 2, "value": 0.5}]'
    loaders = {"tokenizer": lambda d: tok, "model": lambda d: tiny(len(tok), dtype=torch.float32),
               "constraint": lambda tokenizer: _forced(tok, text)}
    status = J.run_job(_gen_spec(tmp_path), loaders=loaders)
    assert status["state"] == "COMPLETED", status.get("traceback")
    out = [json.loads(l) for l in (tmp_path / "job" / "outputs.jsonl").read_text().splitlines()]
    assert [o["sample_id"] for o in out] == ["validation/%d/0" % i for i in range(6)]
    assert all(o["text"] == text and o["ended_with_eos"] and o["n_tokens"] > 0 for o in out)
    cfg = json.loads((tmp_path / "job" / "config.json").read_text())
    assert cfg["decoding"]["do_sample"] is False and cfg["decoding"]["repetition_penalty"] == 1.0
    assert cfg["decoding"]["max_new_tokens"] == 256 and cfg["schema"] == S2.SCHEMA


@needs_tok
def test_gen_selftest_takes_the_first_five_and_fails_on_invalid_output(tmp_path, tok):
    ok = {"tokenizer": lambda d: tok, "model": lambda d: tiny(len(tok), dtype=torch.float32),
          "constraint": lambda tokenizer: _forced(tok, "[]")}
    status = J.run_job(_gen_spec(tmp_path / "a", selftest={"n": 5}), loaders=ok)
    assert status["state"] == "COMPLETED", status.get("traceback")
    assert len((tmp_path / "a" / "job" / "outputs.jsonl").read_text().splitlines()) == 5
    assert json.loads((tmp_path / "a" / "job" / "selftest.json").read_text())["all_valid"] is True
    bad = dict(ok, constraint=lambda tokenizer: _forced(tok, '[{"channel": "dh"'))
    status = J.run_job(_gen_spec(tmp_path / "b", selftest={"n": 5}), loaders=bad)
    assert status["state"] == "FAILED" and "self-test" in status["error"]


@needs_tok
def test_score_job_checks_original_predictions_against_committed(tmp_path, tok):
    from intentcot.round3.tests.test_reruns_s1_a1 import _adapter
    from peft import PeftModel
    adapter, sha = _adapter(tmp_path, tok)
    base = fake_rows(4, seed=5)
    rows = []
    for r in base:
        rows.append({"row_id": r["sample_id"] + "|orig", "sample_id": r["sample_id"], "variant": "orig",
                     "label": r["label"], "prompt": r["prompt"]})
        rows.append({"row_id": r["sample_id"] + "|cf|0", "sample_id": r["sample_id"], "variant": "cf", "claim": 0,
                     "label": r["label"], "prompt": r["prompt"] + " x"})
    write_rows(tmp_path / "data" / "s2_cf_validation.jsonl", rows)
    ref = S.score_rows(PeftModel.from_pretrained(tiny(len(tok)), str(adapter)).eval(), tok, base, device="cpu")
    write_rows(tmp_path / "data" / "s2_committed_validation.jsonl", [{"sample_id": r["sample_id"], "pred": r["pred"]} for r in ref])
    spec = {"job_id": "S2_score_validation", "kind": "s2_score", "group": "validation", "data_dir": str(tmp_path / "data"),
            "out_dir": str(tmp_path / "job"), "device": "cpu", "model_dir": "unused", "adapter_dir": str(adapter),
            "adapter_sha256": sha}
    loaders = {"tokenizer": lambda d: tok, "model": lambda d: tiny(len(tok))}
    status = J.run_job(spec, loaders=loaders)
    assert status["state"] == "COMPLETED", status.get("traceback")
    out = [json.loads(l) for l in (tmp_path / "job" / "scores.jsonl").read_text().splitlines()]
    assert [o["row_id"] for o in out] == [r["row_id"] for r in rows] and all(len(o["scores"]) == 6 for o in out)
    check = json.loads((tmp_path / "job" / "origcheck.json").read_text())
    assert check["n"] == 4 and check["pred_mismatches"] == 0 and check["limit"] == 2


def test_job_kinds_are_registered():
    assert XR.module_for("s2_gen") == XR.module_for("s2_score") == "intentcot.round3.llm.s2job"


def test_vendor_versions_are_the_registered_ones():
    assert J.VENDOR == {"lm-format-enforcer": "0.11.3", "interegular": "0.3.3", "pydantic": "2.14.2",
                        "pydantic-core": "2.50.2", "annotated-types": "0.8.0", "typing-inspection": "0.4.5"}
