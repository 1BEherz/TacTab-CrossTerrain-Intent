"""R3-03 LLM code: data, label scoring, one job, scheduler (CPU, tiny random Qwen2, real Qwen tokenizer)."""
import hashlib
import json
import lzma
import tarfile
from pathlib import Path

import numpy as np
import pytest
import torch

from intentcot.round3 import closed as C
from intentcot.round3 import features as R
from intentcot.round3.llm import data as D
from intentcot.round3.llm import job as J
from intentcot.round3.llm import run as RUN
from intentcot.round3.llm import score as S

SNAPSHOT = Path("C:/Users/user/.cache/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/"
                "a09a35458c702b33eeacc393d103063234e8bc28")
needs_tok = pytest.mark.skipif(not SNAPSHOT.is_dir(), reason="desktop tokenizer snapshot required")


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(SNAPSHOT), local_files_only=True)


def tiny(vocab, dtype=torch.bfloat16, seed=1234):
    from transformers import Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(seed)
    config = Qwen2Config(vocab_size=vocab, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                         num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=512,
                         attn_implementation="sdpa", tie_word_embeddings=False)
    return Qwen2ForCausalLM(config).to(dtype)


def write_rows(path, rows, xz=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(r) + "\n" for r in rows).encode("utf-8")
    path.write_bytes(lzma.compress(text) if xz else text)
    return path


def fake_rows(n, seed=0, definitions=False):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        row = {"sample_id": "M/%d/%d" % (seed, i), "label": D.LABELS[int(rng.integers(6))],
               "prompt": "frame %d fwd %.1f lat %.1f" % (i, rng.normal(), rng.normal())}
        if definitions:
            row["prompt_definitions"] = row["prompt"] + " (definitions)"
        rows.append(row)
    return rows


# ---------------------------------------------------------------- data

def test_labels_and_conditions_match_the_preregistration():
    assert D.LABELS == tuple(R.LABELS)
    assert D.CONDITIONS == {"primary": ("full", 16), "S5": ("full", 8), "S4": ("natural", 16)}
    assert D.SEEDS == (0, 1, 2)


def test_prompt_file_picks_one_existing_file_and_refuses_test(tmp_path):
    write_rows(tmp_path / "train_full_T16_prompts.jsonl.xz", fake_rows(2), xz=True)
    assert D.prompt_file(tmp_path, "train", "primary").name == "train_full_T16_prompts.jsonl.xz"
    write_rows(tmp_path / "train_full_T16_prompts.jsonl", fake_rows(2))
    with pytest.raises(FileExistsError):
        D.prompt_file(tmp_path, "train", "primary")
    with pytest.raises(FileNotFoundError):
        D.prompt_file(tmp_path, "validation", "S4")
    with pytest.raises(ValueError):
        D.prompt_file(tmp_path, "test", "primary")


def test_load_rows_plain_and_xz_identical(tmp_path):
    rows = fake_rows(5, definitions=True)
    a = D.load_rows(write_rows(tmp_path / "a" / "validation_full_T16_prompts.jsonl", rows))
    b = D.load_rows(write_rows(tmp_path / "b" / "validation_full_T16_prompts.jsonl.xz", rows, xz=True))
    assert a == b == rows


@pytest.mark.parametrize("bad", ["label", "duplicate", "missing"])
def test_load_rows_rejects_bad_rows(tmp_path, bad):
    rows = fake_rows(3)
    if bad == "label":
        rows[1]["label"] = "advance"
    elif bad == "duplicate":
        rows[2]["sample_id"] = rows[0]["sample_id"]
    else:
        del rows[0]["prompt"]
    with pytest.raises(ValueError):
        D.load_rows(write_rows(tmp_path / "train_full_T16_prompts.jsonl", rows))


def test_load_rows_refuses_closed_and_test_files(tmp_path):
    root = tmp_path / "repo"
    guard = C.Guard(root)
    closed = write_rows(root / "data/intent/round3_features_v1/test_full_T16_prompts.jsonl", fake_rows(2))
    with pytest.raises(C.ClosedDataError):
        D.load_rows(closed, guard=guard)
    with pytest.raises(ValueError):
        D.load_rows(write_rows(tmp_path / "elsewhere" / "test_full_T16_prompts.jsonl", fake_rows(2)), guard=guard)


@needs_tok
def test_encode_train_masks_exactly_label_and_end_of_turn(tok):
    ex = D.encode_train(tok, "a red tank", "open_flank")
    prefix = tok.apply_chat_template(D.messages("a red tank"), tokenize=True, add_generation_prompt=True)
    assert ex["input_ids"][:len(prefix)] == list(prefix)
    assert ex["labels"][:len(prefix)] == [-100] * len(prefix)
    target = [t for t in ex["labels"] if t != -100]
    assert tok.decode(target) == "open_flank<|im_end|>\n"
    with pytest.raises(D.TruncationError):
        D.encode_train(tok, "a red tank " * 50, "open_flank", max_seq_len=40)


# ---------------------------------------------------------------- scoring

@needs_tok
def test_continuation_is_label_plus_end_of_turn(tok):
    prefix = tok.apply_chat_template(D.messages("p"), tokenize=True, add_generation_prompt=True)
    for label in D.LABELS:
        p, cont = S.continuation_ids(tok, "p", label)
        assert p == list(prefix)
        assert tok.decode(cont) == label + "<|im_end|>"


def naive_scores(model, tok, prompt):
    out = []
    for label in D.LABELS:
        prefix, cont = S.continuation_ids(tok, prompt, label)
        ids = torch.tensor([prefix + cont])
        with torch.no_grad():
            logp = torch.log_softmax(model(input_ids=ids).logits.float(), dim=-1)[0]
        out.append(sum(float(logp[len(prefix) - 1 + j, t]) for j, t in enumerate(cont)))
    return out


@needs_tok
def test_cached_batched_scores_equal_full_sequence_scores(tok):
    model = tiny(len(tok), dtype=torch.float32).eval()
    for prompt in ("short prompt", "a much longer prompt with frames 1 2 3 and terrain # # 0 1"):
        fast = S.score_prompt(model, tok, prompt, device="cpu", autocast=False)
        assert len(fast) == 6
        assert np.allclose(fast, naive_scores(model, tok, prompt), atol=1e-4)


@needs_tok
def test_score_rows_records_six_scores_and_argmax(tok):
    model = tiny(len(tok), dtype=torch.float32).eval()
    rows = fake_rows(4)
    out = S.score_rows(model, tok, rows, device="cpu", autocast=False)
    assert [o["sample_id"] for o in out] == [r["sample_id"] for r in rows]
    for o, r in zip(out, rows):
        assert o["label"] == r["label"] and len(o["scores"]) == 6 and all(np.isfinite(o["scores"]))
        assert o["pred"] == D.LABELS[int(np.argmax(o["scores"]))]


def test_macro_f1_matches_the_project_metric():
    from intentcot.common.metrics import classification_metrics
    rng = np.random.default_rng(3)
    truth = rng.integers(0, 6, 200)
    pred = np.where(rng.random(200) < 0.6, truth, rng.integers(0, 5, 200))  # class 5 rarely predicted
    ours = S.macro_f1([D.LABELS[i] for i in truth], [D.LABELS[i] for i in pred])
    assert ours == pytest.approx(classification_metrics(truth.tolist(), pred.tolist())["macro_f1"])


# ---------------------------------------------------------------- one job

def _loaders(tok):
    return {"tokenizer": lambda model_dir: tok, "model": lambda model_dir: tiny(len(tok))}


def _spec(tmp_path, kind, epochs=2):
    data = tmp_path / "data"
    write_rows(data / "train_full_T16_prompts.jsonl", fake_rows(6, seed=1))
    write_rows(data / "validation_full_T16_prompts.jsonl", fake_rows(5, seed=2, definitions=True))
    return {"job_id": "%s_primary_s0" % kind, "kind": kind, "condition": "primary", "seed": 0,
            "model_dir": "unused", "data_dir": str(data), "out_dir": str(tmp_path / "out"),
            "device": "cpu", "epochs": epochs, "max_train": None, "max_val": None}


@needs_tok
def test_train_score_job_end_to_end_and_adapter_reload(tmp_path, tok):
    spec = _spec(tmp_path, "train_score")
    result = J.run_job(spec, loaders=_loaders(tok))
    out = Path(spec["out_dir"])
    status = json.loads((out / "status.json").read_text(encoding="utf-8"))
    assert result["state"] == status["state"] == "COMPLETED"
    cfg = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert (cfg["lora_rank"], cfg["lora_alpha"], cfg["learning_rate"], cfg["gradient_accumulation_steps"]) == (16, 32, 1e-4, 16)
    assert cfg["max_seq_len"] == 1920 and cfg["n_train"] == 6
    metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert sorted(metrics["validation_macro_f1"]) == ["1", "2"]
    for epoch in (1, 2):
        assert (out / "train" / ("epoch_%d" % epoch) / "adapter" / "adapter_model.safetensors").is_file()
        rows = [json.loads(l) for l in (out / "scores" / ("epoch_%d.jsonl" % epoch)).read_text(encoding="utf-8").splitlines()]
        assert len(rows) == 5 and all(len(r["scores"]) == 6 for r in rows)
    timing = json.loads((out / "timing.json").read_text(encoding="utf-8"))
    assert timing["train_tokens"] > 0 and timing["score_tokens"] > 0
    # a fresh base plus the saved epoch-2 adapter reproduces the stored scores
    from peft import PeftModel
    model = PeftModel.from_pretrained(tiny(len(tok)), str(out / "train/epoch_2/adapter")).eval()
    again = S.score_rows(model, tok, D.load_rows(Path(spec["data_dir"]) / "validation_full_T16_prompts.jsonl"), device="cpu")
    stored = [json.loads(l) for l in (out / "scores/epoch_2.jsonl").read_text(encoding="utf-8").splitlines()]
    assert np.allclose([a["scores"] for a in again], [s["scores"] for s in stored], atol=1e-3)


@needs_tok
def test_zero_shot_job_uses_definitions_and_trains_nothing(tmp_path, tok):
    spec = _spec(tmp_path, "zero_shot")
    assert J.run_job(spec, loaders=_loaders(tok))["state"] == "COMPLETED"
    out = Path(spec["out_dir"])
    assert (out / "scores" / "zero_shot.jsonl").is_file() and not (out / "train").exists()
    assert json.loads((out / "config.json").read_text(encoding="utf-8"))["prompt_field"] == "prompt_definitions"


@needs_tok
def test_failed_job_keeps_a_failed_status_with_the_error(tmp_path, tok):
    spec = _spec(tmp_path, "zero_shot")
    write_rows(Path(spec["data_dir"]) / "validation_full_T16_prompts.jsonl", fake_rows(3))  # no definitions
    result = J.run_job(spec, loaders=_loaders(tok))
    status = json.loads((Path(spec["out_dir"]) / "status.json").read_text(encoding="utf-8"))
    assert result["state"] == status["state"] == "FAILED" and "prompt_definitions" in status["error"]


# ---------------------------------------------------------------- scheduler

@pytest.mark.parametrize("text", ["3", "0,3", "4", "", "0,0", "a"])
def test_parse_gpus_refuses_gpu3_and_anything_else(text):
    with pytest.raises(ValueError):
        RUN.parse_gpus(text)


def test_parse_gpus_accepts_subsets_of_0_1_2():
    assert RUN.parse_gpus("0,1,2") == (0, 1, 2)
    assert RUN.parse_gpus("2") == (2,)


def test_plan_jobs_covers_the_preregistered_runs_longest_first():
    jobs = RUN.plan_jobs({"primary": 11823, "S5": 11823, "S4": 11823}, {"primary": 1111, "S5": 785, "S4": 555})
    train = [j for j in jobs if j["kind"] == "train_score"]
    assert sorted((j["condition"], j["seed"]) for j in train) == sorted((c, s) for c in D.CONDITIONS for s in D.SEEDS)
    assert [j["kind"] for j in jobs].count("zero_shot") == 1
    assert len({j["job_id"] for j in jobs}) == 10
    costs = [j["cost"] for j in jobs]
    assert costs == sorted(costs, reverse=True) and jobs[0]["condition"] == "primary"


def test_estimate_makespan_is_greedy_longest_first():
    assert RUN.estimate_makespan([5, 5, 5, 3, 3, 3, 2, 2, 2], 3) == 10
    assert RUN.estimate_makespan([4, 3, 3, 2], 2) == 6


def test_manifest_detects_changed_missing_and_extra_files(tmp_path):
    (tmp_path / "a.txt").write_text("a", encoding="utf-8")
    (tmp_path / "d").mkdir()
    (tmp_path / "d" / "b.txt").write_text("b", encoding="utf-8")
    RUN.write_manifest(tmp_path, tmp_path / "MANIFEST.sha256")
    assert RUN.verify_manifest(tmp_path, tmp_path / "MANIFEST.sha256") == []
    (tmp_path / "a.txt").write_text("changed", encoding="utf-8")
    (tmp_path / "d" / "b.txt").unlink()
    (tmp_path / "extra.txt").write_text("x", encoding="utf-8")
    problems = " ".join(RUN.verify_manifest(tmp_path, tmp_path / "MANIFEST.sha256"))
    assert "mismatch a.txt" in problems and "missing d/b.txt" in problems and "extra extra.txt" in problems


def test_check_gpus_requires_expected_uuids_and_idle_cards():
    uuids = RUN.EXPECTED_UUIDS
    gpu_csv = "\n".join("%d, %s, 1" % (i, uuids[i]) for i in (0, 1, 2)) + "\n3, GPU-36e470b0-cf2a-c3da-8128-55ce672be5ec, 1\n"
    assert RUN.check_gpus((0, 1, 2), gpu_csv, "") == []
    assert RUN.check_gpus((0, 1), gpu_csv, "%s, 123\n" % uuids[2]) == []  # busy card not requested
    assert any("busy" in p for p in RUN.check_gpus((0, 1, 2), gpu_csv, "%s, 123\n" % uuids[1]))
    wrong = gpu_csv.replace(uuids[0], "GPU-0000")
    assert any("uuid" in p for p in RUN.check_gpus((0,), wrong, ""))


class FakeHandle:
    def __init__(self, code, polls):
        self.code, self.polls = code, polls

    def poll(self):
        self.polls -= 1
        return self.code if self.polls <= 0 else None


def _jobs(n):
    return [{"job_id": "j%d" % i, "kind": "train_score", "condition": "primary", "seed": i, "cost": n - i} for i in range(n)]


def test_scheduler_runs_everything_on_allowed_gpus(tmp_path):
    launched = []

    def launch(job, gpu):
        launched.append((job["job_id"], gpu))
        return FakeHandle(0, 2)

    state = RUN.Scheduler(_jobs(5), (0, 1, 2), launch, tmp_path, poll_seconds=0).run()
    assert state == "COMPLETED" and len(launched) == 5 and {g for _, g in launched} <= {0, 1, 2}
    assert json.loads((tmp_path / "run_status.json").read_text(encoding="utf-8"))["state"] == "COMPLETED"


def test_scheduler_stops_dispatching_after_a_failure_but_lets_running_jobs_finish(tmp_path):
    launched, handles = [], {}

    def launch(job, gpu):
        launched.append(job["job_id"])
        handles[job["job_id"]] = FakeHandle(1 if job["job_id"] == "j0" else 0, 1 if job["job_id"] == "j0" else 4)
        return handles[job["job_id"]]

    state = RUN.Scheduler(_jobs(6), (0, 1, 2), launch, tmp_path, poll_seconds=0).run()
    assert state == "FAILED"
    assert launched == ["j0", "j1", "j2"]
    assert handles["j1"].polls <= 0 and handles["j2"].polls <= 0
    status = json.loads((tmp_path / "run_status.json").read_text(encoding="utf-8"))
    assert status["failed"] == ["j0"] and status["not_started"] == ["j3", "j4", "j5"]


def test_scheduler_resume_skips_completed_jobs(tmp_path):
    (tmp_path / "jobs" / "j1").mkdir(parents=True)
    (tmp_path / "jobs" / "j1" / "status.json").write_text(json.dumps({"state": "COMPLETED"}), encoding="utf-8")
    launched = []
    RUN.Scheduler(_jobs(3), (0,), lambda job, gpu: launched.append(job["job_id"]) or FakeHandle(0, 1),
                  tmp_path, poll_seconds=0, resume=True).run()
    assert launched == ["j0", "j2"]


def test_make_tar_leaves_adapters_out_and_lists_sha(tmp_path):
    out = tmp_path / "out"
    epoch = out / "jobs" / "j0" / "train" / "epoch_1"
    (epoch / "adapter").mkdir(parents=True)
    (epoch / "adapter" / "adapter_model.safetensors").write_bytes(b"weights")
    (epoch / "adapter" / "adapter_config.json").write_text("{}", encoding="utf-8")
    (epoch / "resume_state.pt").write_bytes(b"state")
    (epoch / "manifest.json").write_text("{}", encoding="utf-8")
    (out / "jobs" / "j0" / "scores").mkdir()
    (out / "jobs" / "j0" / "scores" / "epoch_1.jsonl").write_text("{}\n", encoding="utf-8")
    tar_path, sha = RUN.make_tar(out)
    assert sha == hashlib.sha256(tar_path.read_bytes()).hexdigest()
    assert Path(str(tar_path) + ".sha256").read_text(encoding="utf-8").split()[0] == sha
    with tarfile.open(tar_path) as tf:
        names = tf.getnames()
        listing = tf.extractfile([n for n in names if n.endswith("FILES.sha256")][0]).read().decode()
    assert not any(n.endswith(("adapter_model.safetensors", "resume_state.pt")) for n in names)
    assert any(n.endswith("scores/epoch_1.jsonl") for n in names) and any(n.endswith("adapter_config.json") for n in names)
    assert "scores/epoch_1.jsonl" in listing and "adapter_model.safetensors" not in listing
