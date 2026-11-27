"""One R3-03 job on one GPU (amendment A2).

train_score: train one A1 run (condition, seed) with the Round 2.1 trainer and the preregistered
hyperparameters, save the adapter at each epoch end, then score the validation prompts with each
epoch's saved adapter (feature_spec_v1 section 5 label scoring). zero_shot: score the validation
prompts with definitions (A7) on the base model. Everything goes into the job directory; the job
directory must be new. Usage: python -m intentcot.round3.llm.job --spec <job dir>/spec.json
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

import torch

from intentcot.round2_1.train import trainer as T21
from intentcot.round3 import closed
from intentcot.round3.llm import data as D
from intentcot.round3.llm import score as S

BASE = "Qwen/Qwen2.5-7B-Instruct@a09a35458c702b33eeacc393d103063234e8bc28"
DECISION = "label scoring: label string + <|im_end|>, summed token log-probability given the chat-templated prompt"


def _now():
    return datetime.now(timezone.utc).isoformat()


def _write_json(path, value, exclusive=False):
    with Path(path).open("x" if exclusive else "w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=1)
        stream.write("\n")


def _write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")


def train_config(condition, seed, train_file, n_train, epochs=3, base_model=BASE):
    updates_per_epoch = math.ceil(n_train / T21.ACCUMULATION)
    total = epochs * updates_per_epoch
    return {"round": 3, "arm": "A1_llm_nocot", "condition": condition, "seed": int(seed),
            "train_file": str(train_file), "n_train": int(n_train), "base_model": base_model,
            "base_dtype": "bfloat16", "base_frozen": True, "autocast_dtype": "bfloat16",
            "lora_rank": 16, "lora_alpha": 32, "lora_dropout": 0.05, "lora_target_modules": list(T21.TARGET_MODULES),
            "lora_bias": "none", "lora_param_dtype": "float32", "lora_init_seed": int(seed),
            "optimizer": "torch.optim.AdamW",
            "optimizer_kwargs": {"lr": 1e-4, "betas": [0.9, 0.999], "eps": 1e-8, "weight_decay": 0.01},
            "learning_rate": 1e-4, "schedule": "cosine", "warmup_ratio": 0.03,
            "warmup_updates": math.ceil(0.03 * total), "total_updates": total,
            "micro_batch_size": 1, "gradient_accumulation_steps": T21.ACCUMULATION, "effective_batch": 16,
            "epochs": int(epochs), "updates_per_epoch": updates_per_epoch,
            "update_gradient_divisor": "actual samples in that update",
            "sample_loss": "mean over assistant-suffix tokens",
            "order": "numpy default_rng(seed*1000+epoch).permutation(n_train)",
            "gradient_checkpointing": True, "use_reentrant": False, "use_cache": False, "attention": "sdpa",
            "assistant_only_loss": True, "target": "label string", "max_seq_len": D.MAX_SEQ_LEN,
            "truncation_allowed": False, "quantization": None, "old_adapter": None,
            "checkpoints": "adapter at each epoch end", "decision": DECISION, "prompt_field": "prompt"}


def default_loaders(device):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    placement = {"device_map": {"": device}} if str(device).startswith("cuda") else {}

    def model(model_dir):
        return AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
                                                    local_files_only=True, low_cpu_mem_usage=True, **placement)

    return {"tokenizer": lambda model_dir: AutoTokenizer.from_pretrained(model_dir, local_files_only=True),
            "model": model}


def _subset(rows, limit):
    return rows if limit is None else rows[:int(limit)]


def _train_score(spec, out, loaders, timing):
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    device, epochs = spec["device"], int(spec["epochs"])
    train_file = D.prompt_file(spec["data_dir"], "train", spec["condition"])
    train_rows = _subset(D.load_rows(train_file), spec.get("max_train"))
    val_rows = _subset(D.load_rows(D.prompt_file(spec["data_dir"], "validation", spec["condition"])), spec.get("max_val"))
    t0 = time.time()
    tokenizer = loaders["tokenizer"](spec["model_dir"])
    model = loaders["model"](spec["model_dir"])
    timing["load_seconds"] = time.time() - t0
    examples = [D.encode_train(tokenizer, r["prompt"], r["label"]) for r in train_rows]
    config = train_config(spec["condition"], spec["seed"], train_file.name, len(examples), epochs,
                          base_model=spec.get("base_model_id") or BASE)
    _write_json(out / "config.json", config, exclusive=True)
    trainer = T21.Trainer(model, examples, config, out / "train", device=device, epochs=epochs,
                          log_path=out / "train_log.jsonl")
    t0 = time.time()
    trainer.train()
    timing["train_seconds"] = time.time() - t0
    timing["train_tokens"] = sum(e["n_tokens"] for e in examples) * epochs
    timing["train_chars"] = sum(len(r["prompt"]) for r in train_rows) * epochs
    model = trainer.model
    model.eval()
    metrics, adapters = {}, {}
    for epoch in range(1, epochs + 1):
        directory = out / "train" / ("epoch_%d" % epoch)
        result = set_peft_model_state_dict(model, load_file(str(directory / "adapter" / "adapter_model.safetensors")))
        if getattr(result, "unexpected_keys", None):
            raise RuntimeError("unexpected adapter keys when reloading epoch %d" % epoch)
        rows = S.score_rows(model, tokenizer, val_rows, device=device, timing=timing)
        _write_jsonl(out / "scores" / ("epoch_%d.jsonl" % epoch), rows)
        metrics[str(epoch)] = S.macro_f1([r["label"] for r in rows], [r["pred"] for r in rows])
        adapters[str(epoch)] = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))["adapter_files_sha256"]
    timing["score_chars"] = sum(len(r["prompt"]) for r in val_rows) * epochs
    _write_json(out / "metrics.json", {"validation_macro_f1": metrics, "n_validation": len(val_rows),
                                       "note": "indicative only; selection is computed on the desktop"})
    _write_json(out / "adapters_sha256.json", adapters)
    return {"n_train": len(examples), "n_validation": len(val_rows)}


def _zero_shot(spec, out, loaders, timing):
    field = "prompt_definitions"
    val_rows = _subset(D.load_rows(D.prompt_file(spec["data_dir"], "validation", spec["condition"]), field=field),
                       spec.get("max_val"))
    t0 = time.time()
    tokenizer = loaders["tokenizer"](spec["model_dir"])
    model = loaders["model"](spec["model_dir"]).to(spec["device"]).eval()
    timing["load_seconds"] = time.time() - t0
    _write_json(out / "config.json", {"round": 3, "arm": "A7_llm_zero_shot", "condition": spec["condition"],
                                      "base_model": BASE, "adapter": None, "prompt_field": field,
                                      "decision": DECISION}, exclusive=True)
    rows = S.score_rows(model, tokenizer, val_rows, field=field, device=spec["device"], timing=timing)
    _write_jsonl(out / "scores" / "zero_shot.jsonl", rows)
    timing["score_chars"] = sum(len(r[field]) for r in val_rows)
    _write_json(out / "metrics.json", {"validation_macro_f1": {"zero_shot": S.macro_f1([r["label"] for r in rows],
                                                                                     [r["pred"] for r in rows])},
                                       "n_validation": len(val_rows), "note": "indicative only"})
    return {"n_validation": len(val_rows)}


def run_job(spec, loaders=None):
    out = Path(spec["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    if (out / "status.json").exists():
        raise FileExistsError("job directory already used: %s" % out)
    status = {"job_id": spec["job_id"], "kind": spec["kind"], "state": "RUNNING", "started": _now(), "pid": os.getpid(),
              "device": spec["device"], "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
    _write_json(out / "status.json", status)
    timing = {}
    try:
        loaders = loaders or default_loaders(spec["device"])
        if spec["kind"] == "train_score":
            status.update(_train_score(spec, out, loaders, timing))
        elif spec["kind"] == "zero_shot":
            status.update(_zero_shot(spec, out, loaders, timing))
        else:
            raise ValueError("unknown job kind %r" % spec["kind"])
        if str(spec["device"]).startswith("cuda"):
            timing["peak_memory_gib"] = torch.cuda.max_memory_allocated() / 2 ** 30
        status.update(state="COMPLETED", finished=_now())
    except Exception as error:  # the failure is recorded, not hidden; the scheduler stops dispatching
        status.update(state="FAILED", finished=_now(), error="%s: %s" % (type(error).__name__, error),
                      traceback=traceback.format_exc())
    _write_json(out / "timing.json", timing)
    _write_json(out / "status.json", status)
    return status


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", required=True)
    args = ap.parse_args()
    closed.enforce()
    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    status = run_job(spec)
    print(json.dumps({k: status[k] for k in ("job_id", "state")}), flush=True)
    sys.exit(0 if status["state"] == "COMPLETED" else 1)


if __name__ == "__main__":
    main()
