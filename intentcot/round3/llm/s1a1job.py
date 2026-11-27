"""RR-02 R-S1 A1 job on one dell GPU (runs/round3/reruns/implementation_note.md section 2.4).

s1_a1: wrap the base model with the A1 LoRA structure, load the selected seed-0 primary adapter (SHA-checked), train on
the k-shot tanks only - 5 epochs, AdamW lr 5e-5 constant without warmup (fresh optimizer), micro-batch 1 with
accumulation min(8, n), per-epoch order default_rng(0*1000 + epoch).permutation(n), torch.manual_seed(0) for dropout -
then label-score the evaluation pool with the final adapter.
s1_a1_k0: no training; label-score the evaluation pool with the selected adapter and require the committed test
predictions to be reproduced exactly (any changed prediction fails the job).

    python -m intentcot.round3.llm.s1a1job --spec <job dir>/spec.json
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import torch

from intentcot.round2_1.train import trainer as T21
from intentcot.round3.llm import data as D
from intentcot.round3.llm import score as S
from intentcot.round3.llm import testjob as TJ

BASE = "Qwen/Qwen2.5-7B-Instruct@a09a35458c702b33eeacc393d103063234e8bc28"
EPOCHS = 5
LR = 5e-5
MAX_ACCUMULATION = 8
SEED = 0
TARGET_MODULES = tuple(T21.TARGET_MODULES)
PROMPTS = "test_full_T16_prompts.jsonl"


def _now():
    return datetime.now(timezone.utc).isoformat()


def adapt_config(n, map_name, k, j, epochs=EPOCHS):
    acc = min(MAX_ACCUMULATION, n)
    per_epoch = math.ceil(n / acc) if n else 0
    return {"round": 3, "task": "RR-02 S1 A1 adaptation", "map": map_name, "k": int(k), "subset": int(j), "seed": SEED,
            "n_train": int(n), "base_model": BASE, "base_dtype": "bfloat16", "base_frozen": True, "autocast_dtype": "bfloat16",
            "start_adapter": "selected A1 primary seed-0 adapter (selection_v1, epoch 3)",
            "lora_rank": 16, "lora_alpha": 32, "lora_dropout": 0.05, "lora_target_modules": list(TARGET_MODULES),
            "lora_bias": "none", "lora_param_dtype": "float32", "lora_init_seed": SEED,
            "optimizer": "torch.optim.AdamW (fresh)",
            "optimizer_kwargs": {"lr": LR, "betas": [0.9, 0.999], "eps": 1e-8, "weight_decay": 0.01},
            "learning_rate": LR, "schedule": "constant", "warmup_updates": 0, "total_updates": int(epochs) * per_epoch,
            "micro_batch_size": 1, "gradient_accumulation_steps": acc, "effective_batch": acc, "epochs": int(epochs),
            "updates_per_epoch": per_epoch, "update_gradient_divisor": "actual samples in that update",
            "sample_loss": "mean over assistant-suffix tokens", "order": "numpy default_rng(0*1000+epoch).permutation(n)",
            "dropout_seed": "torch.manual_seed(0) before training", "gradient_checkpointing": True, "use_reentrant": False,
            "use_cache": False, "attention": "sdpa", "assistant_only_loss": True, "max_seq_len": D.MAX_SEQ_LEN,
            "truncation_allowed": False, "decision": "label scoring (feature_spec_v1 section 5)", "prompt_field": "prompt"}


class AdaptTrainer(T21.Trainer):
    """Round 2.1 trainer with the selected adapter loaded, a constant learning rate and accumulation min(8, n)."""

    def __init__(self, base_model, examples, config, out_dir, adapter_dir, *, device="cuda", epochs=EPOCHS, log_path=None):
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        super().__init__(base_model, examples, config, out_dir, device=device, epochs=epochs, log_path=log_path)
        state = load_file(str(Path(adapter_dir) / "adapter_model.safetensors"))
        before = {n for n, p in self.model.named_parameters() if "lora_" in n}
        result = set_peft_model_state_dict(self.model, state)
        if getattr(result, "unexpected_keys", None):
            raise RuntimeError("unexpected adapter keys: %s" % result.unexpected_keys[:3])
        missing = [k for k in getattr(result, "missing_keys", []) if "lora_" in k]
        if missing or len(state) != len(before):
            raise RuntimeError("selected adapter does not cover every LoRA weight (%d of %d; missing %s)"
                               % (len(state), len(before), missing[:3]))
        self.accumulation = int(config["gradient_accumulation_steps"])
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lambda step: 1.0)

    def train(self, stop_after_updates=None):
        torch.manual_seed(SEED)
        for epoch in range(1, self.epochs + 1):
            perm, _ = T21.epoch_permutation(SEED, epoch, self.n)
            for update, chunk in enumerate(T21.update_plan(perm, self.accumulation)):
                self.optimizer.zero_grad(set_to_none=True)
                loss = self.accumulate(chunk)
                self.optimizer.step()
                self.scheduler.step()
                self.global_step += 1
                self._log({"epoch": epoch, "update": update + 1, "global_step": self.global_step, "n_samples": len(chunk),
                           "divisor": len(chunk), "loss": loss, "lr": self.scheduler.get_last_lr()[0]})
                if stop_after_updates is not None and self.global_step >= stop_after_updates:
                    return

    def save_final(self, directory):
        from peft import get_peft_model_state_dict
        from safetensors.torch import save_file
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=False)
        tensors = {k: v.detach().to("cpu").contiguous() for k, v in get_peft_model_state_dict(self.model).items()}
        save_file(tensors, str(directory / "adapter_model.safetensors"))
        self.model.peft_config["default"].save_pretrained(str(directory))
        return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(directory.iterdir())}


def _rows_by_id(data_dir):
    return {r["sample_id"]: r for r in TJ.read_rows(TJ._find(data_dir, PROMPTS), "prompt")}


def _pick(rows, ids):
    missing = [i for i in ids if i not in rows]
    if missing:
        raise ValueError("ids not in the test prompts: %s" % missing[:3])
    return [rows[i] for i in ids]


def _run(spec, loaders, timing):
    from peft import PeftModel
    out, data, device = Path(spec["out_dir"]), Path(spec["data_dir"]), spec["device"]
    train_ids, eval_ids = list(spec.get("train_ids") or []), list(spec["eval_ids"])
    if set(train_ids) & set(eval_ids):
        raise ValueError("training and evaluation tanks are not disjoint")
    TJ.check_adapter(spec["adapter_dir"], spec["adapter_sha256"])
    selftest = spec.get("selftest")
    rows = _rows_by_id(data)
    eval_rows = _pick(rows, eval_ids)
    if selftest:
        eval_rows = eval_rows[:int(selftest["max_eval"])]
    t0 = time.time()
    tokenizer = loaders["tokenizer"](spec["model_dir"])
    model = loaders["model"](spec["model_dir"])
    timing["load_seconds"] = time.time() - t0
    result = {"selftest": bool(selftest)}
    if spec["kind"] == "s1_a1_k0":
        if train_ids:
            raise ValueError("k = 0 has no training tanks")
        model = PeftModel.from_pretrained(model, spec["adapter_dir"], is_trainable=False).to(device).eval()
        TJ._write_json(out / "config.json", {"round": 3, "task": "RR-02 S1 A1 k = 0", "map": spec["map"], "base_model": BASE,
                                             "adapter_dir": spec["adapter_dir"], "adapter_sha256": spec["adapter_sha256"],
                                             "n_eval": len(eval_rows)}, exclusive=True)
        scored = S.score_rows(model, tokenizer, eval_rows, device=device, timing=timing)
        TJ._write_jsonl(out / "scores" / "eval.jsonl", scored)
        committed = {r["sample_id"]: r for r in TJ.read_rows(TJ._find(data, "s1_k0_committed_%s.jsonl" % spec["map"]), "scores")}
        diffs = [float(np.max(np.abs(np.array(a["scores"]) - np.array(committed[a["sample_id"]]["scores"])))) for a in scored]
        mism = [a["sample_id"] for a in scored if a["pred"] != committed[a["sample_id"]]["pred"]]
        new = {a["sample_id"]: a for a in scored}
        details = []
        for i in mism:
            top = sorted(committed[i]["scores"], reverse=True)
            details.append({"sample_id": i, "committed_pred": committed[i]["pred"], "new_pred": new[i]["pred"],
                            "committed_top1_minus_top2": float(top[0] - top[1]),
                            "max_abs_score_diff": float(np.max(np.abs(np.array(new[i]["scores"]) - np.array(committed[i]["scores"]))))})
        check = {"n": len(scored), "pred_mismatches": len(mism), "mismatched_ids": mism, "mismatches": details,
                 "max_abs_score_diff": max(diffs), "mean_abs_score_diff": float(np.mean(diffs)),
                 "rule": "every prediction must equal the committed one",
                 "stop_rule": "labels only (implementation_note_supplement2.md section 2); score differences are reported only",
                 "scoring": "score.score_rows, the R3-05 code path: bf16 base, sdpa, bf16 autocast, one prompt per forward pass, "
                            "six label continuations right-padded with a full attention mask, the model's own chat template"}
        TJ._write_json(out / "k0check.json", check)
        if mism:
            raise RuntimeError("STOP: k = 0 predictions differ from the committed test predictions on %d of %d tanks"
                               % (len(mism), len(scored)))
        result.update(n_eval=len(scored), k0_pred_mismatches=0)
        return result
    train_rows = _pick(rows, train_ids)
    examples = [D.encode_train(tokenizer, r["prompt"], r["label"]) for r in train_rows]
    epochs = int(spec.get("epochs", EPOCHS))
    config = dict(adapt_config(len(examples), spec["map"], spec["k"], spec["j"], epochs), train_ids=train_ids,
                  adapter_dir=spec["adapter_dir"], adapter_sha256=spec["adapter_sha256"])
    TJ._write_json(out / "config.json", config, exclusive=True)
    trainer = AdaptTrainer(model, examples, config, out / "train", spec["adapter_dir"], device=device, epochs=epochs,
                           log_path=out / "train_log.jsonl")
    t0 = time.time()
    trainer.train(stop_after_updates=int(selftest["max_updates"]) if selftest else None)
    timing["train_seconds"] = time.time() - t0
    timing["train_tokens"] = sum(e["n_tokens"] for e in examples) * epochs
    TJ._write_json(out / "adapter_final_sha256.json", trainer.save_final(out / "adapter_final"))
    model = trainer.model.eval()
    scored = S.score_rows(model, tokenizer, eval_rows, device=device, timing=timing)
    TJ._write_jsonl(out / "scores" / "eval.jsonl", scored)
    result.update(n_train=len(examples), n_eval=len(scored), updates=trainer.global_step)
    return result


def run_job(spec, loaders=None):
    out = Path(spec["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    if (out / "status.json").exists():
        raise FileExistsError("job directory already used: %s" % out)
    status = {"job_id": spec["job_id"], "kind": spec["kind"], "state": "RUNNING", "started": _now(), "pid": os.getpid(),
              "device": spec["device"], "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
    TJ._write_json(out / "status.json", status)
    timing = {}
    try:
        if spec["kind"] not in ("s1_a1", "s1_a1_k0"):
            raise ValueError("unknown job kind %r" % spec["kind"])
        from intentcot.round3.llm.job import default_loaders
        status.update(_run(spec, loaders or default_loaders(spec["device"]), timing))
        if str(spec["device"]).startswith("cuda"):
            timing["peak_memory_gib"] = torch.cuda.max_memory_allocated() / 2 ** 30
        status.update(state="COMPLETED", finished=_now())
    except Exception as error:  # recorded; the scheduler stops dispatching
        status.update(state="FAILED", finished=_now(), error="%s: %s" % (type(error).__name__, error),
                      traceback=traceback.format_exc())
    TJ._write_json(out / "timing.json", timing)
    TJ._write_json(out / "status.json", status)
    return status


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", required=True)
    args = ap.parse_args()
    status = run_job(json.loads(Path(args.spec).read_text(encoding="utf-8")))
    print(json.dumps({k: status[k] for k in ("job_id", "state")}), flush=True)
    sys.exit(0 if status["state"] == "COMPLETED" else 1)


if __name__ == "__main__":
    main()
