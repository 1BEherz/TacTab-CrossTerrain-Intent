"""Exploratory X3 (supplement_v1_addendum5): the Qwen2.5-0.5B architecture, randomly initialised (no pretrained
weights), full-parameter training on the primary condition; and its test-stage scoring.

scratch_train_score: torch.manual_seed(seed), AutoModelForCausalLM.from_config (Qwen2 default init), FP32 parameters
and AdamW state, BF16 autocast; lr from the registered grid, cosine with 3 % warmup, effective batch 16, 3 epochs,
the A1 sample order and answer-only loss, global gradient-norm clip 1.0. At each epoch end the full weights are saved
and the validation prompts are scored (feature_spec_v1 section 5). A non-finite loss or gradient norm stops the run
and is recorded as divergence (state COMPLETED, diverged true); completed epochs stay candidates.
scratch_test: the selected weights (SHA checked), the 48-row validation check, then the primary test prompts.

    python -m intentcot.round3.llm.xscratch --spec <job dir>/spec.json
"""
from __future__ import annotations

import argparse
import hashlib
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
from intentcot.round3.llm import testjob as TJ

LRS = (1e-4, 3e-4, 1e-3)
LR_TAGS = {3e-5: "3e-5", 1e-4: "1e-4", 3e-4: "3e-4", 1e-3: "1e-3"}
SEEDS = (0, 1, 2)
EPOCHS = 3
# X3: supplement_v1_addendum5; X4: addendum6 (longer training with early stopping, best + last weights kept)
EXPS = {"X3": {"lrs": LRS, "epochs": EPOCHS, "patience": None, "keep": "all"},
        "X4": {"lrs": (3e-5, 1e-4), "epochs": 15, "patience": 3, "keep": "best_last"}}
GRAD_CLIP = 1.0
MODEL_KEY = "0.5B-scratch"
ARCH = "Qwen/Qwen2.5-0.5B-Instruct@7ae557604adf67be50417f59c2c2f167def9a775 (config.json and tokenizer only)"
DECISION = "label scoring: label string + <|im_end|>, summed token log-probability given the chat-templated prompt"


def lr_tag(lr):
    return LR_TAGS[lr]


def job_id(lr, seed, exp="X3"):
    return "%s_lr%s_s%d" % (exp, lr_tag(lr), seed)


def train_plan(exp="X3"):
    e = EXPS[exp]
    jobs = []
    for lr in e["lrs"]:
        for s in SEEDS:
            j = {"job_id": job_id(lr, s, exp), "kind": "scratch_train_score", "condition": "primary", "seed": s, "lr": lr,
                 "model": MODEL_KEY, "base_model_id": ARCH, "epochs": e["epochs"], "cost": 1}
            if exp != "X3":  # the X3 plan stays byte-identical to the one that ran
                j.update(exp=exp, patience=e["patience"], keep=e["keep"])
            jobs.append(j)
    return {"exp": exp, "stage": "train", "host": "dell", "jobs": jobs,
            "models": {MODEL_KEY: {"dir": "model", "expected": "model_expected_%s.sha256" % MODEL_KEY}}}


def _now():
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat()


def _write_json(path, value, exclusive=False):
    with Path(path).open("x" if exclusive else "w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=1)
        stream.write("\n")


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def default_loaders(device):
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    def model(model_dir, seed):
        config = AutoConfig.from_pretrained(model_dir, local_files_only=True)
        torch.manual_seed(int(seed))
        return AutoModelForCausalLM.from_config(config, torch_dtype=torch.float32, attn_implementation="sdpa")

    return {"tokenizer": lambda model_dir: AutoTokenizer.from_pretrained(model_dir, local_files_only=True),
            "model": model}


def scratch_config(seed, lr, train_file, n_train, epochs=EPOCHS, exp="X3", patience=None, keep="all"):
    updates_per_epoch = math.ceil(n_train / T21.ACCUMULATION)
    total = epochs * updates_per_epoch
    extra = {} if exp == "X3" else {"early_stopping_patience": patience, "weights_kept": keep,
                                    "schedule_over": "the maximum number of epochs, unchanged by early stopping"}
    return {**_base_config(seed, lr, train_file, n_train, epochs, exp, updates_per_epoch, total), **extra}


def _base_config(seed, lr, train_file, n_train, epochs, exp, updates_per_epoch, total):
    return {"round": 3, "exp": exp, "arm": "%s_scratch_0.5B" % exp, "condition": "primary", "seed": int(seed),
            "train_file": str(train_file), "n_train": int(n_train), "architecture": ARCH,
            "pretrained_weights": None, "init": "torch.manual_seed(seed); AutoModelForCausalLM.from_config (Qwen2 default init)",
            "init_seed": int(seed), "full_parameter": True, "param_dtype": "float32", "autocast_dtype": "bfloat16",
            "optimizer": "torch.optim.AdamW",
            "optimizer_kwargs": {"lr": lr, "betas": [0.9, 0.999], "eps": 1e-8, "weight_decay": 0.01},
            "optimizer_moment_dtype": "float32", "gradient_clip_norm": GRAD_CLIP,
            "learning_rate": lr, "learning_rate_grid": list(EXPS[exp]["lrs"]), "schedule": "cosine", "warmup_ratio": 0.03,
            "warmup_updates": math.ceil(0.03 * total), "total_updates": total,
            "micro_batch_size": 1, "gradient_accumulation_steps": T21.ACCUMULATION, "effective_batch": 16,
            "epochs": int(epochs), "updates_per_epoch": updates_per_epoch,
            "update_gradient_divisor": "actual samples in that update",
            "sample_loss": "mean over assistant-suffix tokens",
            "order": "numpy default_rng(seed*1000+epoch).permutation(n_train)",
            "gradient_checkpointing": True, "use_reentrant": False, "use_cache": False, "attention": "sdpa",
            "assistant_only_loss": True, "max_seq_len": D.MAX_SEQ_LEN, "truncation_allowed": False,
            "divergence": "non-finite loss or gradient norm stops the run; completed epochs stay candidates",
            "checkpoints": "full weights (model.safetensors) and validation scores at each epoch end",
            "decision": DECISION, "prompt_field": "prompt"}


class ScratchTrainer:
    def __init__(self, model, examples, config, out_dir, *, device="cuda", epochs=EPOCHS, log_path=None, on_epoch=None,
                 patience=None, keep="all"):
        from transformers import get_cosine_schedule_with_warmup
        self.config, self.examples, self.out = config, examples, Path(out_dir)
        self.device, self.epochs, self.n = device, int(epochs), len(examples)
        self.device_type = "cuda" if str(device).startswith("cuda") else "cpu"
        self.log_path, self.on_epoch = (Path(log_path) if log_path else None), on_epoch
        self.total_updates = self.epochs * math.ceil(self.n / T21.ACCUMULATION)
        self.warmup_updates = math.ceil(0.03 * self.total_updates)
        if model.config._attn_implementation != "sdpa":
            raise ValueError("attention implementation must be sdpa")
        model.config.use_cache = False
        for p in model.parameters():
            p.data = p.data.float()
            p.requires_grad_(True)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.model = model.to(device)
        self.model.train()
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        kw = config["optimizer_kwargs"]
        self.optimizer = torch.optim.AdamW(self.params, lr=kw["lr"], betas=tuple(kw["betas"]), eps=kw["eps"],
                                           weight_decay=kw["weight_decay"])
        self.scheduler = get_cosine_schedule_with_warmup(self.optimizer, self.warmup_updates, self.total_updates)
        self.global_step, self.epochs_completed = 0, 0
        self.patience, self.keep = patience, keep
        self.best_epoch, self.best_score, self.stopped_early = None, None, False

    def sample_loss(self, index):
        example = self.examples[index]
        ids = torch.tensor([example["input_ids"]], device=self.device)
        labels = torch.tensor([example["labels"]], device=self.device)
        with torch.autocast(device_type=self.device_type, dtype=torch.bfloat16):
            return self.model(input_ids=ids, labels=labels).loss

    def _log(self, row):
        if self.log_path:
            with self.log_path.open("a", encoding="utf-8", newline="\n") as stream:
                stream.write(json.dumps(row) + "\n")

    def train(self):
        for epoch in range(1, self.epochs + 1):
            perm, perm_sha = T21.epoch_permutation(self.config["seed"], epoch, self.n)
            for update, chunk in enumerate(T21.update_plan(perm)):
                self.optimizer.zero_grad(set_to_none=True)
                total = 0.0
                for index in chunk:
                    loss = self.sample_loss(index)
                    if not torch.isfinite(loss):
                        raise T21.NonFiniteLoss("non-finite loss at sample index %d (global_step %d)" % (index, self.global_step))
                    (loss / len(chunk)).backward()
                    total += float(loss.detach())
                norm = float(torch.nn.utils.clip_grad_norm_(self.params, GRAD_CLIP))
                if not math.isfinite(norm):
                    raise T21.NonFiniteLoss("non-finite gradient norm at global_step %d" % self.global_step)
                self.optimizer.step()
                self.scheduler.step()
                self.global_step += 1
                self._log({"epoch": epoch, "update": update + 1, "global_step": self.global_step, "n_samples": len(chunk),
                           "loss": total / len(chunk), "grad_norm": norm, "lr": self.scheduler.get_last_lr()[0]})
            self.save_epoch(epoch, perm_sha)
            self.epochs_completed = epoch
            if self.on_epoch:
                self.model.eval()
                score = self.on_epoch(epoch, self.model)
                self.model.train()
                if score is not None and (self.best_score is None or score > self.best_score):  # ties keep the earlier epoch
                    self.best_epoch, self.best_score = epoch, score
                if self.keep == "best_last":
                    for old in range(1, epoch):
                        w = self.out / ("epoch_%d" % old) / "model.safetensors"
                        if old != self.best_epoch and w.is_file():
                            w.unlink()
                if self.patience is not None and self.best_epoch is not None and epoch - self.best_epoch >= self.patience:
                    self.stopped_early = epoch < self.epochs
                    return

    def save_epoch(self, epoch, perm_sha):
        from safetensors.torch import save_model
        directory = self.out / ("epoch_%d" % epoch)
        directory.mkdir(parents=True, exist_ok=False)
        save_model(self.model, str(directory / "model.safetensors"))
        manifest = {"epoch": epoch, "global_step": self.global_step, "permutation_sha256": perm_sha,
                    "weights_sha256": _sha(directory / "model.safetensors"),
                    "config_sha256": hashlib.sha256(json.dumps(self.config, sort_keys=True).encode()).hexdigest()}
        _write_json(directory / "manifest.json", manifest, exclusive=True)


def _train_score(spec, out, loaders, timing):
    device, epochs, lr = spec["device"], int(spec["epochs"]), float(spec["lr"])
    exp = spec.get("exp", "X3")
    patience, keep = spec.get("patience"), spec.get("keep", "all")
    if lr not in EXPS[exp]["lrs"]:
        raise ValueError("lr %r is not in the registered %s grid %r" % (lr, exp, EXPS[exp]["lrs"]))
    train_file = D.prompt_file(spec["data_dir"], "train", spec["condition"])
    train_rows = D.load_rows(train_file)
    val_rows = D.load_rows(D.prompt_file(spec["data_dir"], "validation", spec["condition"]))
    if spec.get("max_train") is not None:
        train_rows = train_rows[:int(spec["max_train"])]
    if spec.get("max_val") is not None:
        val_rows = val_rows[:int(spec["max_val"])]
    t0 = time.time()
    tokenizer = loaders["tokenizer"](spec["model_dir"])
    model = loaders["model"](spec["model_dir"], spec["seed"])
    timing["build_seconds"] = time.time() - t0
    timing["n_parameters"] = sum(p.numel() for p in model.parameters())
    examples = [D.encode_train(tokenizer, r["prompt"], r["label"]) for r in train_rows]
    config = scratch_config(spec["seed"], lr, train_file.name, len(examples), epochs, exp, patience, keep)
    _write_json(out / "config.json", config, exclusive=True)
    metrics, weights = {}, {}

    def on_epoch(epoch, m):
        rows = S.score_rows(m, tokenizer, val_rows, device=device, timing=timing)
        TJ._write_jsonl(out / "scores" / ("epoch_%d.jsonl" % epoch), rows)
        metrics[str(epoch)] = S.macro_f1([r["label"] for r in rows], [r["pred"] for r in rows])
        weights[str(epoch)] = _sha(out / "train" / ("epoch_%d" % epoch) / "model.safetensors")
        _write_json(out / "metrics.json", {"validation_macro_f1": metrics, "n_validation": len(val_rows),
                                           "note": "indicative only; selection is computed on the desktop"})
        _write_json(out / "weights_sha256.json", weights)
        return metrics[str(epoch)]

    trainer = ScratchTrainer(model, examples, config, out / "train", device=device, epochs=epochs,
                             log_path=out / "train_log.jsonl", on_epoch=on_epoch, patience=patience, keep=keep)
    t0 = time.time()
    result = {"n_train": len(examples), "n_validation": len(val_rows), "diverged": False}
    try:
        trainer.train()
    except T21.NonFiniteLoss as error:
        result.update(diverged=True, diverged_at=str(error))
    timing["train_and_score_seconds"] = time.time() - t0
    result["epochs_completed"] = trainer.epochs_completed
    if exp != "X3":
        result.update(stopped_early=trainer.stopped_early, best_epoch=trainer.best_epoch)
    if not metrics:
        _write_json(out / "metrics.json", {"validation_macro_f1": {}, "n_validation": len(val_rows), "note": "no epoch completed"})
        _write_json(out / "weights_sha256.json", {})
    return result


def _test(spec, out, loaders, timing):
    from safetensors.torch import load_model
    device = spec["device"]
    if _sha(spec["weights_path"]) != spec["weights_sha256"]:
        raise ValueError("weights %s do not match the selection SHA" % spec["weights_path"])
    t0 = time.time()
    tokenizer = loaders["tokenizer"](spec["model_dir"])
    model = loaders["model"](spec["model_dir"], spec["seed"])
    missing, unexpected = load_model(model, spec["weights_path"], strict=True)
    model = model.float().to(device).eval()
    timing["load_seconds"] = time.time() - t0
    _write_json(out / "config.json", {"round": 3, "stage": "test", "exp": "X3", "arm": "X3_scratch_0.5B",
                                      "condition": spec["condition"], "seed": spec["seed"], "architecture": ARCH,
                                      "weights_path": spec["weights_path"], "weights_sha256": spec["weights_sha256"],
                                      "prompt_field": "prompt", "decision": DECISION}, exclusive=True)
    result = {"valcheck": TJ._valcheck(model, tokenizer, spec, "prompt", timing)}
    test = TJ.read_rows(TJ._find(spec["data_dir"], TJ.prompt_stem("test", spec["condition"])), "prompt")
    TJ._write_jsonl(out / "scores" / "test.jsonl", S.score_rows(model, tokenizer, test, device=device, timing=timing))
    result["n_test"] = len(test)
    return result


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
        if spec["kind"] == "scratch_train_score":
            status.update(_train_score(spec, out, loaders, timing))
        elif spec["kind"] == "scratch_test":
            status.update(_test(spec, out, loaders, timing))
        else:
            raise ValueError("unknown job kind %r" % spec["kind"])
        if str(spec["device"]).startswith("cuda"):
            timing["peak_memory_gib"] = torch.cuda.max_memory_allocated() / 2 ** 30
        status.update(state="COMPLETED", finished=_now())
    except Exception as error:  # recorded; the scheduler stops dispatching
        status.update(state="FAILED", finished=_now(), error="%s: %s" % (type(error).__name__, error),
                      traceback=traceback.format_exc())
    _write_json(out / "timing.json", timing)
    _write_json(out / "status.json", status)
    return status


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", required=True)
    args = ap.parse_args()
    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    if spec["kind"] == "scratch_train_score":
        closed.enforce()
    status = run_job(spec)
    print(json.dumps({k: status[k] for k in ("job_id", "state")}), flush=True)
    sys.exit(0 if status["state"] == "COMPLETED" else 1)


if __name__ == "__main__":
    main()
