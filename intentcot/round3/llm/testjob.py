"""One R3-05 test-stage job on one GPU (package 2; supplement_v1_addendum3 section 2).

a1_test: base model plus the selected adapter (path and SHA from selection_v1, checked before loading); first
re-scores the shipped validation check rows and compares with the stored R3-03 scores (more than 2 changed
predictions stops the job), then scores the test prompts of its condition and, for the primary condition, the
three planner-shift prompt files.
a7_test: base model, prompts with definitions: validation check, test, planner-shift, and the three content-free
prompts for A7-cal.

    python -m intentcot.round3.llm.testjob --spec <job dir>/spec.json
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import lzma
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import torch

from intentcot.round3.llm import data as D
from intentcot.round3.llm import score as S

BASE = "Qwen/Qwen2.5-7B-Instruct@a09a35458c702b33eeacc393d103063234e8bc28"
SHIFTS = ("SH1", "SH2", "SH3")
MAX_VALCHECK_MISMATCHES = 2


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


def _find(data_dir, stem):
    found = [p for p in (Path(data_dir) / stem, Path(data_dir) / (stem + ".xz")) if p.is_file()]
    if len(found) != 1:
        raise FileNotFoundError("expected exactly one of %s(.xz) in %s" % (stem, data_dir))
    return found[0]


def read_rows(path, field, need_label=True):
    raw = Path(path).read_bytes()
    if Path(path).suffix == ".xz":
        raw = lzma.decompress(raw)
    rows, seen = [], set()
    for line in raw.decode("utf-8").splitlines():
        row = json.loads(line)
        if "sample_id" not in row or field not in row or (need_label and row.get("label") not in D.LABELS):
            raise ValueError("bad row in %s" % path)
        if row["sample_id"] in seen:
            raise ValueError("duplicate sample_id %s in %s" % (row["sample_id"], path))
        seen.add(row["sample_id"])
        rows.append(row)
    return rows


def wants_shift(spec):
    return spec["condition"] == "primary" and spec.get("shift", True)


def prompt_stem(split, condition):
    obs, T = D.window(condition)
    return "%s_%s_T%d_prompts.jsonl" % (split, obs, T)


def check_adapter(adapter_dir, expected):
    for name, digest in expected.items():
        p = Path(adapter_dir) / name
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != digest:
            raise ValueError("adapter file %s does not match its selection_v1 SHA" % p)


def _score(model, tokenizer, rows, field, device, timing):
    out = S.score_rows(model, tokenizer, rows, field=field, device=device, timing=timing)
    if field != "prompt":
        for r in out:
            r["prompt_field"] = field
    return out


def _valcheck(model, tokenizer, spec, field, timing):
    data = Path(spec["data_dir"])
    rows = read_rows(_find(data, "valcheck_%s_prompts.jsonl" % spec["condition"]), field)
    stored = {r["sample_id"]: r for r in read_rows(_find(data, "valcheck_%s_scores.jsonl" % spec["job_id"]), "scores")}
    again = _score(model, tokenizer, rows, field, spec["device"], timing)
    diffs = [float(np.max(np.abs(np.array(a["scores"]) - np.array(stored[a["sample_id"]]["scores"])))) for a in again]
    mismatches = sum(a["pred"] != stored[a["sample_id"]]["pred"] for a in again)
    check = {"n": len(again), "pred_mismatches": int(mismatches), "max_abs_score_diff": max(diffs),
             "mean_abs_score_diff": float(np.mean(diffs)), "limit_pred_mismatches": MAX_VALCHECK_MISMATCHES}
    _write_json(Path(spec["out_dir"]) / "valcheck.json", check)
    if mismatches > MAX_VALCHECK_MISMATCHES:
        raise RuntimeError("validation check not reproduced: %d of %d predictions changed" % (mismatches, len(again)))
    return check


def _run(spec, loaders, timing):
    from peft import PeftModel
    out, data, device = Path(spec["out_dir"]), Path(spec["data_dir"]), spec["device"]
    a1 = spec["kind"] == "a1_test"
    field = "prompt" if a1 else "prompt_definitions"
    if a1:
        check_adapter(spec["adapter_dir"], spec["adapter_sha256"])
    t0 = time.time()
    tokenizer = loaders["tokenizer"](spec["model_dir"])
    model = loaders["model"](spec["model_dir"])
    if a1:
        model = PeftModel.from_pretrained(model, spec["adapter_dir"], is_trainable=False)
    model = model.to(device).eval()
    timing["load_seconds"] = time.time() - t0
    _write_json(out / "config.json", {"round": 3, "stage": "test", "arm": "A1_llm_nocot" if a1 else "A7_llm_zero_shot",
                                      "condition": spec["condition"], "seed": spec["seed"], "base_model": spec.get("base_model_id") or BASE,
                                      "adapter_dir": spec.get("adapter_dir"), "adapter_sha256": spec.get("adapter_sha256"),
                                      "prompt_field": field, "decision": "label scoring (feature_spec_v1 section 5)"},
                exclusive=True)
    result = {"valcheck": _valcheck(model, tokenizer, spec, field, timing)}
    test = read_rows(_find(data, prompt_stem("test", spec["condition"])), field)
    _write_jsonl(out / "scores" / "test.jsonl", _score(model, tokenizer, test, field, device, timing))
    result["n_test"] = len(test)
    if wants_shift(spec):
        for sh in SHIFTS:
            rows = read_rows(_find(data, "shift_%s_full_T16_prompts.jsonl" % sh), field)
            _write_jsonl(out / "scores" / ("shift_%s.jsonl" % sh), _score(model, tokenizer, rows, field, device, timing))
            result["n_shift_" + sh] = len(rows)
    if not a1:
        cf = read_rows(_find(data, "cf_prompts.jsonl"), field, need_label=False)
        for r in cf:
            r["label"] = D.LABELS[0]  # placeholder, content-free prompts have no label
        rows = _score(model, tokenizer, cf, field, device, timing)
        for r in rows:
            r.pop("label"), r.pop("pred")
        _write_jsonl(out / "scores" / "cf.jsonl", rows)
    return result


def default_loaders(device):
    from intentcot.round3.llm.job import default_loaders as L
    return L(device)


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
        if spec["kind"] not in ("a1_test", "a7_test"):
            raise ValueError("unknown job kind %r" % spec["kind"])
        status.update(_run(spec, loaders or default_loaders(spec["device"]), timing))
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
    status = run_job(json.loads(Path(args.spec).read_text(encoding="utf-8")))
    print(json.dumps({k: status[k] for k in ("job_id", "state")}), flush=True)
    sys.exit(0 if status["state"] == "COMPLETED" else 1)


if __name__ == "__main__":
    main()
