"""X5 selection from validation outputs only (implementation_note.md section 2.5).

    python -m intentcot.round3.x5.select --run runs/round3/X5/train_01

Each model x seed keeps the grid point / alpha and epoch its job selected on validation macro-F1 (ties to the earlier).
The better X5 model is the one with the higher seed-mean validation macro-F1; on a tie X5-TF (listed first in the
registration). Writes runs/round3/selection/selection_x5.json, which is committed before any test-stage step.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from intentcot.round3 import closed

ROOT = closed.ROOT
OUT = ROOT / "runs/round3/selection/selection_x5.json"
MODELS = ("X5-TF", "X5-MR")
SEEDS = (0, 1, 2)
N_VALIDATION = 2400


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def better_model(seed_means):
    """Higher seed-mean validation macro-F1; ties keep the earlier model in MODELS (X5-TF)."""
    best = None
    for m in MODELS:
        if best is None or seed_means[m] > seed_means[best]:
            best = m
    return best


def build(run):
    run = Path(run).resolve()
    status = json.loads((run / "run_status.json").read_text(encoding="utf-8"))
    if status["state"] != "COMPLETED" or status["failed"]:
        raise SystemExit("X5 training run not completed: %s" % status["state"])
    selected, means = {}, {}
    for m in MODELS:
        scores = []
        for s in SEEDS:
            job = "%s_s%d" % (m, s)
            jdir = run / "jobs" / job
            st = json.loads((jdir / "status.json").read_text(encoding="utf-8"))
            if st["state"] != "COMPLETED":
                raise SystemExit("%s not completed" % job)
            sel = json.loads((jdir / "selected.json").read_text(encoding="utf-8"))
            rows = [json.loads(l) for l in (jdir / "val_predictions.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            if len(rows) != N_VALIDATION:
                raise SystemExit("%s has %d validation rows, expected %d" % (job, len(rows), N_VALIDATION))
            model_file = jdir / ("model.pt" if m == "X5-TF" else "model.joblib")
            selected[job] = {"model": m, "seed": s, "selected": sel, "validation_macro_f1": sel["validation_macro_f1"],
                             "model_file": model_file.relative_to(ROOT).as_posix(), "model_sha256": _sha(model_file),
                             "val_predictions_sha256": _sha(jdir / "val_predictions.jsonl")}
            scores.append(sel["validation_macro_f1"])
        means[m] = float(np.mean(scores))
    return {"time": datetime.now(timezone.utc).isoformat(), "exploratory": True,
            "registration": "supplement_v1_addendum7.md", "implementation_note": "runs/round3/X5/implementation_note.md",
            "validation_only": True, "condition": "primary (full, T = 16)", "selected": selected,
            "seed_mean_validation_macro_f1": means, "better_model": better_model(means),
            "better_model_rule": "higher seed-mean validation macro-F1; tie -> X5-TF",
            "train_run": run.resolve().relative_to(ROOT).as_posix(), "train_files_sha256": _sha(run / "FILES.sha256"),
            "code_commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    args = ap.parse_args(argv)
    closed.enforce()
    if OUT.exists():
        raise SystemExit("%s exists" % OUT)
    out = build(args.run)
    OUT.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"seed_mean_validation_macro_f1": out["seed_mean_validation_macro_f1"], "better_model": out["better_model"],
                      "per_seed": {j: round(v["validation_macro_f1"], 4) for j, v in out["selected"].items()}}, indent=1))


if __name__ == "__main__":
    main()
