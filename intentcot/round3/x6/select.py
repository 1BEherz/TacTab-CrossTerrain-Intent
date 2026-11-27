"""X6 selection from validation outputs only (implementation_note.md section 5).

    python -m intentcot.round3.x6.select --run runs/round3/X6/train_01

Each model x condition x seed keeps the grid point and epoch its job selected on validation macro-F1 (ties to the
earlier). Writes runs/round3/selection/selection_x6.json, which is committed before any test-stage step.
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
OUT = ROOT / "runs/round3/selection/selection_x6.json"
MODELS = ("X6-ID", "X6-TG")
CONDITIONS = ("primary", "S4")
SEEDS = (0, 1, 2)
N_VALIDATION = 2400


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build(run):
    run = Path(run).resolve()
    status = json.loads((run / "run_status.json").read_text(encoding="utf-8"))
    if status["state"] != "COMPLETED" or status["failed"]:
        raise SystemExit("X6 training run not completed: %s" % status["state"])
    selected, means = {}, {m: {} for m in MODELS}
    for m in MODELS:
        for c in CONDITIONS:
            scores = []
            for s in SEEDS:
                job = "%s_%s_s%d" % (m, c, s)
                jdir = run / "jobs" / job
                st = json.loads((jdir / "status.json").read_text(encoding="utf-8"))
                if st["state"] != "COMPLETED":
                    raise SystemExit("%s not completed" % job)
                sel = json.loads((jdir / "selected.json").read_text(encoding="utf-8"))
                rows = [l for l in (jdir / "val_predictions.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
                if len(rows) != N_VALIDATION:
                    raise SystemExit("%s has %d validation rows, expected %d" % (job, len(rows), N_VALIDATION))
                model_file = jdir / "model.pt"
                selected[job] = {"model": m, "condition": c, "seed": s, "selected": sel,
                                 "validation_macro_f1": sel["validation_macro_f1"],
                                 "model_file": model_file.relative_to(ROOT).as_posix(), "model_sha256": _sha(model_file),
                                 "val_predictions": (jdir / "val_predictions.jsonl").relative_to(ROOT).as_posix(),
                                 "val_predictions_sha256": _sha(jdir / "val_predictions.jsonl")}
                scores.append(sel["validation_macro_f1"])
            means[m][c] = float(np.mean(scores))
    return {"time": datetime.now(timezone.utc).isoformat(), "exploratory": True,
            "registration": "supplement_v1_addendum8.md", "implementation_note": "runs/round3/X6/implementation_note.md",
            "validation_only": True, "conditions": {"primary": "full, T = 16", "S4": "natural visibility, T = 16"},
            "selected": selected, "seed_mean_validation_macro_f1": means,
            "train_run": run.relative_to(ROOT).as_posix(), "train_files_sha256": _sha(run / "FILES.sha256"),
            "code_commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    args = ap.parse_args(argv)
    closed.enforce()
    if OUT.exists():
        raise SystemExit("%s exists" % OUT)
    out = build(Path(args.run).resolve())
    OUT.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"seed_mean_validation_macro_f1": out["seed_mean_validation_macro_f1"],
                      "per_job": {j: round(v["validation_macro_f1"], 4) for j, v in out["selected"].items()}}, indent=1))


if __name__ == "__main__":
    main()
