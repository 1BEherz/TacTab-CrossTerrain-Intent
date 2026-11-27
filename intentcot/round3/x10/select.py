"""X10 selection from validation outputs only (supplement_v1_addendum12).

    python -m intentcot.round3.x10.select --run runs/round3/X10/train_gpu_mu72_01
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
from intentcot.round3.x7.close_run import run_ok
from intentcot.round3.x10.job import MODELS

ROOT = closed.ROOT
OUT = ROOT / "runs/round3/selection/selection_x10.json"
OUT_SHA = ROOT / "runs/round3/selection/selection_x10.sha256"
CONDITIONS = ("primary", "S4")
SEEDS = (0, 1, 2)
N_VALIDATION = 2400


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _git_head():
    try:
        r = subprocess.run(["git", "-c", "safe.directory=%s" % ROOT.as_posix(), "rev-parse", "HEAD"],
                           cwd=ROOT, capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else "unknown"
    except FileNotFoundError:
        return "unknown"


def build(runs):
    runs = [Path(r).resolve() for r in runs]
    job_dirs = {}
    for run in runs:
        usable, state = run_ok(run)
        if not usable:
            raise SystemExit("X10 training run not completed: %s %s" % (run.name, state))
        for j in (run / "jobs").iterdir():
            if json.loads((j / "status.json").read_text(encoding="utf-8"))["state"] != "COMPLETED":
                continue
            if j.name in job_dirs:
                raise SystemExit("job %s appears in two runs" % j.name)
            job_dirs[j.name] = j
    selected, means = {}, {m: {} for m in MODELS}
    for m in MODELS:
        for c in CONDITIONS:
            scores = []
            for s in SEEDS:
                job = "%s_%s_s%d" % (m, c, s)
                if job not in job_dirs:
                    raise SystemExit("%s missing" % job)
                jdir = job_dirs[job]
                st = json.loads((jdir / "status.json").read_text(encoding="utf-8"))
                if st["state"] != "COMPLETED":
                    raise SystemExit("%s not completed" % job)
                sel = json.loads((jdir / "selected.json").read_text(encoding="utf-8"))
                rows = [l for l in (jdir / "val_predictions.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
                if len(rows) != N_VALIDATION:
                    raise SystemExit("%s has %d validation rows, expected %d" % (job, len(rows), N_VALIDATION))
                model_file = jdir / "model.pt"
                queue = json.loads((jdir / "spec.json").read_text(encoding="utf-8"))["queue"]
                selected[job] = {"model": m, "condition": c, "seed": s, "queue": queue, "selected": sel,
                                 "validation_macro_f1": sel["validation_macro_f1"],
                                 "model_file": model_file.relative_to(ROOT).as_posix(), "model_sha256": _sha(model_file),
                                 "val_predictions": (jdir / "val_predictions.jsonl").relative_to(ROOT).as_posix(),
                                 "val_predictions_sha256": _sha(jdir / "val_predictions.jsonl")}
                scores.append(sel["validation_macro_f1"])
            means[m][c] = float(np.mean(scores))
    return {"time": datetime.now(timezone.utc).isoformat(), "exploratory": True,
            "registration": "supplement_v1_addendum12.md", "implementation_note": "runs/round3/X10/implementation_note.md",
            "validation_only": True, "conditions": {"primary": "full, T = 16", "S4": "natural visibility, T = 16"},
            "selected": selected, "seed_mean_validation_macro_f1": means,
            "train_runs": {r.relative_to(ROOT).as_posix(): _sha(r / "FILES.sha256") for r in runs},
            "code_commit": _git_head()}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True)
    args = ap.parse_args(argv)
    closed.enforce()
    if OUT.exists():
        raise SystemExit("%s exists" % OUT)
    out = build(args.run)
    OUT.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    digest = _sha(OUT)
    OUT_SHA.write_text("%s  %s\n" % (digest, OUT.name), encoding="utf-8", newline="\n")
    print(json.dumps({"seed_mean_validation_macro_f1": out["seed_mean_validation_macro_f1"],
                      "selection_sha256": digest,
                      "per_job": {j: round(v["validation_macro_f1"], 4) for j, v in out["selected"].items()}}, indent=1))


if __name__ == "__main__":
    main()
