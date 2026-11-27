"""Exploratory X3 table (supplement_v1_addendum5 section 6), after selection_x3_scratch.json is committed.

    python -m intentcot.round3.teststage.x3metrics --x3-run runs/round3/X3/x3_test_01

Rows: X3 (random-init 0.5B, full-parameter, selected lr), X1 0.5B + LoRA, A4 - per test map (seed means), pooled,
per-seed pooled. Differences X3 - A4, 0.5B LoRA - A4 and 0.5B LoRA - X3 with the paired arena-cluster bootstrap of
addendum 3 (default_rng(20261031), 10,000) and the episode-cluster interval. Writes runs/round3/X3/x3_results.json.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess

import numpy as np

from intentcot.round3 import closed
from intentcot.round3.teststage import metrics as MT

ROOT = closed.ROOT
OUT = ROOT / "runs/round3/X3/x3_results.json"
SELECTION = ROOT / "runs/round3/selection/selection_x3_scratch.json"
X1_TEST = ROOT / "runs/round3/X1/x1_test_desktop_01"
SEEDS = (0, 1, 2)
PAIRS = (("0.5B_scratch", "A4"), ("0.5B_LoRA", "A4"), ("0.5B_LoRA", "0.5B_scratch"))
PAIRS_X4 = (("X4", "A4"), ("X4", "0.5B_LoRA"), ("X4", "0.5B_scratch"))
X3_TEST = ROOT / "runs/round3/X3/x3_test_01"
X4_OUT = ROOT / "runs/round3/X4/x4_results.json"
X4_SELECTION = ROOT / "runs/round3/selection/selection_x4_long.json"
A4_VALIDATION = ROOT / "runs/round3/selection/selection_v1.json"


def first_epoch_reaching(epochs, threshold):
    """epochs: {"1": {"macro_f1": ...}, ...} -> the first epoch whose validation macro-F1 is at least threshold, else None."""
    for e in sorted(epochs, key=int):
        if epochs[e]["macro_f1"] >= threshold:
            return int(e)
    return None


def table(index, arms, B=MT.B, pairs=PAIRS):
    ep, ar = MT.units(index, "episode"), MT.units(index, "arena")
    W_ep, W_ar = MT.boot_weights(ep, B), MT.boot_weights(ar, B)
    rows = {}
    for name, pl in arms.items():
        per = MT._per_map(index, pl)
        rows[name] = {m: float(np.mean(per[m])) for m in MT.TEST_MAPS}
        rows[name]["pooled"] = float(np.mean(per["pooled"]))
        rows[name]["per_seed_pooled"] = per["pooled"]
    diffs = {}
    for a, b in pairs:
        d_ar = MT.difference(index, arms[a], arms[b], ar, W_ar)
        d_ep = MT.difference(index, arms[a], arms[b], ep, W_ep)
        diffs["%s_minus_%s" % (a, b)] = {"estimate": d_ar["estimate"], "arena_ci": d_ar["ci"], "episode_ci": d_ep["ci"]}
    return {"rows": rows, "differences": diffs}


def _committed(path):
    rel = Path(path).resolve().relative_to(ROOT).as_posix()
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", rel], cwd=ROOT, capture_output=True).returncode == 0
    dirty = subprocess.run(["git", "status", "--porcelain", "--", rel], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return tracked and not dirty


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--x3-run", required=True)
    args = ap.parse_args(argv)
    from intentcot.round3.teststage import gate as G
    closed.enforce(G.TEST_GUARD)
    if not _committed(SELECTION):
        raise SystemExit("selection_x3_scratch.json must be committed first")
    sel = json.loads(SELECTION.read_text(encoding="utf-8"))
    run = Path(args.x3_run)
    status = json.loads((run / "run_status.json").read_text(encoding="utf-8"))
    if status["state"] != "COMPLETED" or status["failed"]:
        raise SystemExit("X3 test run not completed")
    index = MT.load_index(MT.FEAT / "test_index.jsonl")
    x3_jobs = sorted(sel["selected"], key=lambda j: sel["selected"][j]["seed"])
    paths = [run / "jobs" / j / "scores" / "test.jsonl" for j in x3_jobs]
    paths += [X1_TEST / "jobs" / ("X1_0.5B_s%d" % s) / "scores" / "test.jsonl" for s in SEEDS]
    for p in paths:
        MT.check_labels(index, p)
    arms = {"0.5B_scratch": [MT._preds(p) for p in paths[:3]],
            "0.5B_LoRA": [MT._preds(p) for p in paths[3:]],
            "A4": [MT._preds(MT.DESK / "test" / ("A4_primary_s%d.jsonl" % s)) for s in SEEDS]}
    valchecks = {j: json.loads((run / "jobs" / j / "valcheck.json").read_text(encoding="utf-8")) for j in x3_jobs}
    out = {"time": datetime.now(timezone.utc).isoformat(), "exploratory": True,
           "post_hoc": "designed after the test results (8248256) and the X1 / X2 results (9fb1bd7)",
           "registration": "supplement_v1_addendum5.md", "bootstrap": {"B": MT.B, "seed": MT.BOOT_SEED},
           "selected_lr": sel["selected_lr"], "lr_seed_means_validation": sel["lr_seed_means"],
           "selected_runs": sel["selected"], "valchecks": valchecks,
           "inputs": {"x3_run": XS_rel(run), "x1_run": XS_rel(X1_TEST), "a4": "runs/round3/R3-05/desktop/test/A4_primary_s*.jsonl"},
           "inputs_sha256": {"selection_x3_scratch": MT._sha(SELECTION), "x3_files": MT._sha(run / "FILES.sha256"),
                             "x1_files": MT._sha(X1_TEST / "FILES.sha256"), "test_index": MT._sha(MT.FEAT / "test_index.jsonl")},
           "code_commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()}
    out.update(table(index, arms))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"rows": {k: round(v["pooled"], 4) for k, v in out["rows"].items()},
                      "differences": {k: (round(v["estimate"], 4), [round(x, 4) for x in v["arena_ci"]])
                                      for k, v in out["differences"].items()}}, indent=1))


def XS_rel(path):
    return Path(path).resolve().relative_to(ROOT).as_posix()


if __name__ == "__main__":
    main()
