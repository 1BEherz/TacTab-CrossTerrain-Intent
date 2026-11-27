"""Exploratory X4 table (supplement_v1_addendum6 section 4), after selection_x4_long.json is committed.

    python -m intentcot.round3.teststage.x4metrics --x4-run runs/round3/X4/x4_test_01

Rows: X4 (random-init 0.5B, up to 15 epochs with early stopping, selected lr), X3, X1 0.5B + LoRA, A4. Differences
X4 - A4, X4 - 0.5B LoRA, X4 - X3 with the paired arena-cluster bootstrap (default_rng(20261031), 10,000) and the
episode interval. Also the validation seed means per lr, the selected lr, per-seed stop and selected epochs, and the
first epoch whose validation macro-F1 reaches the A4 validation mean (selection_v1 arm_means.primary.A4).
Writes runs/round3/X4/x4_results.json.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess

from intentcot.round3 import closed
from intentcot.round3.teststage import metrics as MT
from intentcot.round3.teststage import x3metrics as X3M

ROOT = closed.ROOT
SEEDS = (0, 1, 2)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--x4-run", required=True)
    args = ap.parse_args(argv)
    from intentcot.round3.teststage import gate as G
    closed.enforce(G.TEST_GUARD)
    for p in (X3M.X4_SELECTION, X3M.SELECTION):
        if not X3M._committed(p):
            raise SystemExit("%s must be committed first" % p)
    sel4 = json.loads(X3M.X4_SELECTION.read_text(encoding="utf-8"))
    sel3 = json.loads(X3M.SELECTION.read_text(encoding="utf-8"))
    a4_val = json.loads(X3M.A4_VALIDATION.read_text(encoding="utf-8"))["arm_means"]["primary"]["A4"]
    run = Path(args.x4_run)
    status = json.loads((run / "run_status.json").read_text(encoding="utf-8"))
    if status["state"] != "COMPLETED" or status["failed"]:
        raise SystemExit("X4 test run not completed")
    index = MT.load_index(MT.FEAT / "test_index.jsonl")
    x4_jobs = sorted(sel4["selected"], key=lambda j: sel4["selected"][j]["seed"])
    x3_jobs = sorted(sel3["selected"], key=lambda j: sel3["selected"][j]["seed"])
    groups = {"X4": [run / "jobs" / j / "scores" / "test.jsonl" for j in x4_jobs],
              "0.5B_scratch": [X3M.X3_TEST / "jobs" / j / "scores" / "test.jsonl" for j in x3_jobs],
              "0.5B_LoRA": [X3M.X1_TEST / "jobs" / ("X1_0.5B_s%d" % s) / "scores" / "test.jsonl" for s in SEEDS]}
    for paths in groups.values():
        for p in paths:
            MT.check_labels(index, p)
    arms = {k: [MT._preds(p) for p in v] for k, v in groups.items()}
    arms["A4"] = [MT._preds(MT.DESK / "test" / ("A4_primary_s%d.jsonl" % s)) for s in SEEDS]
    runs = {j: {"lr": j.split("_lr")[1].split("_s")[0], "epochs_completed": r["epochs_completed"],
                "stopped_early": r["stopped_early"], "selected_epoch": r["selected_epoch"],
                "validation_macro_f1": r["validation_macro_f1"],
                "first_epoch_reaching_A4_validation": X3M.first_epoch_reaching(r["epochs"], a4_val)}
            for j, r in sel4["all_runs"].items()}
    out = {"time": datetime.now(timezone.utc).isoformat(), "exploratory": True,
           "post_hoc": "designed after the X3 results (a3b90a8)", "registration": "supplement_v1_addendum6.md",
           "bootstrap": {"B": MT.B, "seed": MT.BOOT_SEED},
           "validation": {"lr_seed_means": sel4["lr_seed_means"], "selected_lr": sel4["selected_lr"],
                          "A4_validation_mean": a4_val, "runs": runs},
           "valchecks": {j: json.loads((run / "jobs" / j / "valcheck.json").read_text(encoding="utf-8")) for j in x4_jobs},
           "inputs": {"x4_run": X3M.XS_rel(run), "x3_run": X3M.XS_rel(X3M.X3_TEST), "x1_run": X3M.XS_rel(X3M.X1_TEST),
                      "a4": "runs/round3/R3-05/desktop/test/A4_primary_s*.jsonl"},
           "inputs_sha256": {"selection_x4_long": MT._sha(X3M.X4_SELECTION), "selection_x3_scratch": MT._sha(X3M.SELECTION),
                             "x4_files": MT._sha(run / "FILES.sha256"), "x3_files": MT._sha(X3M.X3_TEST / "FILES.sha256"),
                             "x1_files": MT._sha(X3M.X1_TEST / "FILES.sha256"), "test_index": MT._sha(MT.FEAT / "test_index.jsonl")},
           "code_commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()}
    out.update(X3M.table(index, arms, pairs=X3M.PAIRS_X4))
    X3M.X4_OUT.parent.mkdir(parents=True, exist_ok=True)
    X3M.X4_OUT.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"rows": {k: round(v["pooled"], 4) for k, v in out["rows"].items()},
                      "differences": {k: (round(v["estimate"], 4), [round(x, 4) for x in v["arena_ci"]])
                                      for k, v in out["differences"].items()}}, indent=1))


if __name__ == "__main__":
    main()
