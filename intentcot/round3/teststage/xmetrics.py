"""Exploratory X1 / X2 tables (supplement_v1_addendum4 section 4), after both X selection files are committed.

    python -m intentcot.round3.teststage.xmetrics --x1-run <returned X1 test run> --x2-run <returned X2 test run>

X1: 0.5B, 1.5B, 7B (A1) and A4 on the three test maps (seed means), pooled, minus A4 with the paired arena- and
episode-cluster bootstrap of addendum 3 (default_rng(20261031), 10,000). X2: pooled macro-F1 at T = 2, 4, 8, 16 for
A1 and A2-A4, O1, O2 (T = 8 / 16 A1 are S5 / primary; the rest from test_results.json).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

from intentcot.round3 import closed
from intentcot.round3.teststage import metrics as MT

ROOT = closed.ROOT
OUT = ROOT / "runs/round3/X1"
SEEDS = (0, 1, 2)


def scale_table(index, arms, B=MT.B):
    ep, ar = MT.units(index, "episode"), MT.units(index, "arena")
    W_ep, W_ar = MT.boot_weights(ep, B), MT.boot_weights(ar, B)
    table = {}
    for name, pl in arms.items():
        per = MT._per_map(index, pl)
        row = {m: float(np.mean(per[m])) for m in MT.TEST_MAPS}
        row["pooled"] = float(np.mean(per["pooled"]))
        row["per_seed_pooled"] = per["pooled"]
        if name != "A4":
            d_ar = MT.difference(index, pl, arms["A4"], ar, W_ar)
            d_ep = MT.difference(index, pl, arms["A4"], ep, W_ep)
            row["minus_A4"] = {"estimate": d_ar["estimate"], "arena_ci": d_ar["ci"], "episode_ci": d_ep["ci"]}
        table[name] = row
    return table


def _preds(run, job):
    return MT._preds(Path(run) / "jobs" / job / "scores" / "test.jsonl")


def early_table(index, x2_preds, res):
    """x2_preds: {2: [seed preds], 4: [seed preds]}; res: test_results.json arms (T = 8 / 16 A1 are S5 / primary)."""
    x2 = {}
    for T, cond in ((2, "T2"), (4, "T4"), (8, "S5"), (16, "primary")):
        row = {}
        if T in (2, 4):
            pl = x2_preds[T]
            row["A1"] = {"pooled": float(np.mean([MT.point(index, p)["macro_f1"] for p in pl])),
                         "per_seed": [MT.point(index, p)["macro_f1"] for p in pl],
                         "unambiguous": float(np.mean([MT.point(index, p, [not r["ambiguous"] for r in index])["macro_f1"] for p in pl]))}
        else:
            row["A1"] = {"pooled": res[cond]["all"]["A1"]["pooled"]["mean"], "per_seed": res[cond]["all"]["A1"]["pooled"]["per_seed"]}
        for arm in ("A2", "A3", "A4", "O1", "O2"):
            row[arm] = {"pooled": res[cond]["all"][arm]["pooled"]["mean"]}
        x2["T%d" % T] = row
    return x2


def _run(x1_run, x2_run):
    from intentcot.round3.teststage import gate as G
    closed.enforce(G.TEST_GUARD)
    index = MT.load_index(MT.FEAT / "test_index.jsonl")
    for run in (x1_run, x2_run):
        if run is None:
            continue
        st = json.loads((Path(run) / "run_status.json").read_text(encoding="utf-8"))
        if st["state"] != "COMPLETED" or st["failed"]:
            raise SystemExit("run not completed: %s" % run)
        for p in sorted(Path(run).glob("jobs/*/scores/test.jsonl")):
            MT.check_labels(index, p)
    out = {}
    if x1_run is not None:
        A, _ = MT.arms_test()
        arms = {"0.5B": [_preds(x1_run, "X1_0.5B_s%d" % s) for s in SEEDS],
                "1.5B": [_preds(x1_run, "X1_1.5B_s%d" % s) for s in SEEDS],
                "7B": A["primary"]["A1"], "A4": A["primary"]["A4"]}
        out["X1_scale"] = scale_table(index, arms)
    res = json.loads((MT.R5 / "test_results.json").read_text(encoding="utf-8"))["arms"]
    out["X2_early"] = early_table(index, {T: [_preds(x2_run, "X2_T%d_s%d" % (T, s)) for s in SEEDS] for T in (2, 4)}, res)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--x1-run", default=None, help="omit to write only the X2 table (x2_results.json)")
    ap.add_argument("--x2-run", required=True)
    args = ap.parse_args(argv)
    tables = _run(args.x1_run, args.x2_run)
    out = {"time": datetime.now(timezone.utc).isoformat(), "exploratory": True,
           "post_hoc": "designed after the test results (8248256)", "registration": "supplement_v1_addendum4.md",
           "bootstrap": {"B": MT.B, "seed": MT.BOOT_SEED}, "inputs": {"x1_run": args.x1_run, "x2_run": args.x2_run}}
    out.update(tables)
    name = "x_results.json" if args.x1_run is not None else "x2_results.json"
    (OUT / name).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    brief = {}
    if "X1_scale" in tables:
        brief["X1"] = {k: round(v["pooled"], 4) for k, v in tables["X1_scale"].items()}
    brief["X2"] = {T: {a: round(v["pooled"], 4) for a, v in row.items()} for T, row in tables["X2_early"].items()}
    print(json.dumps(brief, indent=1))


if __name__ == "__main__":
    main()
