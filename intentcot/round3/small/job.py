"""One R3-02 job on one CPU thread: one arm x condition (x seed), validation-only selection.

Writes status.json, config.json, trace.json, selected.json, val_predictions.jsonl, timing.json and the
selected model (model.joblib for sklearn estimators and scalers, model.pt for the GRU) into a new job
directory. Usage: python -m intentcot.round3.small.job --spec <job dir>/spec.json
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np

from intentcot.round3 import closed
from intentcot.round3.small import data as D
from intentcot.round3.small import models as M

LABELS = ("gain_height", "occupy_high", "exposed_approach", "open_flank", "hold_choke", "break_contact")
ENCODING = {"A2": "lr", "A3": "mlp", "A4": "gru", "A5": "vis"}


def _now():
    return datetime.now(timezone.utc).isoformat()


def _write(path, value):
    Path(path).write_text(json.dumps(value, indent=1, default=float) + "\n", encoding="utf-8", newline="\n")


def _fit(spec):
    arm, condition, seed = spec["arm"], spec["condition"], int(spec["seed"])
    if arm == "A6":
        out = {}
        for c in D.CONDITIONS:
            tr, va = D.load(spec["data_dir"], "train", c), D.load(spec["data_dir"], "validation", c)
            out[c] = (M.prior(tr["label"], va["label"]), va)
        return out
    if arm == "A5" and condition != "S4":
        raise ValueError("A5 is defined for the natural-view condition S4 only")
    tr, va = D.load(spec["data_dir"], "train", condition), D.load(spec["data_dir"], "validation", condition)
    kind = ENCODING[arm]
    if kind == "gru":
        (s_tr, c_tr), (s_va, c_va) = D.encode(tr, "gru"), D.encode(va, "gru")
        res = M.fit_gru(s_tr, c_tr, tr["label"], s_va, c_va, va["label"], seed,
                        max_epochs=spec.get("max_epochs") or M.GRU_MAX_EPOCHS,
                        patience=spec.get("patience") or M.GRU_PATIENCE,
                        hidden_grid=tuple(spec.get("gru_hidden") or M.GRU_HIDDEN))
    elif kind == "mlp":
        res = M.fit_mlp(D.encode(tr, kind), tr["label"], D.encode(va, kind), va["label"], seed,
                        max_epochs=spec.get("max_epochs") or M.MLP_MAX_EPOCHS,
                        patience=spec.get("patience") or M.MLP_PATIENCE)
    else:
        res = M.fit_lr(D.encode(tr, kind), tr["label"], D.encode(va, kind), va["label"], seed)
    return {condition: (res, va)}


def run_job(spec):
    out = Path(spec["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    if (out / "status.json").exists():
        raise FileExistsError("job directory already used: %s" % out)
    status = {"job_id": spec["job_id"], "arm": spec["arm"], "condition": spec["condition"], "seed": spec["seed"],
              "state": "RUNNING", "started": _now(), "pid": os.getpid()}
    _write(out / "status.json", status)
    _write(out / "config.json", {k: v for k, v in spec.items() if k != "out_dir"})
    t0 = time.time()
    try:
        results = _fit(spec)
        trace, selected = {}, {}
        with (out / "val_predictions.jsonl").open("x", encoding="utf-8", newline="\n") as f:
            for c, (res, va) in results.items():
                trace[c], selected[c] = res["trace"], res["selected"]
                for i, sid in enumerate(va["sample_id"]):
                    row = {"condition": c, "sample_id": str(sid), "label": LABELS[int(va["label"][i])],
                           "pred": LABELS[int(res["val_pred"][i])]}
                    if res["val_proba"] is not None:
                        row["proba"] = [round(float(x), 6) for x in res["val_proba"][i]]
                    f.write(json.dumps(row) + "\n")
                if res["model"] is not None:
                    if spec["arm"] == "A4":
                        import torch
                        torch.save(res["model"], out / "model.pt")
                    else:
                        import joblib
                        joblib.dump(res["model"], out / "model.joblib")
        _write(out / "trace.json", trace if spec["arm"] == "A6" else trace[spec["condition"]])
        _write(out / "selected.json", selected if spec["arm"] == "A6" else selected[spec["condition"]])
        status.update(state="COMPLETED", finished=_now())
    except Exception as error:
        status.update(state="FAILED", finished=_now(), error="%s: %s" % (type(error).__name__, error),
                      traceback=traceback.format_exc())
    _write(out / "timing.json", {"seconds": time.time() - t0})
    _write(out / "status.json", status)
    return status


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", required=True)
    args = ap.parse_args()
    closed.enforce()
    try:
        import torch
        torch.set_num_threads(1)
    except ImportError:
        pass
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        status = run_job(json.loads(Path(args.spec).read_text(encoding="utf-8")))
    print(json.dumps({k: status[k] for k in ("job_id", "state")}), flush=True)
    sys.exit(0 if status["state"] == "COMPLETED" else 1)


if __name__ == "__main__":
    main()
