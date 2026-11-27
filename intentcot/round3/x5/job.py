"""One X5 job on one CPU thread: one model (X5-TF or X5-MR) x seed, primary condition, validation-only selection.

    python -m intentcot.round3.x5.job --spec <job dir>/spec.json

Writes status.json, config.json, trace.json, selected.json, val_predictions.jsonl, timing.json and the selected model
(model.pt for X5-TF, model.joblib for X5-MR) into a new job directory. Training reads train / validation only.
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

from intentcot.round3 import closed
from intentcot.round3.features import LABELS
from intentcot.round3.small import data as D

ROOT = closed.ROOT
VENDOR = ROOT / ".venv" / "x5_vendor"
CONDITION = "primary"
MODELS = ("X5-TF", "X5-MR")


def _now():
    return datetime.now(timezone.utc).isoformat()


def _write(path, value):
    Path(path).write_text(json.dumps(value, indent=1, default=float) + "\n", encoding="utf-8", newline="\n")


def inputs(data_dir, split):
    """The A4 inputs (small/job.py): small.data.load + encode(arr, "gru") for the primary condition."""
    arr = D.load(data_dir, split, CONDITION)
    seq, static = D.encode(arr, "gru")
    return arr, seq, static


def add_vendor():
    if str(VENDOR) not in sys.path:
        sys.path.insert(0, str(VENDOR))


def _fit(spec):
    from intentcot.round3.x5 import models as XM
    seed = int(spec["seed"])
    tr, s_tr, c_tr = inputs(spec["data_dir"], "train")
    va, s_va, c_va = inputs(spec["data_dir"], "validation")
    if spec["model"] == "X5-TF":
        kw = {k: spec[k] for k in ("max_epochs", "patience") if spec.get(k)}
        if spec.get("grid"):
            kw["grid"] = tuple(spec["grid"])
        return XM.fit_tf(s_tr, c_tr, tr["label"], s_va, c_va, va["label"], seed, **kw), va, None
    if spec["model"] == "X5-MR":
        add_vendor()
        versions = XM.check_mr_versions() if spec.get("check_versions", True) else None
        kw = {"alphas": tuple(spec["alphas"])} if spec.get("alphas") else {}
        return XM.fit_mr(s_tr, c_tr, tr["label"], s_va, c_va, va["label"], seed, **kw), va, versions
    raise ValueError("unknown X5 model %r" % spec["model"])


def run_job(spec):
    out = Path(spec["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    if (out / "status.json").exists():
        raise FileExistsError("job directory already used: %s" % out)
    status = {"job_id": spec["job_id"], "model": spec["model"], "seed": spec["seed"], "state": "RUNNING",
              "started": _now(), "pid": os.getpid()}
    _write(out / "status.json", status)
    _write(out / "config.json", {k: v for k, v in spec.items() if k != "out_dir"})
    t0 = time.time()
    try:
        res, va, versions = _fit(spec)
        with (out / "val_predictions.jsonl").open("x", encoding="utf-8", newline="\n") as f:
            for i, sid in enumerate(va["sample_id"]):
                row = {"condition": CONDITION, "sample_id": str(sid), "label": LABELS[int(va["label"][i])],
                       "pred": LABELS[int(res["val_pred"][i])]}
                if res["val_proba"] is not None:
                    row["proba"] = [round(float(x), 6) for x in res["val_proba"][i]]
                f.write(json.dumps(row) + "\n")
        if spec["model"] == "X5-TF":
            import torch
            torch.save(res["model"], out / "model.pt")
        else:
            import joblib
            joblib.dump(res["model"], out / "model.joblib")
        _write(out / "trace.json", res["trace"])
        _write(out / "selected.json", dict(res["selected"], library_versions=versions))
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
    import torch
    torch.set_num_threads(1)
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        status = run_job(json.loads(Path(args.spec).read_text(encoding="utf-8")))
    print(json.dumps({k: status[k] for k in ("job_id", "state")}), flush=True)
    sys.exit(0 if status["state"] == "COMPLETED" else 1)


if __name__ == "__main__":
    main()
