"""One X6 job on one CPU thread: one model (X6-ID or X6-TG) x condition (primary or S4) x seed, validation-only selection.

    python -m intentcot.round3.x6.job --spec <job dir>/spec.json

Writes status.json, config.json, trace.json, selected.json, val_predictions.jsonl, timing.json and model.pt into a new
job directory. Training reads train / validation only (small.data.load_file refuses test files).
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
MODELS = ("X6-ID", "X6-TG")
CONDITIONS = ("primary", "S4")


def _now():
    return datetime.now(timezone.utc).isoformat()


def _write(path, value):
    Path(path).write_text(json.dumps(value, indent=1, default=float) + "\n", encoding="utf-8", newline="\n")


def inputs(data_dir, split, condition):
    """The A4 inputs (small/job.py): small.data.load + encode(arr, "gru")."""
    if condition not in CONDITIONS:
        raise ValueError("X6 conditions are primary and S4, not %r" % condition)
    arr = D.load(data_dir, split, condition)
    seq, static = D.encode(arr, "gru")
    return arr, seq, static


def _fit(spec):
    from intentcot.round3.x6 import models as XM
    seed, cond = int(spec["seed"]), spec["condition"]
    tr, s_tr, c_tr = inputs(spec["data_dir"], "train", cond)
    va, s_va, c_va = inputs(spec["data_dir"], "validation", cond)
    grid = tuple(spec["grid"]) if spec.get("grid") else None
    if spec["model"] == "X6-ID":
        kw = {k: spec[k] for k in ("max_epochs", "patience") if spec.get(k)}
        if grid:
            kw["grid"] = grid
        return XM.fit_id(s_tr, c_tr, tr["label"], s_va, c_va, va["label"], seed, **kw), va
    if spec["model"] == "X6-TG":
        kw = {"epochs": spec["epochs"]} if spec.get("epochs") else {}
        if grid:
            kw["grid"] = grid
        return XM.fit_tg(s_tr, c_tr, tr["label"], s_va, c_va, va["label"], seed, **kw), va
    raise ValueError("unknown X6 model %r" % spec["model"])


def run_job(spec):
    out = Path(spec["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    if (out / "status.json").exists():
        raise FileExistsError("job directory already used: %s" % out)
    status = {"job_id": spec["job_id"], "model": spec["model"], "condition": spec["condition"], "seed": spec["seed"],
              "state": "RUNNING", "started": _now(), "pid": os.getpid()}
    _write(out / "status.json", status)
    _write(out / "config.json", {k: v for k, v in spec.items() if k != "out_dir"})
    t0 = time.time()
    try:
        import torch
        res, va = _fit(spec)
        with (out / "val_predictions.jsonl").open("x", encoding="utf-8", newline="\n") as f:
            for i, sid in enumerate(va["sample_id"]):
                f.write(json.dumps({"condition": spec["condition"], "sample_id": str(sid), "label": LABELS[int(va["label"][i])],
                                    "pred": LABELS[int(res["val_pred"][i])],
                                    "proba": [round(float(x), 6) for x in res["val_proba"][i]]}) + "\n")
        torch.save(res["model"], out / "model.pt")
        _write(out / "trace.json", res["trace"])
        _write(out / "selected.json", dict(res["selected"], torch=torch.__version__))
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
