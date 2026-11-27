"""One X10 job: X10-MM or X10-MN x condition (primary or S4) x seed, validation-only selection.

    python -m intentcot.round3.x10.job --spec <job dir>/spec.json
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
import traceback

from intentcot.round3 import closed
from intentcot.round3.features import LABELS
from intentcot.round3.x7 import job as XJ7

ROOT = closed.ROOT
MODELS = ("X10-MM", "X10-MN")
QUEUE = {"X10-MM": "gpu", "X10-MN": "gpu"}
CONDITIONS = XJ7.CONDITIONS
inputs = XJ7.inputs
deterministic_gpu = XJ7.deterministic_gpu
_now, _write = XJ7._now, XJ7._write


def device_for(spec):
    return spec.get("device") or "cuda"


def _fit(spec):
    from intentcot.round3.x10 import models as XM
    seed, cond, model = int(spec["seed"]), spec["condition"], spec["model"]
    tr, s_tr, c_tr = inputs(spec["data_dir"], "train", cond)
    va, s_va, c_va = inputs(spec["data_dir"], "validation", cond)
    args = (s_tr, c_tr, tr["label"], s_va, c_va, va["label"], seed)
    if model == "X10-MM":
        kw = {k: spec[k] for k in ("max_epochs", "patience", "n_folds") if spec.get(k)}
        if spec.get("cnn_grid"):
            kw["cnn_grid"] = tuple(spec["cnn_grid"])
        if spec.get("meta_grid"):
            kw["meta_grid"] = tuple(spec["meta_grid"])
        return XM.fit_mm(*args, device=device_for(spec), **kw), va
    kw = {k: spec[k] for k in ("max_epochs", "patience") if spec.get(k)}
    if spec.get("grid"):
        kw["grid"] = tuple(spec["grid"])
    return XM.fit_mn(*args, device=device_for(spec), **kw), va


def run_job(spec):
    if spec["model"] not in MODELS:
        raise ValueError("not an X10 model: %r" % spec["model"])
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
        _write(out / "selected.json", dict(res["selected"], torch=torch.__version__, device=device_for(spec)))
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
    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    closed.enforce()
    import torch
    torch.set_num_threads(1)
    if device_for(spec) == "cuda":
        deterministic_gpu()
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        status = run_job(spec)
    print(json.dumps({k: status[k] for k in ("job_id", "state")}), flush=True)
    sys.exit(0 if status["state"] == "COMPLETED" else 1)


if __name__ == "__main__":
    main()
