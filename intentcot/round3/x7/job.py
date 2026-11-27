"""One X7 job: one method x condition (primary or S4) x seed, validation-only selection (implementation note section 10).

    python -m intentcot.round3.x7.job --spec <job dir>/spec.json

CPU methods (X7-GR, GM, TN, MT) run on one CPU thread; GPU methods (X7-OF, PF) on the RTX 5060 with the deterministic
settings of implementation note section 3. Writes status.json, config.json, trace.json, selected.json,
val_predictions.jsonl, timing.json and model.pt into a new job directory. Training reads train / validation only
(small.data.load_file refuses test files).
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
MODELS = ("X7-GR", "X7-GM", "X7-TN", "X7-MT", "X7-OF", "X7-PF")
# queues (implementation note supplement 3): desktop CPU, desktop RTX 5060 (X7-OF), mu72 GPU 0 (X7-PF)
QUEUE = {"X7-GR": "cpu", "X7-GM": "cpu", "X7-TN": "cpu", "X7-MT": "cpu", "X7-OF": "gpu", "X7-PF": "pf"}
GPU_MODELS = ("X7-OF", "X7-PF")
CONDITIONS = ("primary", "S4")


def _now():
    return datetime.now(timezone.utc).isoformat()


def _write(path, value):
    Path(path).write_text(json.dumps(value, indent=1, default=float) + "\n", encoding="utf-8", newline="\n")


def inputs(data_dir, split, condition):
    """The A4 inputs (small/job.py): small.data.load + encode(arr, "gru")."""
    if condition not in CONDITIONS:
        raise ValueError("X7 conditions are primary and S4, not %r" % condition)
    arr = D.load(data_dir, split, condition)
    seq, static = D.encode(arr, "gru")
    return arr, seq, static


def device_for(model):
    return "cuda" if model in GPU_MODELS else "cpu"


def deterministic_gpu():
    """Implementation note section 3 (GPU jobs). CUBLAS_WORKSPACE_CONFIG must be set before CUDA is initialised."""
    import torch
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def _fit(spec):
    from intentcot.round3.x7 import models as XM
    seed, cond, model = int(spec["seed"]), spec["condition"], spec["model"]
    tr, s_tr, c_tr = inputs(spec["data_dir"], "train", cond)
    va, s_va, c_va = inputs(spec["data_dir"], "validation", cond)
    args = (s_tr, c_tr, tr["label"], s_va, c_va, va["label"], seed)
    dev = spec.get("device") or device_for(model)
    kw = {k: spec[k] for k in ("max_epochs", "patience", "epochs", "n_pairs", "context_size") if spec.get(k)}
    if spec.get("grid"):
        kw["grid" if model not in ("X7-GM",) else "hidden"] = tuple(spec["grid"])
    if spec.get("libraries"):
        kw["libraries"] = tuple(spec["libraries"])
    if model == "X7-PF":
        from intentcot.round3.x7 import pfn
        return pfn.fit_pf(*args, device=dev, **kw), va
    fit = {"X7-GR": XM.fit_gr, "X7-GM": XM.fit_gm, "X7-TN": XM.fit_tn, "X7-MT": XM.fit_mt, "X7-OF": XM.fit_of}[model]
    return fit(*args, device=dev, **kw), va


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
        _write(out / "selected.json", dict(res["selected"], torch=torch.__version__,
                                           device=spec.get("device") or device_for(spec["model"])))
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
    if device_for(spec["model"]) == "cuda":
        deterministic_gpu()
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        status = run_job(spec)
    print(json.dumps({k: status[k] for k in ("job_id", "state")}), flush=True)
    sys.exit(0 if status["state"] == "COMPLETED" else 1)


if __name__ == "__main__":
    main()
