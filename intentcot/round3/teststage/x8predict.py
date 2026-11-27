"""X8 test-map and planner-shift predictions (X8 implementation note section 8), after selection_x8.json is committed.

    .venv/x7/Scripts/python.exe -m intentcot.round3.teststage.x8predict

Loads each selected X8 model (SHA-checked against the committed selection file; vendored blobs and the stand-in scan
checked), re-scores the validation maps on the RTX 5060 and stops unless at most 12 of 2,400 predictions changed, and
only then predicts, without refit: primary-condition models on the primary test features and SH1-SH3,
natural-visibility models on the natural test features; same loader / encoding as the A4 test predictions
(predict.load_features, small.data.encode(arr, "gru")). Writes runs/round3/X8/predictions/{test_primary,test_S4,
shift/<SH>}/<job>.jsonl and runs/round3/X8/predictions_manifest_gpu.json. Only the jobs trained on the desktop (queue
"gpu"); the jobs trained on mu72 (queue "gpu_mu72") are re-scored and predicted on mu72 (implementation note supplement 2).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
import subprocess

from intentcot.round3 import closed
from intentcot.round3.features import LABELS
from intentcot.round3.small import data as D
from intentcot.round3.teststage import gate as G
from intentcot.round3.teststage import predict as P
from intentcot.round3.teststage import x3metrics as X3M
from intentcot.round3.teststage.x7predict import FEATURE_FILES, rescore_check

ROOT = closed.ROOT
SELECTION = ROOT / "runs/round3/selection/selection_x8.json"
OUT = ROOT / "runs/round3/X8/predictions"
MANIFEST_OUT = ROOT / "runs/round3/X8/predictions_manifest_gpu.json"
QUEUE = "gpu"
DATA = ROOT / "data/intent/round3_features_v1"
TOLERANCE = 12


def rows_for(kind, model, arr, device):
    from intentcot.round3.x8 import infer as XI
    seq, static = D.encode(arr, "gru")
    pred = XI.predict(kind, model, seq, static, device=device)
    return [{"sample_id": str(s), "label": LABELS[int(l)], "pred": LABELS[int(p)]}
            for s, l, p in zip(arr["sample_id"], arr["label"], pred)]


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    closed.enforce(G.TEST_GUARD)
    if not X3M._committed(SELECTION):
        raise SystemExit("selection_x8.json must be committed first")
    if MANIFEST_OUT.exists():
        raise SystemExit("%s exists" % MANIFEST_OUT)
    sel = json.loads(SELECTION.read_text(encoding="utf-8"))
    jobs = sorted(j for j, s in sel["selected"].items() if s["queue"] == QUEUE)
    for job in jobs:
        s = sel["selected"][job]
        if P.sha256(ROOT / s["model_file"]) != s["model_sha256"]:
            raise SystemExit("STOP: model file of %s differs from selection_x8.json" % job)
        if P.sha256(ROOT / s["val_predictions"]) != s["val_predictions_sha256"]:
            raise SystemExit("STOP: validation predictions of %s differ from selection_x8.json" % job)
    import torch
    torch.set_num_threads(1)
    from intentcot.round3.x8 import infer as XI
    from intentcot.round3.x8 import job as XJ
    from intentcot.round3.x8 import vendor_loader as VL
    problems = VL.check_blobs()
    if problems:
        raise SystemExit("STOP: " + "; ".join(problems))
    XJ.deterministic_gpu()
    device = "cuda"
    models, rescored = {}, {}
    for job in jobs:
        s = sel["selected"][job]
        kind, model = XI.load((ROOT / s["model_file"]).parent)
        if kind != s["model"]:
            raise SystemExit("STOP: %s model kind %s" % (job, kind))
        va, s_va, c_va = XJ.inputs(DATA, "validation", s["condition"])
        rows = [json.loads(l) for l in (ROOT / s["val_predictions"]).read_text(encoding="utf-8").splitlines() if l.strip()]
        rescored[job] = rescore_check(job, va["sample_id"], XI.predict(kind, model, s_va, c_va, device=device), rows,
                                      TOLERANCE)
        models[job] = (kind, model, s["condition"])
        print(job, "validation re-score changed", rescored[job], flush=True)
    manifest = json.loads((ROOT / "runs/round3/R3-05/test_features_manifest.json").read_text(encoding="utf-8"))
    for rel in FEATURE_FILES:
        if P.sha256(ROOT / "data/intent" / rel) != manifest["files_sha256"][rel]:
            raise SystemExit("STOP: feature file changed: %s" % rel)
    arrays = {"primary": {"test_primary": P.load_features("test", "full_T16")},
              "S4": {"test_S4": P.load_features("test", "natural_T16")}}
    arrays["primary"].update({"shift/%s" % sh: P.load_features("shift", "full_T16", sh) for sh in P.SHIFTS})
    files = {}
    for job, (kind, model, cond) in models.items():
        for where, arr in arrays[cond].items():
            path = OUT / where / (job + ".jsonl")
            if path.exists():
                raise SystemExit("%s exists" % path)
            P._write_rows(path, rows_for(kind, model, arr, device))
            files["%s/%s.jsonl" % (where, job)] = P.sha256(path)
        print(job, flush=True)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    MANIFEST_OUT.write_text(json.dumps(
        {"time": datetime.now(timezone.utc).isoformat(), "queue": QUEUE, "device": device, "code_commit": commit,
         "selection_x8_sha256": P.sha256(SELECTION), "validation_rescore_changed": rescored, "tolerance": TOLERANCE,
         "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
         "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"), "files_sha256": files}, indent=1) + "\n",
        encoding="utf-8", newline="\n")
    print(json.dumps({"files": len(files)}))


if __name__ == "__main__":
    main()
