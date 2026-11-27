"""X7 test-map and planner-shift predictions (X7 implementation note section 12), after selection_x7.json is committed.

    .venv/x7/Scripts/python.exe -m intentcot.round3.teststage.x7predict [--queue cpu|gpu]

Loads each selected X7 model (SHA-checked against the committed selection file; GPT-2 and TabPFN checkpoints SHA-checked),
re-scores the validation maps on the job's own device and stops unless the number of changed predictions is within the
registered tolerance (CPU 0, GPU 12 of 2,400), and only then predicts, without refit: primary-condition models on the
primary test features and SH1-SH3, natural-visibility models on the natural test features; same loader / encoding as the
A4 test predictions (predict.load_features, small.data.encode(arr, "gru")). Writes
runs/round3/X7/predictions/{test_primary,test_S4,shift/<SH>}/<job>.jsonl and predictions_manifest.json (one manifest
section per queue, so the CPU and GPU queues can run separately).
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

ROOT = closed.ROOT
SELECTION = ROOT / "runs/round3/selection/selection_x7.json"
OUT = ROOT / "runs/round3/X7/predictions"
DATA = ROOT / "data/intent/round3_features_v1"
TOLERANCE = {"cpu": 0, "gpu": 12}
FEATURE_FILES = (("round3_features_v1/test_full_T16.npz", "round3_features_v1/test_natural_T16.npz",
                  "round3_features_v1/test_index.jsonl")
                 + tuple("round3_shift_features_v1/shift_%s_full_T16%s" % (sh, ext) for sh in P.SHIFTS
                         for ext in (".npz", "_index.jsonl")))


def rescore_check(job, sample_ids, pred, rows, tolerance=0):
    """STOP unless the re-scored validation predictions equal the stored ones (up to `tolerance` changed rows), in order."""
    if [str(s) for s in sample_ids] != [r["sample_id"] for r in rows]:
        raise SystemExit("STOP: %s validation sample order differs from val_predictions.jsonl" % job)
    changed = sum(LABELS[int(p)] != r["pred"] for p, r in zip(pred, rows))
    if changed > tolerance:
        raise SystemExit("STOP: %s re-scored validation differs in %d predictions (tolerance %d)" % (job, changed, tolerance))
    return changed


def rows_for(kind, model, arr, device):
    from intentcot.round3.x7 import infer as XI
    seq, static = D.encode(arr, "gru")
    pred = XI.predict(kind, model, seq, static, device=device)
    return [{"sample_id": str(s), "label": LABELS[int(l)], "pred": LABELS[int(p)]}
            for s, l, p in zip(arr["sample_id"], arr["label"], pred)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--queue", choices=("cpu", "gpu"), required=True)
    args = ap.parse_args(argv)
    closed.enforce(G.TEST_GUARD)
    if not X3M._committed(SELECTION):
        raise SystemExit("selection_x7.json must be committed first")
    out_manifest = OUT.parent / ("predictions_manifest_%s.json" % args.queue)
    if out_manifest.exists():
        raise SystemExit("%s exists" % out_manifest)
    sel = json.loads(SELECTION.read_text(encoding="utf-8"))
    jobs = sorted(j for j, s in sel["selected"].items() if s["queue"] == args.queue)
    for job in jobs:
        s = sel["selected"][job]
        if P.sha256(ROOT / s["model_file"]) != s["model_sha256"]:
            raise SystemExit("STOP: model file of %s differs from selection_x7.json" % job)
        if P.sha256(ROOT / s["val_predictions"]) != s["val_predictions_sha256"]:
            raise SystemExit("STOP: validation predictions of %s differ from selection_x7.json" % job)
    import torch
    torch.set_num_threads(1)
    from intentcot.round3.x7 import infer as XI
    from intentcot.round3.x7 import job as XJ
    from intentcot.round3.x7 import models as XM
    from intentcot.round3.x7 import pfn
    from intentcot.round3.x7 import vendor_loader as VL
    problems = VL.check_blobs() + ((XM.check_gpt2_files() + pfn.check_checkpoint()) if args.queue == "gpu" else [])
    if problems:
        raise SystemExit("STOP: " + "; ".join(problems))
    if args.queue == "gpu":
        XJ.deterministic_gpu()
    device = "cuda" if args.queue == "gpu" else "cpu"
    models, rescored = {}, {}
    for job in jobs:
        s = sel["selected"][job]
        kind, model = XI.load((ROOT / s["model_file"]).parent)
        if kind != s["model"]:
            raise SystemExit("STOP: %s model kind %s" % (job, kind))
        va, s_va, c_va = XJ.inputs(DATA, "validation", s["condition"])
        rows = [json.loads(l) for l in (ROOT / s["val_predictions"]).read_text(encoding="utf-8").splitlines() if l.strip()]
        rescored[job] = rescore_check(job, va["sample_id"], XI.predict(kind, model, s_va, c_va, device=device), rows,
                                      TOLERANCE[args.queue])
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
    out_manifest.write_text(json.dumps(
        {"time": datetime.now(timezone.utc).isoformat(), "queue": args.queue, "device": device, "code_commit": commit,
         "selection_x7_sha256": P.sha256(SELECTION), "validation_rescore_changed": rescored,
         "tolerance": TOLERANCE[args.queue], "torch": torch.__version__,
         "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"), "files_sha256": files}, indent=1) + "\n",
        encoding="utf-8", newline="\n")
    print(json.dumps({"files": len(files)}))


if __name__ == "__main__":
    main()
