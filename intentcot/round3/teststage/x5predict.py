"""X5 test-map and planner-shift predictions (implementation_note.md section 2.6), after selection_x5.json is committed.

    python -m intentcot.round3.teststage.x5predict

Loads each selected X5 model (SHA-checked against the committed selection file), no refit, and predicts the primary
test features and SH1-SH3 with the same loader / encoding as the A4 test predictions (predict.load_features,
small.data.encode(arr, "gru")). Writes runs/round3/X5/predictions/{test,shift/<SH>}/<job>.jsonl and
predictions_manifest.json.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess

from intentcot.round3 import closed
from intentcot.round3.features import LABELS
from intentcot.round3.small import data as D
from intentcot.round3.teststage import gate as G
from intentcot.round3.teststage import predict as P
from intentcot.round3.teststage import x3metrics as X3M

ROOT = closed.ROOT
SELECTION = ROOT / "runs/round3/selection/selection_x5.json"
OUT = ROOT / "runs/round3/X5/predictions"
FEATURE_FILES = (("round3_features_v1/test_full_T16.npz", "round3_features_v1/test_index.jsonl")
                 + tuple("round3_shift_features_v1/shift_%s_full_T16%s" % (sh, ext) for sh in P.SHIFTS
                         for ext in (".npz", "_index.jsonl")))


def rows_for(kind, model, arr):
    from intentcot.round3.x5 import infer as XI
    seq, static = D.encode(arr, "gru")
    pred = XI.predict(kind, model, seq, static)
    return [{"sample_id": str(s), "label": LABELS[int(l)], "pred": LABELS[int(p)]}
            for s, l, p in zip(arr["sample_id"], arr["label"], pred)]


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    closed.enforce(G.TEST_GUARD)
    if not X3M._committed(SELECTION):
        raise SystemExit("selection_x5.json must be committed first")
    if OUT.exists():
        raise SystemExit("%s exists" % OUT)
    sel = json.loads(SELECTION.read_text(encoding="utf-8"))
    for job, s in sel["selected"].items():
        if P.sha256(ROOT / s["model_file"]) != s["model_sha256"]:
            raise SystemExit("STOP: model file of %s differs from selection_x5.json" % job)
    manifest = json.loads((ROOT / "runs/round3/R3-05/test_features_manifest.json").read_text(encoding="utf-8"))
    for rel in FEATURE_FILES:
        if P.sha256(ROOT / "data/intent" / rel) != manifest["files_sha256"][rel]:
            raise SystemExit("STOP: feature file changed: %s" % rel)
    import torch
    torch.set_num_threads(1)
    from intentcot.round3.x5 import job as XJ
    XJ.add_vendor()
    from intentcot.round3.x5 import infer as XI
    from intentcot.round3.x5 import models as XM
    versions = XM.check_mr_versions()
    arrays = {"test": P.load_features("test", "full_T16")}
    arrays.update({"shift/%s" % sh: P.load_features("shift", "full_T16", sh) for sh in P.SHIFTS})
    for job in sorted(sel["selected"]):
        kind, model = XI.load((ROOT / sel["selected"][job]["model_file"]).parent)
        if kind != sel["selected"][job]["model"]:
            raise SystemExit("STOP: %s model kind %s" % (job, kind))
        for where, arr in arrays.items():
            P._write_rows(OUT / where / (job + ".jsonl"), rows_for(kind, model, arr))
        print(job, flush=True)
    files = {p.relative_to(OUT).as_posix(): P.sha256(p) for p in sorted(OUT.rglob("*.jsonl"))}
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    (OUT.parent / "predictions_manifest.json").write_text(json.dumps(
        {"time": datetime.now(timezone.utc).isoformat(), "code_commit": commit, "selection_x5_sha256": P.sha256(SELECTION),
         "library_versions": versions, "torch": torch.__version__, "files_sha256": files}, indent=1) + "\n",
        encoding="utf-8", newline="\n")
    print(json.dumps({"files": len(files)}))


if __name__ == "__main__":
    main()
