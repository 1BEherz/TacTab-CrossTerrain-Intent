"""X6 test-map and planner-shift predictions (implementation_note.md section 6), after selection_x6.json is committed.

    python -m intentcot.round3.teststage.x6predict

Loads each selected X6 model (SHA-checked against the committed selection file), re-scores the validation maps and
stops unless every prediction equals the stored one, and only then predicts, without refit: primary-condition models on
the primary test features and SH1-SH3, natural-visibility models on the natural test features; same loader / encoding as
the A4 test predictions (predict.load_features, small.data.encode(arr, "gru")). Writes
runs/round3/X6/predictions/{test_primary,test_S4,shift/<SH>}/<job>.jsonl and predictions_manifest.json.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import subprocess

from intentcot.round3 import closed
from intentcot.round3.features import LABELS
from intentcot.round3.small import data as D
from intentcot.round3.teststage import gate as G
from intentcot.round3.teststage import predict as P
from intentcot.round3.teststage import x3metrics as X3M

ROOT = closed.ROOT
SELECTION = ROOT / "runs/round3/selection/selection_x6.json"
OUT = ROOT / "runs/round3/X6/predictions"
DATA = ROOT / "data/intent/round3_features_v1"
FEATURE_FILES = (("round3_features_v1/test_full_T16.npz", "round3_features_v1/test_natural_T16.npz",
                  "round3_features_v1/test_index.jsonl")
                 + tuple("round3_shift_features_v1/shift_%s_full_T16%s" % (sh, ext) for sh in P.SHIFTS
                         for ext in (".npz", "_index.jsonl")))


def rescore_check(job, sample_ids, pred, rows):
    """STOP unless the re-scored validation predictions equal the stored ones, row by row and in the same order."""
    if [str(s) for s in sample_ids] != [r["sample_id"] for r in rows]:
        raise SystemExit("STOP: %s validation sample order differs from val_predictions.jsonl" % job)
    changed = sum(LABELS[int(p)] != r["pred"] for p, r in zip(pred, rows))
    if changed:
        raise SystemExit("STOP: %s re-scored validation differs in %d predictions" % (job, changed))
    return 0


def rows_for(kind, model, arr):
    from intentcot.round3.x6 import infer as XI
    seq, static = D.encode(arr, "gru")
    pred = XI.predict(kind, model, seq, static)
    return [{"sample_id": str(s), "label": LABELS[int(l)], "pred": LABELS[int(p)]}
            for s, l, p in zip(arr["sample_id"], arr["label"], pred)]


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    closed.enforce(G.TEST_GUARD)
    if not X3M._committed(SELECTION):
        raise SystemExit("selection_x6.json must be committed first")
    if OUT.exists():
        raise SystemExit("%s exists" % OUT)
    sel = json.loads(SELECTION.read_text(encoding="utf-8"))
    for job, s in sel["selected"].items():
        if P.sha256(ROOT / s["model_file"]) != s["model_sha256"]:
            raise SystemExit("STOP: model file of %s differs from selection_x6.json" % job)
        if P.sha256(ROOT / s["val_predictions"]) != s["val_predictions_sha256"]:
            raise SystemExit("STOP: validation predictions of %s differ from selection_x6.json" % job)
    import torch
    torch.set_num_threads(1)
    from intentcot.round3.x6 import infer as XI
    from intentcot.round3.x6 import job as XJ
    models, rescored = {}, {}
    for job in sorted(sel["selected"]):
        s = sel["selected"][job]
        kind, model = XI.load((ROOT / s["model_file"]).parent)
        if kind != s["model"]:
            raise SystemExit("STOP: %s model kind %s" % (job, kind))
        va, s_va, c_va = XJ.inputs(DATA, "validation", s["condition"])
        rows = [json.loads(l) for l in (ROOT / s["val_predictions"]).read_text(encoding="utf-8").splitlines() if l.strip()]
        rescored[job] = rescore_check(job, va["sample_id"], XI.predict(kind, model, s_va, c_va), rows)
        models[job] = (kind, model, s["condition"])
    print(json.dumps({"validation_rescore_changed": rescored}), flush=True)
    manifest = json.loads((ROOT / "runs/round3/R3-05/test_features_manifest.json").read_text(encoding="utf-8"))
    for rel in FEATURE_FILES:
        if P.sha256(ROOT / "data/intent" / rel) != manifest["files_sha256"][rel]:
            raise SystemExit("STOP: feature file changed: %s" % rel)
    arrays = {"primary": {"test_primary": P.load_features("test", "full_T16")},
              "S4": {"test_S4": P.load_features("test", "natural_T16")}}
    arrays["primary"].update({"shift/%s" % sh: P.load_features("shift", "full_T16", sh) for sh in P.SHIFTS})
    for job, (kind, model, cond) in models.items():
        for where, arr in arrays[cond].items():
            P._write_rows(OUT / where / (job + ".jsonl"), rows_for(kind, model, arr))
        print(job, flush=True)
    files = {p.relative_to(OUT).as_posix(): P.sha256(p) for p in sorted(OUT.rglob("*.jsonl"))}
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    (OUT.parent / "predictions_manifest.json").write_text(json.dumps(
        {"time": datetime.now(timezone.utc).isoformat(), "code_commit": commit, "selection_x6_sha256": P.sha256(SELECTION),
         "validation_rescore_changed": rescored, "torch": torch.__version__, "files_sha256": files}, indent=1) + "\n",
        encoding="utf-8", newline="\n")
    print(json.dumps({"files": len(files)}))


if __name__ == "__main__":
    main()
