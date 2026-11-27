"""X10 test-map and planner-shift predictions (supplement_v1_addendum12), after selection_x10.json is frozen.

    python -m intentcot.round3.teststage.x10predict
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
from intentcot.round3.teststage.x7predict import FEATURE_FILES, rescore_check

ROOT = closed.ROOT
SELECTION = ROOT / "runs/round3/selection/selection_x10.json"
SELECTION_SHA = ROOT / "runs/round3/selection/selection_x10.sha256"
OUT = ROOT / "runs/round3/X10/predictions"
MANIFEST_OUT = ROOT / "runs/round3/X10/predictions_manifest.json"
DATA = ROOT / "data/intent/round3_features_v1"
TOLERANCE = 12


def _git_head():
    try:
        r = subprocess.run(["git", "-c", "safe.directory=%s" % ROOT.as_posix(), "rev-parse", "HEAD"],
                           cwd=ROOT, capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else "unknown"
    except FileNotFoundError:
        return "unknown"


def check_selection_frozen():
    if not SELECTION.is_file() or not SELECTION_SHA.is_file():
        raise SystemExit("selection_x10.json and selection_x10.sha256 must exist first")
    expected = SELECTION_SHA.read_text(encoding="utf-8").strip().split()[0]
    actual = P.sha256(SELECTION)
    if actual != expected:
        raise SystemExit("STOP: selection_x10.json SHA differs from selection_x10.sha256")
    return actual


def rows_for(kind, model, arr, device):
    from intentcot.round3.x10 import infer as XI
    seq, static = D.encode(arr, "gru")
    pred = XI.predict(kind, model, seq, static, device=device)
    return [{"sample_id": str(s), "label": LABELS[int(l)], "pred": LABELS[int(p)]}
            for s, l, p in zip(arr["sample_id"], arr["label"], pred)]


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    closed.enforce(G.TEST_GUARD)
    sel_sha = check_selection_frozen()
    if MANIFEST_OUT.exists():
        raise SystemExit("%s exists" % MANIFEST_OUT)
    sel = json.loads(SELECTION.read_text(encoding="utf-8"))
    if not sel.get("validation_only"):
        raise SystemExit("STOP: selection_x10.json is not validation_only")
    jobs = sorted(sel["selected"])
    for job in jobs:
        s = sel["selected"][job]
        if P.sha256(ROOT / s["model_file"]) != s["model_sha256"]:
            raise SystemExit("STOP: model file of %s differs from selection_x10.json" % job)
        if P.sha256(ROOT / s["val_predictions"]) != s["val_predictions_sha256"]:
            raise SystemExit("STOP: validation predictions of %s differ from selection_x10.json" % job)
    import torch
    torch.set_num_threads(1)
    from intentcot.round3.x10 import infer as XI
    from intentcot.round3.x10 import job as XJ
    XJ.deterministic_gpu()
    device = "cuda" if torch.cuda.is_available() else "cpu"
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
    MANIFEST_OUT.write_text(json.dumps(
        {"time": datetime.now(timezone.utc).isoformat(), "device": device, "code_commit": _git_head(),
         "selection_x10_sha256": sel_sha, "validation_rescore_changed": rescored, "tolerance": TOLERANCE,
         "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
         "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"), "files_sha256": files}, indent=1) + "\n",
        encoding="utf-8", newline="\n")
    print(json.dumps({"files": len(files)}))


if __name__ == "__main__":
    main()
