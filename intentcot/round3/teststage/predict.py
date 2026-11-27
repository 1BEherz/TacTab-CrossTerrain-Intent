"""R3-05 desktop predictions on the test maps and the planner-shift set (supplement_v1_addendum3 section 2).

    python -m intentcot.round3.teststage.predict

Small models (R3-02 and R3-04, saved models, no refit), A6 majority, O1 / O2. Outputs
runs/round3/R3-05/desktop/{test,shift/<SH>}/<name>.jsonl and predictions_manifest.json.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from intentcot.round3 import closed
from intentcot.round3 import features as R
from intentcot.round3.small import data as D
from intentcot.round3.supp import fixed as FX
from intentcot.round3.supp import static as ST
from intentcot.round3.teststage import gate as G

ROOT = closed.ROOT
FEAT = ROOT / "data/intent/round3_features_v1"
SUPP = ROOT / "data/intent/round3_supp_features_v1"
SHIFT_FEAT = ROOT / "data/intent/round3_shift_features_v1"
R3_02 = ROOT / "runs/round3/R3-02/small_01/jobs"
R3_04 = ROOT / "runs/round3/R3-04/jobs"
OUT = ROOT / "runs/round3/R3-05/desktop"
FEATURES = {"full_T16": ("full", 16), "full_T8": ("full", 8), "natural_T16": ("natural", 16),
            "full_T2": ("full", 2), "full_T4": ("full", 4)}
COND_FEATURES = {"primary": "full_T16", "S5": "full_T8", "S4": "natural_T16"}
SHIFTS = ("SH1", "SH2", "SH3")
WINDOWS = (16, 8, 4, 2)
LABELS = R.LABELS


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_features(split, feat, shift=None):
    obs, T = FEATURES[feat]
    if split == "shift":
        path = SHIFT_FEAT / ("shift_%s_full_T16.npz" % shift)
    elif T in (2, 4) and split != "test":
        path = SUPP / ("%s_%s_T%d.npz" % (split, obs, T))
    else:
        path = FEAT / ("%s_%s_T%d.npz" % (split, obs, T))
    with np.load(path) as z:
        arr = {k: z[k] for k in ("sample_id", "label", "seq", "patch", "never_seen")}
    arr["obs"] = obs
    return arr


def model_jobs():
    jobs = []
    for d in sorted(R3_02.iterdir()):
        parts = d.name.split("_")
        if parts[0] == "A6":
            continue
        cond = parts[1]
        enc = {"A2": "lr", "A3": "mlp", "A4": "gru", "A5": "vis"}[parts[0]]
        jobs.append({"name": d.name, "dir": d, "arm": parts[0], "encoding": enc, "condition": cond,
                     "features": COND_FEATURES[cond]})
    for d in sorted(R3_04.iterdir()):
        n = d.name
        if n.startswith("A8"):
            jobs.append({"name": n, "dir": d, "arm": n.split("_")[0], "encoding": "a8", "condition": None,
                         "features": "full_T16"})
        elif n.split("_")[0] in ("A2", "A3", "A4") and "_T" in n:
            T = n.split("_")[1]
            jobs.append({"name": n, "dir": d, "arm": n.split("_")[0], "encoding": {"A2": "lr", "A3": "mlp", "A4": "gru"}[n.split("_")[0]],
                         "condition": None, "features": "full_%s" % T})
    for j in jobs:
        j["shift"] = j["features"] == "full_T16"
    return jobs


def _load_model(job):
    if (job["dir"] / "model.pt").is_file():
        import torch
        return torch.load(job["dir"] / "model.pt", weights_only=False)
    import joblib
    return joblib.load(job["dir"] / "model.joblib")


def predict_job(job, arr):
    model = _load_model(job)
    if job["encoding"] == "gru":
        s, c = D.encode(arr, "gru")
        pred = FX.gru_predict(model, s, c)
    else:
        X = ST.encode_a8(arr) if job["encoding"] == "a8" else D.encode(arr, job["encoding"])
        pred = model["estimator"].predict(model["scaler"].transform(X))
    return [{"sample_id": str(s), "label": LABELS[int(l)], "pred": LABELS[int(p)]}
            for s, l, p in zip(arr["sample_id"], arr["label"], pred)]


def prior_rows(arr, majority_index):
    return [{"sample_id": str(s), "label": LABELS[int(l)], "pred": LABELS[int(majority_index)]}
            for s, l in zip(arr["sample_id"], arr["label"])]


def _write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


def _model_task(job):
    closed.enforce(G.TEST_GUARD)
    from threadpoolctl import threadpool_limits
    import torch
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        _write_rows(OUT / "test" / (job["name"] + ".jsonl"), predict_job(job, load_features("test", job["features"])))
        if job["shift"]:
            for sh in SHIFTS:
                _write_rows(OUT / "shift" / sh / (job["name"] + ".jsonl"), predict_job(job, load_features("shift", "full_T16", sh)))
    return job["name"]


def _oracle_task(task):
    closed.enforce(G.TEST_GUARD)
    sys.path[:0] = [str(ROOT / "experiments"), str(ROOT / "tools")]
    import collect_sc2_terrain_function_v2 as C
    import terrain_function_v2_shift as SHM
    from intentcot.round3.supp import oracle as O
    m, _ = C.map_ctx(task["map"], effective=True)
    if task["shift"] is None:
        recs = R.load_split("test", {"test": [task["map"]]}, G.DATA, allow_test=True)
        rows = O.predict_records(m, recs, WINDOWS)
        _write_rows(OUT / "test" / ("oracle_%s.jsonl" % task["map"]), rows)
    else:
        recs = R.load_split("test", {"test": [task["map"]]}, G.SHIFT_DATA / task["shift"], allow_test=True)
        rows = O.predict_records(m, recs, (16,), kinds=("O1",), cfg=None, check=False, tag="O1orig")
        rows += O.predict_records(m, recs, (16,), kinds=("O1",), cfg=SHM.SHIFTS[task["shift"]], check=True, tag="O1shift")
        rows += O.predict_records(m, recs, (16,), kinds=("O2",))
        _write_rows(OUT / "shift" / task["shift"] / ("oracle_%s.jsonl" % task["map"]), rows)
    return "oracle %s %s" % (task["map"], task["shift"])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args(argv)
    closed.enforce(G.TEST_GUARD)
    if OUT.exists():
        raise SystemExit("%s exists" % OUT)
    manifest = json.loads((ROOT / "runs/round3/R3-05/test_features_manifest.json").read_text(encoding="utf-8"))
    for rel, digest in manifest["files_sha256"].items():
        if sha256(ROOT / "data/intent" / rel) != digest:
            raise SystemExit("STOP: feature file changed: %s" % rel)
    jobs = model_jobs()
    tasks = [{"map": m, "shift": None} for m in G.TEST_MAPS] + [{"map": m, "shift": s} for s in SHIFTS for m in G.TEST_MAPS]
    done = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(_oracle_task, t) for t in tasks] + [pool.submit(_model_task, j) for j in jobs]
        for f in futures:
            done.append(f.result())
            print(done[-1], flush=True)
    sel02 = json.loads((R3_02 / "A6" / "selected.json").read_text(encoding="utf-8"))
    for cond, feat in COND_FEATURES.items():
        _write_rows(OUT / "test" / ("A6_%s.jsonl" % cond), prior_rows(load_features("test", feat), sel02[cond]["majority_label_index"]))
    for sh in SHIFTS:
        _write_rows(OUT / "shift" / sh / "A6_primary.jsonl",
                    prior_rows(load_features("shift", "full_T16", sh), sel02["primary"]["majority_label_index"]))
    for T in (2, 4):
        sel = json.loads((R3_04 / ("A6_T%d" % T) / "selected.json").read_text(encoding="utf-8"))
        _write_rows(OUT / "test" / ("A6_T%d.jsonl" % T), prior_rows(load_features("test", "full_T%d" % T), sel["majority_label_index"]))
    files = {p.relative_to(OUT).as_posix(): sha256(p) for p in sorted(OUT.rglob("*.jsonl"))}
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    (OUT.parent / "predictions_manifest.json").write_text(json.dumps(
        {"time": datetime.now(timezone.utc).isoformat(), "code_commit": commit, "models": [j["name"] for j in jobs],
         "model_sha256": {j["name"]: sha256(next(p for p in (j["dir"] / "model.pt", j["dir"] / "model.joblib") if p.is_file()))
                          for j in jobs}, "files_sha256": files}, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"files": len(files)}))


if __name__ == "__main__":
    main()
