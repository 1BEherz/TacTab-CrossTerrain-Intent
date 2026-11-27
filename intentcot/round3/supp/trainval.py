"""R3-04: train / validation supplement on the desktop CPU (supplement_v1 sections 1-5, addendum 2).

    python -m intentcot.round3.supp.trainval build    # T = 2 / 4 train + validation features
    python -m intentcot.round3.supp.trainval run      # A8, T = 2 / 4 small models, LOMO, O1 / O2, env check
    python -m intentcot.round3.supp.trainval report   # results.json from the job outputs

Train and validation maps only; every entry point calls closed.enforce(). Job outputs go to runs/round3/R3-04/jobs;
model files stay local (not committed), their SHA is in the job's selected.json.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time
import traceback

import numpy as np

from intentcot.round3 import closed
from intentcot.round3 import features as R
from intentcot.round3 import select as SEL
from intentcot.round3.small import data as D
from intentcot.round3.small import models as M
from intentcot.round3.supp import fixed as FX
from intentcot.round3.supp import static as ST

ROOT = closed.ROOT
FEAT = ROOT / "data/intent/round3_features_v1"
SUPP = ROOT / "data/intent/round3_supp_features_v1"
OUT = ROOT / "runs/round3/R3-04"
JOBS = OUT / "jobs"
DATA = ROOT / "data/intent/sc2_terrain_function_v2_20261030"
WORK = ROOT / "reports/sc2_terrain_function_v2_20261030"
PREREG = ROOT / "runs/round3/prereg/round3_prereg.yaml"
SELECTION = ROOT / "runs/round3/selection/selection_v1.json"
R3_02 = ROOT / "runs/round3/R3-02/small_01/jobs"
R3_03 = ROOT / "runs/round3/R3-03/formal_01/jobs"
LABELS = R.LABELS
SEEDS = (0, 1, 2)
EARLY = (2, 4)
ORACLE_WINDOWS = (16, 8, 4, 2)
WORKERS = 10
REGISTERED_LOMO = {"A2": {"C": 0.01}, "A3": {"hidden": [64], "epoch": 13}, "A4": {"hidden": 128, "epoch": 13}}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=1, default=float) + "\n", encoding="utf-8", newline="\n")


def _prereg():
    import yaml
    return yaml.safe_load(PREREG.read_text(encoding="utf-8"))


def load_npz(path):
    path = Path(path)
    closed.check(path)
    if path.name.startswith("test"):
        raise ValueError("test features are not read by the train / validation supplement: %s" % path)
    return D.load_file(path, "natural" if "_natural_" in path.name else "full")


def map_of(ids):
    return np.array([str(s).rsplit("/", 2)[0] for s in ids])


def seen_strata(seq):
    seen = np.asarray(seq)[:, :, R.CHANNELS_NATURAL.index("seen")].sum(axis=1)
    return {"seen>=%d" % n: seen >= n for n in (1, 4, 8)}


def _arrays(split, T):
    if T == 16:
        return load_npz(FEAT / ("%s_full_T16.npz" % split))
    if T == 8:
        return load_npz(FEAT / ("%s_full_T8.npz" % split))
    return load_npz(SUPP / ("%s_full_T%d.npz" % (split, T)))


# ---------------------------------------------------------------- jobs

def plan_jobs():
    jobs = [{"job_id": "A8LR", "kind": "a8", "arm": "A8LR", "seed": 0},
            *({"job_id": "A8MLP_s%d" % s, "kind": "a8", "arm": "A8MLP", "seed": s} for s in SEEDS)]
    for T in EARLY:
        jobs.append({"job_id": "A2_T%d" % T, "kind": "early", "arm": "A2", "T": T, "seed": 0})
        jobs.append({"job_id": "A6_T%d" % T, "kind": "early", "arm": "A6", "T": T, "seed": 0})
        for arm in ("A3", "A4"):
            jobs += [{"job_id": "%s_T%d_s%d" % (arm, T, s), "kind": "early", "arm": arm, "T": T, "seed": s}
                     for s in SEEDS]
    maps = list(_prereg()["data"]["split"]["train"]) + list(_prereg()["data"]["split"]["validation"])
    for arm in ("A2", "A3", "A4"):
        jobs += [{"job_id": "LOMO_%s_%s" % (arm, mp), "kind": "lomo", "arm": arm, "held": mp, "seed": 0}
                 for mp in maps]
        jobs.append({"job_id": "REPRO_%s" % arm, "kind": "repro", "arm": arm, "seed": 0})
    for mp in _prereg()["data"]["split"]["validation"]:
        jobs.append({"job_id": "ORACLE_%s" % mp, "kind": "oracle", "map": mp})
    jobs.append({"job_id": "ENVCHECK", "kind": "envcheck"})
    return sorted(jobs, key=lambda j: 0 if j.get("arm") == "A4" or j["kind"] == "oracle" else 1)  # long jobs first


def _encode(arr, arm):
    kind = {"A2": "lr", "A3": "mlp", "A4": "gru"}[arm]
    return D.encode(arr, kind)


def _predict(arm, model, arr):
    if arm == "A4":
        s, c = _encode(arr, "A4")
        return FX.gru_predict(model, s, c)
    X = _encode(arr, arm) if arm in ("A2", "A3") else ST.encode_a8(arr)
    return model["estimator"].predict(model["scaler"].transform(X))


def _rows(ids, y, pred, extra=None):
    out = []
    for i, sid in enumerate(ids):
        row = {"sample_id": str(sid), "label": LABELS[int(y[i])], "pred": LABELS[int(pred[i])]}
        if extra:
            row.update(extra)
        out.append(row)
    return out


def _save_model(job_dir, arm, model):
    if model is None:
        return None
    if arm == "A4":
        import torch
        path = job_dir / "model.pt"
        torch.save(model, path)
    else:
        import joblib
        path = job_dir / "model.joblib"
        joblib.dump(model, path)
    return {"file": path.name, "sha256": sha256(path)}


def _fit_selected(arm, tr, va, seed, Xtr=None, Xva=None):
    if arm == "A6":
        return M.prior(tr["label"], va["label"])
    if arm == "A4":
        (s_tr, c_tr), (s_va, c_va) = D.encode(tr, "gru"), D.encode(va, "gru")
        return M.fit_gru(s_tr, c_tr, tr["label"], s_va, c_va, va["label"], seed)
    Xtr = _encode(tr, arm) if Xtr is None else Xtr
    Xva = _encode(va, arm) if Xva is None else Xva
    if arm in ("A3", "A8MLP"):
        return M.fit_mlp(Xtr, tr["label"], Xva, va["label"], seed)
    return M.fit_lr(Xtr, tr["label"], Xva, va["label"], seed)


def job_a8(job, out):
    tr, va = _arrays("train", 16), _arrays("validation", 16)
    res = _fit_selected(job["arm"], tr, va, job["seed"], ST.encode_a8(tr), ST.encode_a8(va))
    return res, _rows(va["sample_id"], va["label"], res["val_pred"]), job["arm"]


def job_early(job, out):
    tr, va = _arrays("train", job["T"]), _arrays("validation", job["T"])
    res = _fit_selected(job["arm"], tr, va, job["seed"])
    return res, _rows(va["sample_id"], va["label"], res["val_pred"]), job["arm"]


def _registered_lomo(arm):
    sel = json.loads(SELECTION.read_text(encoding="utf-8"))["runs"]
    got = sel[arm]["primary"]["selected"] if arm == "A2" else sel[arm]["primary"]["0"]["selected"]
    want = REGISTERED_LOMO[arm]
    if any(got[k] != v for k, v in want.items()):
        raise ValueError("selection_v1 %s differs from the registered LOMO hyperparameters %s" % (got, want))
    return want


def _fixed(arm, tr, seed):
    hp = _registered_lomo(arm)
    if arm == "A2":
        return FX.lr_fixed(_encode(tr, "A2"), tr["label"], C=hp["C"], seed=seed)["model"]
    if arm == "A3":
        return FX.mlp_fixed(_encode(tr, "A3"), tr["label"], hidden=hp["hidden"], epochs=hp["epoch"], seed=seed)["model"]
    s, c = _encode(tr, "A4")
    return FX.gru_fixed(s, c, tr["label"], hidden=hp["hidden"], epochs=hp["epoch"], seed=seed)["model"]


def _subset(arr, mask):
    out = {k: (v[mask] if isinstance(v, np.ndarray) else v) for k, v in arr.items()}
    return out


def job_lomo(job, out):
    tr, va = _arrays("train", 16), _arrays("validation", 16)
    allx = {k: (np.concatenate([tr[k], va[k]]) if isinstance(tr[k], np.ndarray) else tr[k]) for k in tr}
    maps = map_of(allx["sample_id"])
    held = maps == job["held"]
    if not held.any():
        raise ValueError("no tanks for held-out map %s" % job["held"])
    fit_on, test_on = _subset(allx, ~held), _subset(allx, held)
    model = _fixed(job["arm"], fit_on, job["seed"])
    pred = _predict(job["arm"], model, test_on)
    res = {"trace": [], "selected": dict(_registered_lomo(job["arm"]), held_out=job["held"], n_fit=int((~held).sum()),
                                         n_held=int(held.sum()), fixed=True), "model": None, "val_pred": pred}
    return res, _rows(test_on["sample_id"], test_on["label"], pred), job["arm"]


def job_repro(job, out):
    tr, va = _arrays("train", 16), _arrays("validation", 16)
    model = _fixed(job["arm"], tr, job["seed"])
    pred = _predict(job["arm"], model, va)
    ref_dir = R3_02 / ({"A2": "A2_primary"}.get(job["arm"]) or "%s_primary_s0" % job["arm"])
    ref = {r["sample_id"]: r["pred"] for r in map(json.loads, (ref_dir / "val_predictions.jsonl").open(encoding="utf-8"))}
    rows = _rows(va["sample_id"], va["label"], pred)
    agree = float(np.mean([ref[r["sample_id"]] == r["pred"] for r in rows]))
    res = {"trace": [], "selected": dict(_registered_lomo(job["arm"]), fixed=True, agreement_with_r3_02=agree),
           "model": None, "val_pred": pred}
    return res, rows, job["arm"]


def job_oracle(job, out):
    import sys
    sys.path[:0] = [str(ROOT / "experiments"), str(ROOT / "tools")]
    import collect_sc2_terrain_function_v2 as C
    from intentcot.round3.supp import oracle as O
    m, info = C.map_ctx(job["map"], effective=True)
    records = R.load_split("validation", {"validation": [job["map"]]}, DATA)
    rows = O.predict_records(m, records, ORACLE_WINDOWS)
    reached = {}
    for rec in records:
        for k, t in enumerate(rec["tanks"]):
            g = (t["goal"]["x"], t["goal"]["y"])
            for T in ORACLE_WINDOWS:
                o = rec["red_true"][T - 1][k]
                a = reached.setdefault(str(T), {}).setdefault(t["label"], [0, 0])
                a[0] += math.dist((o["x"], o["y"]), g) <= 1.5
                a[1] += 1
    return {"rows": rows, "reached": reached, "grids_sha256": sha256(info["grids"])}


def job_parts(name):
    parts = name.split("_")
    return parts[0], (parts[1] if len(parts) > 1 else None)


def job_envcheck(job, out):
    """Desktop re-prediction of every R3-02 validation prediction from its saved model (library versions differ)."""
    import joblib
    import torch
    res = {}
    for d in sorted(R3_02.iterdir()):
        arm, cond = job_parts(d.name)
        if cond is None:
            continue
        arr = load_npz(D.npz_path(FEAT, "validation", cond))
        if arm == "A4":
            model = torch.load(d / "model.pt", weights_only=False)
            s, c = D.encode(arr, "gru")
            pred = FX.gru_predict(model, s, c)
        else:
            model = joblib.load(d / "model.joblib")
            X = D.encode(arr, {"A2": "lr", "A3": "mlp", "A5": "vis"}[arm])
            pred = model["estimator"].predict(model["scaler"].transform(X))
        ref = [json.loads(l)["pred"] for l in (d / "val_predictions.jsonl").open(encoding="utf-8")]
        res[d.name] = float(np.mean([LABELS[int(p)] == r for p, r in zip(pred, ref)]))
    return res


def run_one(job):
    closed.enforce()
    try:
        import torch
        torch.set_num_threads(1)
    except ImportError:
        pass
    from threadpoolctl import threadpool_limits
    out = JOBS / job["job_id"]
    if (out / "status.json").exists() and json.loads((out / "status.json").read_text())["state"] == "COMPLETED":
        return job["job_id"], "SKIPPED_COMPLETED"
    out.mkdir(parents=True, exist_ok=True)
    status = {"job": job, "state": "RUNNING", "started": datetime.now(timezone.utc).isoformat(), "pid": os.getpid()}
    _write(out / "status.json", status)
    t0 = time.time()
    try:
        with threadpool_limits(limits=1):
            fn = {"a8": job_a8, "early": job_early, "lomo": job_lomo, "repro": job_repro, "oracle": job_oracle,
                  "envcheck": job_envcheck}[job["kind"]]
            result = fn(job, out)
        if job["kind"] in ("oracle", "envcheck"):
            if job["kind"] == "oracle":
                with (out / "predictions.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
                    for r in result.pop("rows"):
                        fh.write(json.dumps(r) + "\n")
            _write(out / "result.json", result)
        else:
            res, rows, arm = result
            selected = dict(res["selected"])
            model = _save_model(out, arm, res.get("model"))
            if model:
                selected["model"] = model
            _write(out / "selected.json", selected)
            _write(out / "trace.json", res["trace"])
            with (out / "val_predictions.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
                for r in rows:
                    fh.write(json.dumps(r) + "\n")
        status.update(state="COMPLETED")
    except Exception as error:  # noqa: BLE001 - recorded, run continues
        status.update(state="FAILED", error="%s: %s" % (type(error).__name__, error), traceback=traceback.format_exc())
    status.update(finished=datetime.now(timezone.utc).isoformat(), seconds=time.time() - t0)
    _write(out / "status.json", status)
    return job["job_id"], status["state"]


# ---------------------------------------------------------------- steps

def cmd_build(args):
    closed.enforce()
    from intentcot.round3 import build as B
    prereg = _prereg()
    files, counts = {}, {}
    for split in ("train", "validation"):
        for T in EARLY:
            n = B.build_split(split, "full", T, prereg["data"]["split"], DATA, WORK, SUPP)
            R.check_counts({split: n}, prereg["data"]["expected_tanks"])
            counts["%s_T%d" % (split, T)] = n
            for suffix in (".npz", "_prompts.jsonl"):
                name = "%s_full_T%d%s" % (split, T, suffix)
                files[name] = sha256(SUPP / name)
            print(json.dumps({"split": split, "T": T, "tanks": n}), flush=True)
    _write(OUT / "supp_features_manifest.json",
           {"time": datetime.now(timezone.utc).isoformat(), "code_commit": _commit(), "out_dir": "data/intent/round3_supp_features_v1",
            "counts": counts, "files_sha256": files, "test_maps_opened": False})


def _commit():
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def cmd_run(args):
    closed.enforce()
    manifest = json.loads((OUT / "supp_features_manifest.json").read_text(encoding="utf-8"))
    for name, digest in manifest["files_sha256"].items():
        if sha256(SUPP / name) != digest:
            raise ValueError("supplement feature SHA changed: %s" % name)
    jobs = plan_jobs()
    if args.only:
        jobs = [j for j in jobs if j["job_id"].startswith(tuple(args.only))]
    _write(OUT / "run_status.json", {"started": datetime.now(timezone.utc).isoformat(), "code_commit": _commit(),
                                     "jobs": len(jobs), "workers": args.workers})
    states = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for job_id, state in pool.map(run_one, jobs):
            states[job_id] = state
            print(json.dumps({"job": job_id, "state": state}), flush=True)
    _write(OUT / "run_status.json", {"finished": datetime.now(timezone.utc).isoformat(), "code_commit": _commit(),
                                     "jobs": len(jobs), "states": states,
                                     "failed": sorted(k for k, v in states.items() if v == "FAILED")})


def _read(path):
    with Path(path).open(encoding="utf-8") as fh:
        return [json.loads(l) for l in fh if l.strip()]


def _rep(rows):
    rep = SEL.f1_report([r["label"] for r in rows], [r["pred"] for r in rows])
    return {"macro_f1": rep["macro_f1"], "per_class_f1": rep["per_class_f1"], "n": rep["n"], "confusion": rep["confusion"]}


def cmd_report(args):
    closed.enforce()
    status = json.loads((OUT / "run_status.json").read_text(encoding="utf-8"))
    if status.get("failed"):
        raise SystemExit("failed jobs: %s" % status["failed"])
    va16 = _arrays("validation", 16)
    amb = dict(zip(map(str, va16["sample_id"]), map(bool, np.load(FEAT / "validation_full_T16.npz")["ambiguous"])))
    out = {"time": datetime.now(timezone.utc).isoformat(), "code_commit": _commit(), "scope": "train / validation only",
           "test_files_opened": False, "labels": list(LABELS)}

    def job_rep(job_id):
        rows = _read(JOBS / job_id / "val_predictions.jsonl")
        rep = _rep(rows)
        rep["unambiguous"] = _rep([r for r in rows if not amb[r["sample_id"]]])["macro_f1"]
        rep["selected"] = json.loads((JOBS / job_id / "selected.json").read_text(encoding="utf-8"))
        return rep

    out["A8"] = {"A8LR": job_rep("A8LR"), **{"A8MLP_s%d" % s: job_rep("A8MLP_s%d" % s) for s in SEEDS}}
    out["A8"]["A8MLP_mean"] = float(np.mean([out["A8"]["A8MLP_s%d" % s]["macro_f1"] for s in SEEDS]))
    early = {}
    for T in EARLY:
        e = {"A2": job_rep("A2_T%d" % T), "A6": job_rep("A6_T%d" % T)}
        for arm in ("A3", "A4"):
            e[arm] = {str(s): job_rep("%s_T%d_s%d" % (arm, T, s)) for s in SEEDS}
            e[arm + "_mean"] = float(np.mean([e[arm][str(s)]["macro_f1"] for s in SEEDS]))
        early["T%d" % T] = e
    out["early"] = early

    orows, reached, oracle_meta = [], {}, {}
    for mp in _prereg()["data"]["split"]["validation"]:
        orows += _read(JOBS / ("ORACLE_" + mp) / "predictions.jsonl")
        res = json.loads((JOBS / ("ORACLE_" + mp) / "result.json").read_text(encoding="utf-8"))
        oracle_meta[mp] = {"grids_sha256": res["grids_sha256"]}
        for T, by in res["reached"].items():
            for lab, (a, n) in by.items():
                acc = reached.setdefault(T, {}).setdefault(lab, [0, 0])
                acc[0] += a
                acc[1] += n
    out["reached_within_1_5_cells"] = {T: {lab: v[0] / v[1] for lab, v in by.items()} for T, by in reached.items()}
    oracle = {}
    for kind in ("O1", "O2"):
        for T in ORACLE_WINDOWS:
            rows = [r for r in orows if r["kind"] == kind and r["T"] == T]
            rep = _rep(rows)
            rep["unambiguous"] = _rep([r for r in rows if not r["ambiguous"]])["macro_f1"]
            modes = {}
            for r in rows:
                modes[r["mode"]] = modes.get(r["mode"], 0) + 1
            rep["modes"] = modes
            oracle["%s_T%d" % (kind, T)] = rep
    out["oracle"] = oracle
    out["oracle_maps"] = oracle_meta

    stats = {}
    maps = list(_prereg()["data"]["split"]["train"]) + list(_prereg()["data"]["split"]["validation"])
    for mp in maps:
        q = json.loads((WORK / "maps" / mp / "qualification.json").read_text(encoding="utf-8"))["stats"]
        stats[mp] = {"high_frac": q["high_frac"], "choke_density": q["choke_density"]}
    from scipy.stats import spearmanr
    lomo = {}
    for arm in ("A2", "A3", "A4"):
        per = {mp: _rep(_read(JOBS / ("LOMO_%s_%s" % (arm, mp)) / "val_predictions.jsonl"))["macro_f1"] for mp in maps}
        f1 = [per[mp] for mp in maps]
        lomo[arm] = {"per_map": per, "mean": float(np.mean(f1)),
                     "spearman_high_frac": list(map(float, spearmanr(f1, [stats[mp]["high_frac"] for mp in maps]))),
                     "spearman_choke_density": list(map(float, spearmanr(f1, [stats[mp]["choke_density"] for mp in maps]))),
                     "repro_agreement_with_r3_02": json.loads((JOBS / ("REPRO_" + arm) / "selected.json").read_text())["agreement_with_r3_02"]}
    out["lomo"] = lomo
    out["map_stats"] = stats
    out["envcheck_desktop_vs_dell_agreement"] = json.loads((JOBS / "ENVCHECK" / "result.json").read_text())

    sel = json.loads(SELECTION.read_text(encoding="utf-8"))["runs"]
    s4 = load_npz(FEAT / "validation_natural_T16.npz")
    strata = seen_strata(s4["seq"])
    sid = [str(s) for s in s4["sample_id"]]
    label = {s: LABELS[int(l)] for s, l in zip(sid, s4["label"])}

    def preds(path, cond=None):
        return {r["sample_id"]: r["pred"] for r in _read(path) if cond is None or r.get("condition", cond) == cond}

    runs = {"A1": [preds(R3_03 / ("A1_S4_s%d" % s) / "scores" / ("epoch_%d.jsonl" % sel["A1"]["S4"][str(s)]["selected_epoch"]))
                   for s in SEEDS],
            "A2": [preds(R3_02 / "A2_S4" / "val_predictions.jsonl", "S4")],
            "A3": [preds(R3_02 / ("A3_S4_s%d" % s) / "val_predictions.jsonl", "S4") for s in SEEDS],
            "A4": [preds(R3_02 / ("A4_S4_s%d" % s) / "val_predictions.jsonl", "S4") for s in SEEDS],
            "A5": [preds(R3_02 / "A5_S4" / "val_predictions.jsonl", "S4")]}
    vis = {}
    for name, mask in strata.items():
        keep = [s for s, m in zip(sid, mask) if m]
        layer = {"n": len(keep), "class_counts": {lab: sum(label[s] == lab for s in keep) for lab in LABELS}}
        for arm, seeds in runs.items():
            per = [_rep([{"label": label[s], "pred": p[s]} for s in keep])["macro_f1"] for p in seeds]
            layer[arm] = {"per_seed": per, "mean": float(np.mean(per))}
        for arm in ("A1", "A2", "A3", "A4"):
            layer[arm]["minus_A5"] = layer[arm]["mean"] - layer["A5"]["mean"]
        vis[name] = layer
    out["visibility_strata_validation"] = vis

    files = {}
    for d in sorted(JOBS.iterdir()):
        for f in sorted(d.iterdir()):
            if f.suffix in (".jsonl", ".json"):
                files["jobs/%s/%s" % (d.name, f.name)] = sha256(f)
    out["files_sha256"] = files
    _write(OUT / "results.json", out)
    print(json.dumps({"written": str(OUT / "results.json"), "files": len(files)}))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    r = sub.add_parser("run")
    r.add_argument("--workers", type=int, default=WORKERS)
    r.add_argument("--only", nargs="*")
    sub.add_parser("report")
    args = ap.parse_args(argv)
    {"build": cmd_build, "run": cmd_run, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()
