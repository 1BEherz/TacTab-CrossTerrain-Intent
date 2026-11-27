"""Round 3 preregistered selection (round3_prereg.yaml `selection`), computed on the desktop.

Inputs are validation maps only: the R3-02 small-model run (per-run selections and validation
predictions) and the R3-03 LLM run (per-epoch validation label scores). Every metric is recomputed
from the prediction rows with the fixed six-class macro-F1; the job-side numbers are only checked.

- A1: each condition and seed picks its epoch by validation macro-F1, ties to the earlier epoch.
- A2-A5: the per-run choice made in the job is checked against its trace (first maximum).
- best_small_model: among A2-A4, the highest seed-mean validation macro-F1, primary condition.
- best_arm: among A1-A4, same rule. An exact tie is not covered by the prereg and stops the run.

    python -m intentcot.round3.select --out runs/round3/selection/selection_v1.json
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from intentcot.round3 import closed
from intentcot.round3.features import LABELS

ROOT = closed.ROOT
CONDITIONS = ("primary", "S4", "S5")
SEEDS = (0, 1, 2)
EPOCHS = (1, 2, 3)
R3_02 = ROOT / "runs/round3/R3-02/small_01"
R3_03 = ROOT / "runs/round3/R3-03/formal_01"
REFERENCE = ROOT / "data/intent/round3_features_v1/validation_full_T16.npz"
FEATURES_MANIFEST = ROOT / "runs/round3/R3-01/features_manifest.json"
DELL_FORMAL = "/home/user/redblue_round3_llm_20261031/formal_01"
DELL_SMALL = "/home/user/redblue_round3_llm_20261031/small_01"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def f1_report(labels, preds):
    index = {name: i for i, name in enumerate(LABELS)}
    counts = np.zeros((6, 6), dtype=np.int64)
    for t, p in zip(labels, preds):
        counts[index[t], index[p]] += 1
    tp = np.diag(counts).astype(float)
    denom = counts.sum(axis=1) + counts.sum(axis=0)
    f1 = np.divide(2 * tp, denom, out=np.zeros(6), where=denom > 0)
    return {"macro_f1": float(f1.mean()), "per_class_f1": {name: float(v) for name, v in zip(LABELS, f1)},
            "confusion": counts.tolist(), "n": int(counts.sum())}


def first_max(scores):
    best = None
    for i, s in enumerate(scores):
        if best is None or s > scores[best]:
            best = i
    return best


def _rows(path):
    with Path(path).open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def check_rows(rows, reference, where):
    ids = [r["sample_id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate sample_id in %s" % where)
    if set(ids) != set(reference):
        raise ValueError("%s does not cover exactly the validation reference (%d rows, %d expected)"
                         % (where, len(ids), len(reference)))
    bad = [r["sample_id"] for r in rows if r["label"] != reference[r["sample_id"]]]
    if bad:
        raise ValueError("%s: %d labels differ from the reference, first %s" % (where, len(bad), bad[0]))
    unknown = [r["pred"] for r in rows if r["pred"] not in LABELS]
    if unknown:
        raise ValueError("%s: unknown prediction %r" % (where, unknown[0]))
    return rows


def _scored(path, reference):
    rows = check_rows(_rows(path), reference, str(path))
    for r in rows:
        if len(r["scores"]) != 6 or not all(np.isfinite(r["scores"])):
            raise ValueError("%s: bad scores for %s" % (path, r["sample_id"]))
        if r["pred"] != LABELS[int(np.argmax(r["scores"]))]:
            raise ValueError("%s: pred is not the argmax of the scores for %s" % (path, r["sample_id"]))
    return rows


def _report(rows, source):
    rep = f1_report([r["label"] for r in rows], [r["pred"] for r in rows])
    rep["source"] = str(source)
    return rep


def _rel(path):
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return Path(path).as_posix()


def a1_job(job, reference):
    job = Path(job)
    epochs = {}
    for e in EPOCHS:
        path = job / "scores" / ("epoch_%d.jsonl" % e)
        epochs[str(e)] = _report(_scored(path, reference), _rel(path))
    pick = EPOCHS[first_max([epochs[str(e)]["macro_f1"] for e in EPOCHS])]
    adapters = json.loads((job / "adapters_sha256.json").read_text(encoding="utf-8"))
    chosen = epochs[str(pick)]
    return {"selected_epoch": pick, "validation_macro_f1": chosen["macro_f1"], "per_class_f1": chosen["per_class_f1"],
            "confusion": chosen["confusion"], "n": chosen["n"],
            "epochs": {k: {"macro_f1": v["macro_f1"], "per_class_f1": v["per_class_f1"], "source": v["source"]}
                       for k, v in epochs.items()},
            "adapter_sha256": adapters[str(pick)],
            "adapter_dir_on_dell": "%s/jobs/%s/train/epoch_%d/adapter" % (DELL_FORMAL, job.name, pick)}


def a7_job(job, reference):
    path = Path(job) / "scores" / "zero_shot.jsonl"
    rep = _report(_scored(path, reference), _rel(path))
    rep["validation_macro_f1"] = rep["macro_f1"]
    return rep


def _trace_check(job, selected, condition):
    trace = json.loads((Path(job) / "trace.json").read_text(encoding="utf-8"))
    if isinstance(trace, dict):
        trace = trace[condition]
    if not trace:
        return
    i = first_max([t["validation_macro_f1"] for t in trace])
    keys = [k for k in ("C", "hidden", "epoch") if k in selected]
    if any(trace[i].get(k) != selected[k] for k in keys) or abs(trace[i]["validation_macro_f1"] - selected["validation_macro_f1"]) > 1e-12:
        raise ValueError("%s: selected.json is not the first maximum of trace.json" % job)


def small_job(job, reference, condition):
    job = Path(job)
    rows = [r for r in _rows(job / "val_predictions.jsonl") if r["condition"] == condition]
    check_rows(rows, reference, "%s (%s)" % (job / "val_predictions.jsonl", condition))
    rep = _report(rows, _rel(job / "val_predictions.jsonl"))
    selected = json.loads((job / "selected.json").read_text(encoding="utf-8"))
    if condition in selected:
        selected = selected[condition]
    if abs(selected["validation_macro_f1"] - rep["macro_f1"]) > 1e-12:
        raise ValueError("%s: selected.json validation_macro_f1 %.12f differs from the recomputed %.12f"
                         % (job, selected["validation_macro_f1"], rep["macro_f1"]))
    if (job / "trace.json").exists():
        _trace_check(job, selected, condition)
    rep["validation_macro_f1"] = rep["macro_f1"]
    rep["selected"] = selected
    model = next((m for m in ("model.joblib", "model.pt") if (job / m).exists()), None)
    rep["model_file"] = model
    if model:
        rep["model_sha256"] = sha256(job / model)
    return rep


def best_of(means, arms):
    values = [means[a] for a in arms]
    top = max(values)
    if values.count(top) > 1:
        raise ValueError("exact tie between %s at %.12f; the prereg has no tie rule for arms - stop and ask"
                         % ([a for a in arms if means[a] == top], top))
    return arms[values.index(top)]


def build_selection(r3_02, r3_03, reference):
    r3_02, r3_03 = Path(r3_02), Path(r3_03)
    runs = {arm: {} for arm in ("A1", "A2", "A3", "A4", "A5", "A6", "A7")}
    means = {c: {} for c in CONDITIONS}
    for cond in CONDITIONS:
        rep = small_job(r3_02 / "jobs" / ("A2_%s" % cond), reference, cond)
        rep["seeds_reported"] = list(SEEDS)
        rep["note"] = "deterministic; one fit reported for seeds 0, 1, 2 (prereg A2_lr.seeds)"
        runs["A2"][cond] = rep
        means[cond]["A2"] = rep["validation_macro_f1"]
        for arm in ("A3", "A4"):
            runs[arm][cond] = {str(s): small_job(r3_02 / "jobs" / ("%s_%s_s%d" % (arm, cond, s)), reference, cond)
                               for s in SEEDS}
        runs["A1"][cond] = {str(s): a1_job(r3_03 / "jobs" / ("A1_%s_s%d" % (cond, s)), reference) for s in SEEDS}
        for arm in ("A1", "A3", "A4"):
            per_seed = [runs[arm][cond][str(s)]["validation_macro_f1"] for s in SEEDS]
            means[cond][arm] = float(np.mean(per_seed))
        runs["A6"][cond] = small_job(r3_02 / "jobs" / "A6", reference, cond)
    runs["A5"]["S4"] = small_job(r3_02 / "jobs" / "A5_S4", reference, "S4")
    runs["A7"]["primary"] = a7_job(r3_03 / "jobs" / "A7_primary", reference)
    small = best_of(means["primary"], ("A2", "A3", "A4"))
    arm = best_of(means["primary"], ("A1", "A2", "A3", "A4"))
    return {"best_small_model": {"arm": small, "condition": "primary",
                                 "mean_validation_macro_f1": means["primary"][small]},
            "best_arm": {"arm": arm, "condition": "primary", "mean_validation_macro_f1": means["primary"][arm]},
            "arm_means": means, "runs": runs}


def verify_files(run_dir):
    run_dir = Path(run_dir)
    n = 0
    for line in (run_dir / "FILES.sha256").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, name = line.strip().split(None, 1)
        name = name.lstrip("*")
        if sha256(run_dir / name) != digest:
            raise ValueError("SHA mismatch for %s" % (run_dir / name))
        n += 1
    return n


def load_reference(path):
    closed.check(path)
    data = np.load(path)
    return {str(s): LABELS[int(l)] for s, l in zip(data["sample_id"], data["label"])}


def _git_commit():
    out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True)
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "intentcot/round3"], cwd=ROOT,
                           capture_output=True, text=True, check=True).stdout.strip()
    if dirty:
        raise RuntimeError("intentcot/round3 has uncommitted changes; commit the code before writing the selection")
    return out.stdout.strip()


def main(argv=None):
    closed.enforce()
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    out = Path(args.out)
    if out.exists():
        raise FileExistsError("%s exists; the selection file is written once" % out)
    commit = _git_commit()
    manifest = json.loads(FEATURES_MANIFEST.read_text(encoding="utf-8"))
    if sha256(REFERENCE) != manifest["files_sha256"][REFERENCE.name]:
        raise ValueError("validation reference SHA differs from the R3-01 features manifest")
    reference = load_reference(REFERENCE)
    if len(reference) != manifest["expected"]["validation"]:
        raise ValueError("validation reference holds %d tanks" % len(reference))
    checked = {"R3-02": verify_files(R3_02), "R3-03": verify_files(R3_03)}
    sel = build_selection(R3_02, R3_03, reference)
    record = {
        "version": "selection_v1",
        "time": datetime.now(timezone.utc).isoformat(),
        "code_commit": commit,
        "rule": "round3_prereg.yaml selection: validation maps only, macro-F1, per arm / seed / condition, ties to the earlier grid point or epoch; best_small_model among A2-A4 and best_arm among A1-A4 by seed-mean validation macro-F1 (primary)",
        "prereg_sha256": sha256(ROOT / "runs/round3/prereg/round3_prereg.yaml"),
        "inputs": {"validation_reference": {"path": _rel(REFERENCE), "sha256": sha256(REFERENCE), "n": len(reference)},
                   "R3-02": {"dir": _rel(R3_02), "files_sha256": sha256(R3_02 / "FILES.sha256"), "files_checked": checked["R3-02"],
                             "dell_dir": DELL_SMALL},
                   "R3-03": {"dir": _rel(R3_03), "files_sha256": sha256(R3_03 / "FILES.sha256"), "files_checked": checked["R3-03"],
                             "dell_dir": DELL_FORMAL}},
        "test_files_opened": False,
        "labels": list(LABELS),
    }
    record.update(sel)
    out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(record, indent=1, ensure_ascii=False) + "\n"
    out.write_text(text, encoding="utf-8", newline="\n")
    (out.parent / "SHA256.json").write_text(json.dumps({out.name: sha256(out)}, indent=1) + "\n",
                                            encoding="utf-8", newline="\n")
    print(json.dumps({"best_small_model": sel["best_small_model"], "best_arm": sel["best_arm"]}, indent=1))


if __name__ == "__main__":
    main()
