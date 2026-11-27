"""RR-01: R-LOMO report from the committed R3-04 leave-one-map-out predictions (runs/round3/reruns/implementation_note.md
section 1). No model is trained here.

    python -m intentcot.round3.supp.lomo_report

Reads runs/round3/R3-04/jobs/LOMO_<arm>_<map>/{val_predictions.jsonl, selected.json}, the train / validation
full-T16 feature files (SHA-checked against the R3-01 manifest; sample ids and labels only) and
runs/round3/R3-04/results.json (lomo, map_stats). Writes runs/round3/reruns/lomo_results.json and its SHA entry in
runs/round3/reruns/SHA256.json. Any self-check failure stops with a non-zero exit.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from intentcot.round3 import closed
from intentcot.round3 import select as SEL
from intentcot.round3.features import LABELS

ROOT = closed.ROOT
R3_04 = ROOT / "runs/round3/R3-04"
JOBS = R3_04 / "jobs"
FEAT = ROOT / "data/intent/round3_features_v1"
MANIFEST = ROOT / "runs/round3/R3-01/features_manifest.json"
SELECTION = ROOT / "runs/round3/selection/selection_v1.json"
GATE = ROOT / "runs/round3/R3-05/gate_report.json"
OUT = ROOT / "runs/round3/reruns/lomo_results.json"
REGISTRY = ROOT / "runs/round3/reruns/SHA256.json"
R3_04_COMMIT = "ef5ce5a"
ARMS = ("A2", "A3", "A4")
REGISTERED = {"A2": {"C": 0.01}, "A3": {"hidden": [64], "epoch": 13}, "A4": {"hidden": 128, "epoch": 13}}
MEAN_TOL = 1e-12


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _read(path):
    with Path(path).open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def fold_report(rows):
    rep = SEL.f1_report([r["label"] for r in rows], [r["pred"] for r in rows])
    return {"macro_f1": rep["macro_f1"], "per_class_f1": rep["per_class_f1"], "n": rep["n"], "confusion": rep["confusion"]}


def check_hyperparameters(arm, selected):
    want = REGISTERED[arm]
    if any(selected.get(k) != v for k, v in want.items()) or selected.get("fixed") is not True:
        raise ValueError("%s LOMO hyperparameters %s are not the registered %s (fixed)" % (arm, selected, want))


def check_fold(rows, held, ids, labels, selected):
    """rows cover exactly the held-out map's tanks with their labels; selected.json counts match the data."""
    maps = np.array([str(s).rsplit("/", 2)[0] for s in ids])
    mask = maps == held
    want = {str(s): LABELS[int(l)] for s, l in zip(ids[mask], labels[mask])}
    got = {r["sample_id"]: r["label"] for r in rows}
    if len(got) != len(rows) or set(got) != set(want):
        raise ValueError("%s: prediction rows do not cover the map's %d tanks exactly" % (held, len(want)))
    if any(got[s] != want[s] for s in want):
        raise ValueError("%s: labels differ from the feature file" % held)
    if selected.get("n_held") != int(mask.sum()) or selected.get("n_fit") != int((~mask).sum()):
        raise ValueError("%s: n_held / n_fit %s / %s do not match the data (%d / %d)"
                         % (held, selected.get("n_held"), selected.get("n_fit"), mask.sum(), (~mask).sum()))
    if selected.get("fixed") is not True:
        raise ValueError("%s: fold was not a fixed-hyperparameter fit" % held)


def summary(per_map, maps, stats):
    from scipy.stats import spearmanr
    f1 = np.array([per_map[m] for m in maps], float)
    out = {"mean": float(f1.mean()), "std_ddof1": float(f1.std(ddof=1)), "std_ddof0": float(f1.std()),
           "min": float(f1.min()), "max": float(f1.max()),
           "min_map": maps[int(f1.argmin())], "max_map": maps[int(f1.argmax())]}
    for key in ("high_frac", "choke_density"):
        rho, p = spearmanr(f1, [stats[m][key] for m in maps])
        out["spearman_" + key] = {"rho": float(rho), "p": float(p)}
    return out


def compare_with_r3_04(mine, ref):
    if abs(mine["mean"] - ref["mean"]) > MEAN_TOL:
        raise ValueError("mean %.15f differs from R3-04 %.15f" % (mine["mean"], ref["mean"]))
    for key in ("spearman_high_frac", "spearman_choke_density"):
        got = [mine[key]["rho"], mine[key]["p"]]
        if not np.allclose(got, ref[key], rtol=0, atol=1e-12):
            raise ValueError("%s %s differs from R3-04 %s" % (key, got, ref[key]))


def _features():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))["files_sha256"]
    ids, labels, files = [], [], {}
    for split in ("train", "validation"):
        path = FEAT / ("%s_full_T16.npz" % split)
        digest = sha256(path)
        if digest != manifest[path.name]:
            raise ValueError("STOP: %s changed (%s, manifest %s)" % (path, digest, manifest[path.name]))
        files[path.name] = digest
        with np.load(path) as z:
            ids.append(z["sample_id"])
            labels.append(z["label"])
    return np.concatenate(ids), np.concatenate(labels), files


def main(argv=None):
    import yaml
    closed.enforce()
    if OUT.exists():
        raise SystemExit("%s exists" % OUT)
    prereg = yaml.safe_load((ROOT / "runs/round3/prereg/round3_prereg.yaml").read_text(encoding="utf-8"))
    split, expected = prereg["data"]["split"], prereg["data"]["expected_tanks"]
    maps = list(split["train"]) + list(split["validation"])
    ids, labels, feat_files = _features()
    if len(ids) != expected["train"] + expected["validation"]:
        raise SystemExit("STOP: %d tanks, expected %d" % (len(ids), expected["train"] + expected["validation"]))
    sel = json.loads(SELECTION.read_text(encoding="utf-8"))["runs"]
    r304 = json.loads((R3_04 / "results.json").read_text(encoding="utf-8"))
    stats = r304["map_stats"]
    arms, sources = {}, {}
    for arm in ARMS:
        got = sel[arm]["primary"]["selected"] if arm == "A2" else sel[arm]["primary"]["0"]["selected"]
        check_hyperparameters(arm, dict({k: got[k] for k in REGISTERED[arm]}, fixed=True))
        folds = {}
        for mp in maps:
            job = JOBS / ("LOMO_%s_%s" % (arm, mp))
            if json.loads((job / "status.json").read_text(encoding="utf-8"))["state"] != "COMPLETED":
                raise SystemExit("STOP: %s not completed" % job.name)
            selected = json.loads((job / "selected.json").read_text(encoding="utf-8"))
            check_hyperparameters(arm, selected)
            if selected.get("held_out") != mp:
                raise SystemExit("STOP: %s held_out is %s" % (job.name, selected.get("held_out")))
            rows = _read(job / "val_predictions.jsonl")
            check_fold(rows, mp, ids, labels, selected)
            folds[mp] = dict(fold_report(rows), n_fit=selected["n_fit"])
            for name in ("val_predictions.jsonl", "selected.json"):
                sources["%s/%s" % (job.relative_to(ROOT).as_posix(), name)] = sha256(job / name)
        s = summary({m: folds[m]["macro_f1"] for m in maps}, maps, stats)
        compare_with_r3_04(s, r304["lomo"][arm])
        arms[arm] = {"hyperparameters": REGISTERED[arm], "seed": 0, "per_map": folds, "summary": s}
    if sum(f["n"] for f in arms["A2"]["per_map"].values()) != len(ids):
        raise SystemExit("STOP: folds do not cover all tanks")
    gate = json.loads(GATE.read_text(encoding="utf-8"))
    commit_time = subprocess.run(["git", "show", "-s", "--format=%cI", R3_04_COMMIT], cwd=ROOT, capture_output=True,
                                 text=True).stdout.strip()
    out = {"time": datetime.now(timezone.utc).isoformat(), "task": "RR-01 R-LOMO",
           "label": "secondary / supplementary; run before the test gate in R3-04, reported after the test results; "
                    "no multiplicity correction",
           "registration": "runs/round3/supplement/supplement_v1.md section 4 item 2",
           "implementation_note": "runs/round3/reruns/implementation_note.md section 1",
           "source": {"r3_04_commit": R3_04_COMMIT, "r3_04_commit_time": commit_time,
                      "gate_opened": gate.get("time") or gate.get("opened"), "results_json": "runs/round3/R3-04/results.json",
                      "results_json_sha256": sha256(R3_04 / "results.json"), "files_sha256": sources,
                      "features_sha256": feat_files},
           "maps": maps, "n_tanks": int(len(ids)), "map_stats": {m: stats[m] for m in maps},
           "std_note": "std_ddof1 = sample standard deviation over the 12 maps; std_ddof0 = population",
           "spearman_note": "scipy.stats.spearmanr over the 12 maps, two-sided p; descriptive only",
           "arms": arms,
           "code_commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    reg = json.loads(REGISTRY.read_text(encoding="utf-8")) if REGISTRY.exists() else {}
    reg[OUT.name] = sha256(OUT)
    REGISTRY.write_text(json.dumps(reg, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({a: {k: round(v, 4) if isinstance(v, float) else v for k, v in arms[a]["summary"].items()
                          if not k.startswith("spearman")} for a in ARMS}, indent=1))


if __name__ == "__main__":
    main()
