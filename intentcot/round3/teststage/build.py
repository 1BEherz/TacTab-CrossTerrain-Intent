"""Test-stage features (supplement_v1_addendum3 section 2), after the gate report says OPEN.

    python -m intentcot.round3.teststage.build

Same per-tank code as R3-01 (features.tank_features, prompt_text); the body of build.build_split with
allow_test. Writes data/intent/round3_features_v1/test_{full_T16,full_T8,natural_T16,full_T2,full_T4}.* and
data/intent/round3_shift_features_v1/shift_<SH>_full_T16.*, plus a per-tank index (map, seed, arena, ambiguity,
reached-goal flags, seen frames) used only for clustering and strata.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import subprocess

import numpy as np

from intentcot.round3 import build as B
from intentcot.round3 import closed
from intentcot.round3 import features as R
from intentcot.round3.teststage import gate as G

ROOT = closed.ROOT
TEST_OUT = ROOT / "data/intent/round3_features_v1"
SHIFT_OUT = ROOT / "data/intent/round3_shift_features_v1"
OUT = ROOT / "runs/round3/R3-05"
TEST_CONFIGS = (("full", 16), ("full", 8), ("natural", 16), ("full", 2), ("full", 4))
SHIFTS = ("SH1", "SH2", "SH3")
REACH_T = (2, 4, 8, 16)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _index_row(rec, k):
    t = rec["tanks"][k]
    g = (t["goal"]["x"], t["goal"]["y"])
    seen = sum(rec["frames"][i]["red"][k] is not None for i in range(16))
    return {"sample_id": "%s/%d/%d" % (rec["map"], rec["seed"], k), "map": rec["map"], "seed": int(rec["seed"]),
            "arena_id": rec["arena_id"], "label": t["label"], "ambiguous": bool(t["ambiguity"]["ambiguous"]),
            "seen_frames_T16": int(seen),
            "reached": {str(T): bool(math.dist((rec["red_true"][T - 1][k]["x"], rec["red_true"][T - 1][k]["y"]), g) <= 1.5)
                        for T in REACH_T}}


def build_split(split_name, condition, T, split, data_root, work_root, out_dir, allow_test=True, stem=None):
    """build.build_split without the test refusal (only after the gate); also returns the per-tank index."""
    rows, feats, index = [], [], []
    for name in split[split_name]:
        grids = R.load_grids(work_root, name)
        for rec in R.load_split(split_name, {split_name: [name]}, data_root, allow_test=allow_test):
            if rec["map"] != name:
                raise ValueError("record %s/%s sits in the %s directory" % (rec["map"], rec["seed"], name))
            for k in range(len(rec["tanks"])):
                f = R.tank_features(rec, k, grids, T, condition)
                feats.append(f)
                index.append(_index_row(rec, k))
                row = {"sample_id": f["sample_id"], "label": f["label"], "prompt": R.prompt_text(f)}
                if (condition, T) == B.PRIMARY:
                    row["prompt_definitions"] = R.prompt_text(f, definitions=True)
                rows.append(row)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = stem or "%s_%s_T%d" % (split_name, condition, T)
    width = len(R.CHANNELS if condition == "full" else R.CHANNELS_NATURAL)
    np.savez_compressed(out_dir / (stem + ".npz"),
                        sample_id=np.array([f["sample_id"] for f in feats]),
                        label=np.array([R.LABELS.index(f["label"]) for f in feats], dtype=np.int64),
                        ambiguous=np.array([f["ambiguous"] for f in feats], dtype=bool),
                        seq=np.array([f["seq"] for f in feats]).reshape(len(feats), T, width),
                        patch=np.array([f["patch"] for f in feats]).reshape(len(feats), -1),
                        never_seen=np.array([f["never_seen"] for f in feats], dtype=np.int64))
    with (out_dir / (stem + "_prompts.jsonl")).open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(feats), index


def _write_index(path, index):
    with Path(path).open("w", encoding="utf-8", newline="\n") as fh:
        for row in index:
            fh.write(json.dumps(row) + "\n")


def main(argv=None):
    import yaml
    argparse.ArgumentParser().parse_args(argv)
    closed.enforce(G.TEST_GUARD)
    gate = json.loads((OUT / "gate_report.json").read_text(encoding="utf-8"))
    if gate.get("gate") != "OPEN":
        raise SystemExit("gate report is not OPEN")
    prereg = yaml.safe_load(B.PREREG.read_text(encoding="utf-8"))
    split, expected = prereg["data"]["split"], prereg["data"]["expected_tanks"]
    files, counts = {}, {}
    for condition, T in TEST_CONFIGS:
        n, index = build_split("test", condition, T, split, B.DATA, B.WORK, TEST_OUT)
        R.check_counts({"test": n}, expected)
        counts["test_%s_T%d" % (condition, T)] = n
        stem = "test_%s_T%d" % (condition, T)
        for suffix in (".npz", "_prompts.jsonl"):
            files["round3_features_v1/" + stem + suffix] = sha256(TEST_OUT / (stem + suffix))
        if (condition, T) == B.PRIMARY:
            _write_index(TEST_OUT / "test_index.jsonl", index)
            files["round3_features_v1/test_index.jsonl"] = sha256(TEST_OUT / "test_index.jsonl")
        print(json.dumps({"split": "test", "condition": condition, "T": T, "tanks": n}), flush=True)
    shift_manifest = json.loads(G.SHIFT_MANIFEST.read_text(encoding="utf-8"))
    for sh in SHIFTS:
        maps = [m for m in G.TEST_MAPS if (G.SHIFT_DATA / sh / m / "episodes").is_dir()]
        n_files = sum(1 for k in shift_manifest["files_sha256"] if "/%s/" % sh in k and "/episodes/" in k)
        stem = "shift_%s_full_T16" % sh
        n, index = build_split("test", "full", 16, {"test": maps}, G.SHIFT_DATA / sh, B.WORK, SHIFT_OUT, stem=stem)
        if n != 3 * n_files:
            raise SystemExit("STOP: %s has %d tanks for %d episode files" % (sh, n, n_files))
        _write_index(SHIFT_OUT / (stem + "_index.jsonl"), index)
        counts[stem] = n
        for suffix in (".npz", "_prompts.jsonl", "_index.jsonl"):
            files["round3_shift_features_v1/" + stem + suffix] = sha256(SHIFT_OUT / (stem + suffix))
        print(json.dumps({"shift": sh, "maps": maps, "tanks": n}), flush=True)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    (OUT / "test_features_manifest.json").write_text(json.dumps(
        {"time": datetime.now(timezone.utc).isoformat(), "code_commit": commit, "gate_report_sha256": sha256(OUT / "gate_report.json"),
         "counts": counts, "expected_test": expected["test"], "files_sha256": files}, indent=1) + "\n",
        encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
