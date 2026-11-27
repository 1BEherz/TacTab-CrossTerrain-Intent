"""R3-01: build feature arrays and prompt texts for train / validation (runs/round3/prereg/round3_prereg.yaml).

Usage (sc2_vlm_runtime_v1 or the intentcot venv, from the project root):
    python -m intentcot.round3.build --out data/intent/round3_features_v1 --manifest runs/round3/R3-01/features_manifest.json

Writes <split>_<condition>_T<T>.npz (sample_id, label index, ambiguous, seq, patch, never_seen) and a matching
_prompts.jsonl (A1 prompt; plus the A7 prompt with definitions for the primary condition). Test maps are refused.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from intentcot.round3 import features as R

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/intent/sc2_terrain_function_v2_20261030"
WORK = ROOT / "reports/sc2_terrain_function_v2_20261030"
PREREG = ROOT / "runs/round3/prereg/round3_prereg.yaml"
CONFIGS = (("full", 16), ("full", 8), ("natural", 16))  # primary, S5, S4
PRIMARY = ("full", 16)


def build_split(split_name, condition, T, split, data_root, work_root, out_dir):
    if split_name == "test":
        raise PermissionError("test maps are closed until the preregistered test gate")
    rows, feats = [], []
    for name in split[split_name]:
        grids = R.load_grids(work_root, name)
        for rec in R.load_split(split_name, {split_name: [name]}, data_root):
            if rec["map"] != name:
                raise ValueError("record %s/%s sits in the %s directory" % (rec["map"], rec["seed"], name))
            for k in range(len(rec["tanks"])):
                f = R.tank_features(rec, k, grids, T, condition)
                feats.append(f)
                row = {"sample_id": f["sample_id"], "label": f["label"], "prompt": R.prompt_text(f)}
                if (condition, T) == PRIMARY:
                    row["prompt_definitions"] = R.prompt_text(f, definitions=True)
                rows.append(row)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = "%s_%s_T%d" % (split_name, condition, T)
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
    return len(feats)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    import yaml
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--manifest", required=True)
    args = ap.parse_args()
    prereg = yaml.safe_load(PREREG.read_text(encoding="utf-8"))
    split = prereg["data"]["split"]
    expected = prereg["data"]["expected_tanks"]
    out = Path(args.out)
    counts, files = {}, {}
    for split_name in ("train", "validation"):
        for condition, T in CONFIGS:
            n = build_split(split_name, condition, T, split, DATA, WORK, out)
            counts.setdefault(split_name, n)
            R.check_counts({split_name: n}, expected)
            stem = "%s_%s_T%d" % (split_name, condition, T)
            for suffix in (".npz", "_prompts.jsonl"):
                files[stem + suffix] = _sha(out / (stem + suffix))
            print(json.dumps({"split": split_name, "condition": condition, "T": T, "tanks": n}), flush=True)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    manifest = {"time": datetime.now(timezone.utc).isoformat(), "code_commit": commit,
                "prereg_sha256": _sha(PREREG), "feature_spec_sha256": _sha(ROOT / prereg["feature_spec"]),
                "out_dir": str(out).replace("\\", "/"), "counts": counts, "expected": expected,
                "configs": [list(c) for c in CONFIGS], "files_sha256": files, "test_maps_opened": False}
    Path(args.manifest).parent.mkdir(parents=True, exist_ok=True)
    Path(args.manifest).write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
