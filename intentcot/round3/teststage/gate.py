"""Open the preregistered test_access_gate (round3_prereg.yaml; supplement_v1_addendum3 section 1).

    python -m intentcot.round3.teststage.gate --out runs/round3/R3-05/gate_report.json

Checks, in order, and stops at the first failure:
1. every SHA registry of the prereg, supplement and addenda still matches its files;
2. selection_v1.json is committed and equals its registered SHA; R3-04 results are committed;
3. every test-map record and every planner-shift file equals the collection SHA manifests (no file missing, no
   unlisted episode), before any of them is parsed.
Test-stage code then uses TEST_GUARD: collection logs, plan files and the planner-shift reports stay closed.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess

from intentcot.round3 import closed

ROOT = closed.ROOT
V2, SHIFT = closed.V2, closed.SHIFT
TEST_MAPS = closed.TEST_MAPS
TEST_GUARD = closed.Guard(
    dirs=("reports/%s" % SHIFT,),
    globs=tuple("reports/%s/%s/*" % (V2, d) for d in ("plans", "plans_eff")) + ("reports/%s/logs/collect_*" % V2,))
REGISTRIES = ("runs/round3/prereg/SHA256.json", "runs/round3/supplement/SHA256.json",
              "runs/round3/supplement/SHA256_addendum1.json", "runs/round3/supplement/SHA256_amendment_A2.json",
              "runs/round3/supplement/SHA256_addendum2.json", "runs/round3/supplement/SHA256_addendum3.json",
              "runs/round3/selection/SHA256.json")
COLLECTION = ROOT / "reports" / V2 / "collection" / "sha256_manifest.json"
SHIFT_MANIFEST = ROOT / "runs/round3/supplement/planner_shift_sha256_manifest.json"
DATA = ROOT / "data/intent" / V2
SHIFT_DATA = ROOT / "data/intent" / SHIFT


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _pairs(obj, base):
    if isinstance(obj, dict) and "files" in obj and isinstance(obj["files"], dict):
        obj = obj["files"]
    out = []
    for k, v in (obj.items() if isinstance(obj, dict) else []):
        if isinstance(v, str) and len(v) == 64:
            out.append((k, v))
        elif isinstance(v, dict):
            out += _pairs(v, base)
    return out


def registry_problems(registries, base=ROOT):
    problems = []
    for reg in registries:
        reg = Path(reg) if Path(reg).is_absolute() else Path(base) / reg
        pairs = _pairs(json.loads(reg.read_text(encoding="utf-8")), base)
        if not pairs:
            problems.append("%s lists no file" % reg)
        for name, digest in pairs:
            path = Path(name) if Path(name).is_absolute() else (Path(base) / name if (Path(base) / name).exists() else reg.parent / name)
            if not path.is_file():
                problems.append("%s: %s missing" % (reg.name, name))
            elif sha256(path) != digest:
                problems.append("%s: %s changed" % (reg.name, name))
    return problems


def verify_files(root, files, dirs=()):
    """files: {path relative to root: sha256}. Raises on a missing, changed or (in dirs) unlisted file."""
    root = Path(root)
    for rel, digest in files.items():
        p = root / rel
        if not p.is_file():
            raise ValueError("missing file listed in the manifest: %s" % p)
        if sha256(p) != digest:
            raise ValueError("SHA mismatch: %s" % p)
    listed = {(root / rel).resolve() for rel in files}
    extra = []
    for d in dirs:
        for p in sorted(Path(d).glob("*.json")):
            if p.resolve() not in listed:
                extra.append(str(p))
    if extra:
        raise ValueError("%d episode files are not in the manifest, first %s" % (len(extra), extra[0]))
    return {"checked": len(files), "extra": extra}


def _committed(rel):
    out = subprocess.run(["git", "ls-files", "--error-unmatch", rel], cwd=ROOT, capture_output=True, text=True)
    dirty = subprocess.run(["git", "status", "--porcelain", "--", rel], cwd=ROOT, capture_output=True, text=True).stdout
    return out.returncode == 0 and not dirty.strip()


def open_gate():
    report = {"time": datetime.now(timezone.utc).isoformat(), "checks": {}}
    problems = registry_problems(REGISTRIES)
    report["checks"]["registries"] = {"registries": list(REGISTRIES), "problems": problems}
    if problems:
        raise SystemExit("STOP registries: %s" % problems)
    for rel in ("runs/round3/selection/selection_v1.json", "runs/round3/R3-04/results.json",
                "runs/round3/supplement/supplement_v1_addendum3.md"):
        if not _committed(rel):
            raise SystemExit("STOP: %s is not committed" % rel)
    report["checks"]["committed"] = True
    manifest = json.loads(COLLECTION.read_text(encoding="utf-8"))
    test = {}
    for m in TEST_MAPS:
        files = manifest["maps"][m]
        test[m] = verify_files(DATA, files, dirs=[DATA / m / "episodes"])
    report["checks"]["test_maps"] = {"manifest": str(COLLECTION.relative_to(ROOT)).replace("\\", "/"),
                                     "manifest_sha256": sha256(COLLECTION), "per_map": test}
    shift = json.loads(SHIFT_MANIFEST.read_text(encoding="utf-8"))
    files = {str(Path(k).relative_to(Path(shift["root"]))).replace("\\", "/"): v for k, v in shift["files_sha256"].items()}
    dirs = sorted({(SHIFT_DATA / Path(k).parent) for k in files})
    report["checks"]["planner_shift"] = dict(verify_files(SHIFT_DATA, files, dirs=dirs),
                                             manifest_sha256=sha256(SHIFT_MANIFEST), counts=shift["counts"])
    report["gate"] = "OPEN"
    return report


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    out = Path(args.out)
    if out.exists():
        raise SystemExit("%s exists" % out)
    closed.enforce(TEST_GUARD)
    report = open_gate()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"gate": report["gate"], "test_files": {m: v["checked"] for m, v in report["checks"]["test_maps"]["per_map"].items()},
                      "shift_files": report["checks"]["planner_shift"]["checked"]}))


if __name__ == "__main__":
    main()
