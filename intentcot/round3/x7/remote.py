"""Training package for X7-PF on mu72 (X7 implementation note supplement 3, section 2).

    python -m intentcot.round3.x7.remote pack-train --out <tar>

Packs intentcot/__init__.py, the intentcot/round3 code (no tests, no caches), the R3-01 feature manifest and the four
train / validation feature files, after checking each feature file against the manifest. No test or planner-shift file is
read or packed (closed.enforce() is active and the file list is fixed). Writes <tar> and <tar>.sha256 and prints the
package listing with SHAs.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import tarfile

from intentcot.round3 import closed

ROOT = closed.ROOT
FEATURES = ("train_full_T16.npz", "validation_full_T16.npz", "train_natural_T16.npz", "validation_natural_T16.npz")
MANIFEST = "runs/round3/R3-01/features_manifest.json"


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def code_files():
    base = ROOT / "intentcot"
    files = [base / "__init__.py"]
    for p in sorted((base / "round3").rglob("*")):
        rel = p.relative_to(base / "round3").parts
        if p.is_file() and "tests" not in rel and "__pycache__" not in rel and p.suffix != ".pyc" and rel[0] != "offline":
            files.append(p)
    return files


def pack_train(out):
    out = Path(out)
    if out.exists():
        raise SystemExit("%s exists" % out)
    registered = json.loads((ROOT / MANIFEST).read_text(encoding="utf-8"))["files_sha256"]
    entries = []
    for p in code_files():
        entries.append((p.relative_to(ROOT).as_posix(), p.read_bytes()))
    entries.append((MANIFEST, (ROOT / MANIFEST).read_bytes()))
    for name in FEATURES:
        data = (ROOT / "data/intent/round3_features_v1" / name).read_bytes()
        if _sha(data) != registered[name]:
            raise SystemExit("STOP: %s differs from the R3-01 manifest" % name)
        entries.append(("data/intent/round3_features_v1/" + name, data))
    listing = {rel: _sha(data) for rel, data in entries}
    payload = json.dumps(listing, indent=1).encode("utf-8")
    with tarfile.open(out, "w") as tf:
        for rel, data in entries + [("PACKAGE.sha256.json", payload)]:
            info = tarfile.TarInfo(rel)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    digest = _sha(out.read_bytes())
    Path(str(out) + ".sha256").write_text("%s  %s\n" % (digest, out.name), encoding="utf-8", newline="\n")
    return digest, listing


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pack-train")
    p.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    closed.enforce()
    digest, listing = pack_train(args.out)
    print(json.dumps({"tar_sha256": digest, "files": len(listing),
                      "data": {k: v for k, v in listing.items() if k.startswith("data/")}}, indent=1))


if __name__ == "__main__":
    main()
