"""Build R3-03 package 1 on the desktop (amendment A2): code, train / validation prompts, wheels, scripts.

    python -m intentcot.round3.llm.package --out <dir>/r3_llm_pkg1_<date> --wheels <dir> --dell-wheelhouse-sha <file>

The base model and torch are not shipped: dell already holds the SHA-identical model and the torch
2.5.1+cu121 wheelhouse; the package carries their expected SHA-256 and checks them before use.
Test prompts are never included (closed until the test stage).
"""
from __future__ import annotations

import argparse
import lzma
from pathlib import Path
import shutil
import tarfile

from intentcot.round3 import closed
from intentcot.round3.llm import data as D
from intentcot.round3.llm import run as RUN

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
CODE_FILES = ("intentcot/__init__.py", "intentcot/round2_1/__init__.py", "intentcot/round2_1/train/__init__.py",
              "intentcot/round2_1/train/trainer.py", "intentcot/round3/__init__.py", "intentcot/round3/closed.py",
              "intentcot/round3/llm/__init__.py", "intentcot/round3/llm/data.py", "intentcot/round3/llm/score.py",
              "intentcot/round3/llm/job.py", "intentcot/round3/llm/run.py")
PROMPT_FILES = ["%s_%s_T%d_prompts.jsonl" % (split, obs, T) for split in D.SPLITS for obs, T in D.CONDITIONS.values()]
WHEELS = ("transformers-4.57.6-py3-none-any.whl", "peft-0.17.1-py3-none-any.whl", "accelerate-1.10.1-py3-none-any.whl",
          "tokenizers-0.22.1-cp39-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.whl",
          "huggingface_hub-0.36.0-py3-none-any.whl")
REQUIREMENTS = ("torch==2.5.1+cu121", "transformers==4.57.6", "peft==0.17.1", "accelerate==1.10.1", "tokenizers==0.22.1",
                "huggingface-hub==0.36.0", "safetensors==0.8.0", "numpy==1.26.4")
SCRIPTS = ("setup_env.sh", "start.sh", "README.md")
FEATURES = ROOT / "data/intent/round3_features_v1"
MODEL_SHA = ROOT / "runs/round3/offline_llm/server_info/dell_model_sha256_20261031.txt"


def _copy_lf(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(src.read_bytes().replace(b"\r\n", b"\n"))


def build(pkg_dir, *, features_dir=FEATURES, wheels_dir, model_sha_file=MODEL_SHA, dell_wheelhouse_lines, repo=ROOT):
    pkg = Path(pkg_dir)
    if pkg.exists():
        raise FileExistsError(pkg)
    missing = [w for w in WHEELS if not (Path(wheels_dir) / w).is_file()]
    if missing:
        raise FileNotFoundError("wheels missing: %s" % ", ".join(missing))
    pkg.mkdir(parents=True)
    for rel in CODE_FILES:
        _copy_lf(Path(repo) / rel, pkg / "code" / rel)
    (pkg / "data").mkdir()
    for name in PROMPT_FILES:
        src = closed.check(Path(features_dir) / name)
        if name.startswith("test"):
            raise ValueError("test prompts never go into package 1")
        (pkg / "data" / (name + ".xz")).write_bytes(lzma.compress(src.read_bytes(), preset=9))
    (pkg / "wheels").mkdir()
    for name in WHEELS:
        shutil.copyfile(Path(wheels_dir) / name, pkg / "wheels" / name)
    for name in SCRIPTS:
        _copy_lf(HERE / "package_files" / name, pkg / name)
    _copy_lf(Path(model_sha_file), pkg / "model_expected.sha256")
    (pkg / "dell_wheelhouse_expected.sha256").write_text("".join(l.rstrip() + "\n" for l in dell_wheelhouse_lines),
                                                        encoding="utf-8", newline="\n")
    (pkg / "requirements_r3_llm.txt").write_text("\n".join(REQUIREMENTS) + "\n", encoding="utf-8", newline="\n")
    RUN.write_manifest(pkg, pkg / "MANIFEST.sha256")
    return pkg


def archive(pkg_dir):
    pkg = Path(pkg_dir)
    tar_path = pkg.parent / (pkg.name + ".tar")
    with tarfile.open(tar_path, "x") as tf:
        tf.add(pkg, arcname=pkg.name)
    digest = RUN._sha(tar_path)
    (pkg.parent / (tar_path.name + ".sha256")).write_text("%s  %s\n" % (digest, tar_path.name), encoding="utf-8",
                                                          newline="\n")
    return tar_path, digest


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--wheels", required=True)
    ap.add_argument("--dell-wheelhouse-sha", required=True)
    args = ap.parse_args()
    closed.enforce()
    lines = Path(args.dell_wheelhouse_sha).read_text(encoding="utf-8").splitlines()
    pkg = build(args.out, wheels_dir=args.wheels, dell_wheelhouse_lines=[l for l in lines if l.strip()])
    tar_path, digest = archive(pkg)
    print("%s  %s (%d bytes)" % (digest, tar_path, tar_path.stat().st_size))


if __name__ == "__main__":
    main()
