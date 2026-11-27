"""Build the R3-02 package on the desktop: code, train / validation feature arrays, CPU wheels, scripts.

    python -m intentcot.round3.small.package --out <dir>/r3_small_pkg_<date> --wheels <dir> --dell-wheelhouse-sha <file>

torch and numpy come from the existing dell wheelhouse (checked by SHA); test features are never included.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil

from intentcot.round3 import closed
from intentcot.round3.llm import package as LP
from intentcot.round3.llm import run as RUN
from intentcot.round3.small import data as D

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
CODE_FILES = ("intentcot/__init__.py", "intentcot/round3/__init__.py", "intentcot/round3/closed.py",
              "intentcot/round3/features.py", "intentcot/round3/llm/__init__.py", "intentcot/round3/llm/run.py",
              "intentcot/round3/small/__init__.py", "intentcot/round3/small/data.py", "intentcot/round3/small/models.py",
              "intentcot/round3/small/job.py", "intentcot/round3/small/run.py")
FEATURE_FILES = ["%s_%s_T%d.npz" % (split, obs, T) for split in D.SPLITS for obs, T in D.CONDITIONS.values()]
WHEELS = ("scikit_learn-1.5.2-cp310-cp310-manylinux_2_17_x86_64.manylinux2014_x86_64.whl",
          "scipy-1.15.3-cp310-cp310-manylinux_2_17_x86_64.manylinux2014_x86_64.whl",
          "joblib-1.6.0-py3-none-any.whl", "threadpoolctl-3.7.0-py3-none-any.whl",
          "cloudpickle-3.1.2-py3-none-any.whl")  # v2: joblib 1.6.0 requires cloudpickle>=3.0
REQUIREMENTS = ("torch==2.5.1+cu121", "numpy==1.26.4", "scikit-learn==1.5.2", "scipy==1.15.3", "joblib==1.6.0",
                "threadpoolctl==3.7.0", "cloudpickle==3.1.2")
SCRIPTS = ("setup_env_small.sh", "start_small.sh")


MARKER_ENV = {"python_version": "3.10", "python_full_version": "3.10.12", "sys_platform": "linux",
              "platform_system": "Linux", "platform_machine": "x86_64", "os_name": "posix",
              "implementation_name": "cpython", "platform_python_implementation": "CPython", "extra": ""}


def _wheel_meta(path):
    import zipfile
    with zipfile.ZipFile(path) as z:
        name = next(n for n in z.namelist() if n.endswith(".dist-info/METADATA"))
        text = z.read(name).decode("utf-8")
    head = text.split("\n\n", 1)[0].splitlines()
    get = lambda key: [l.split(":", 1)[1].strip() for l in head if l.startswith(key + ":")]  # noqa: E731
    return get("Name")[0], get("Version")[0], get("Requires-Dist")


def missing_dependencies(wheels_dir, dell_wheelhouse_lines):
    """Requirements of the shipped wheels (linux, CPython 3.10, no extras) that neither the shipped wheels nor
    the dell wheelhouse list satisfy."""
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name
    available, shipped = {}, []
    for line in dell_wheelhouse_lines:
        fname = line.split()[-1]
        if fname.endswith(".whl"):
            parts = fname.split("-")
            available[canonicalize_name(parts[0])] = parts[1]
    for wheel in sorted(Path(wheels_dir).glob("*.whl")):
        name, version, requires = _wheel_meta(wheel)
        available[canonicalize_name(name)] = version
        shipped.append((name, requires))
    problems = []
    for name, requires in shipped:
        for text in requires:
            req = Requirement(text)
            if req.marker is not None and not req.marker.evaluate(MARKER_ENV):
                continue
            have = available.get(canonicalize_name(req.name))
            if have is None or not req.specifier.contains(have.split("+")[0], prereleases=True):
                problems.append("%s requires %s" % (name, text))
    return problems


def build(pkg_dir, *, features_dir=LP.FEATURES, wheels_dir, dell_wheelhouse_lines, repo=ROOT):
    pkg = Path(pkg_dir)
    if pkg.exists():
        raise FileExistsError(pkg)
    missing = [w for w in WHEELS if not (Path(wheels_dir) / w).is_file()]
    if missing:
        raise FileNotFoundError("wheels missing: %s" % ", ".join(missing))
    pkg.mkdir(parents=True)
    for rel in CODE_FILES:
        LP._copy_lf(Path(repo) / rel, pkg / "code" / rel)
    (pkg / "data").mkdir()
    for name in FEATURE_FILES:
        shutil.copyfile(closed.check(Path(features_dir) / name), pkg / "data" / name)
    (pkg / "wheels").mkdir()
    for name in WHEELS:
        shutil.copyfile(Path(wheels_dir) / name, pkg / "wheels" / name)
    for name in SCRIPTS:
        LP._copy_lf(HERE / "package_files" / name, pkg / name)
    (pkg / "dell_wheelhouse_expected.sha256").write_text("".join(l.rstrip() + "\n" for l in dell_wheelhouse_lines),
                                                        encoding="utf-8", newline="\n")
    (pkg / "requirements_r3_small.txt").write_text("\n".join(REQUIREMENTS) + "\n", encoding="utf-8", newline="\n")
    RUN.write_manifest(pkg, pkg / "MANIFEST.sha256")
    return pkg


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--wheels", required=True)
    ap.add_argument("--dell-wheelhouse-sha", required=True)
    args = ap.parse_args()
    closed.enforce()
    lines = [l for l in Path(args.dell_wheelhouse_sha).read_text(encoding="utf-8").splitlines() if l.strip()]
    problems = missing_dependencies(args.wheels, lines)
    if problems:
        raise SystemExit("dependencies missing from the package and the dell wheelhouse: %s" % problems)
    tar_path, digest = LP.archive(build(args.out, wheels_dir=args.wheels, dell_wheelhouse_lines=lines))
    print("%s  %s (%d bytes)" % (digest, tar_path, tar_path.stat().st_size))


if __name__ == "__main__":
    main()
