"""R3-02 package builder: code, train / validation feature arrays only, CPU wheels, scripts, manifest."""
import pytest

from intentcot.round3.llm import run as RUN
from intentcot.round3.small import package as P


def _inputs(tmp_path):
    features = tmp_path / "features"
    features.mkdir()
    for name in P.FEATURE_FILES + ["test_full_T16.npz", "train_full_T16_prompts.jsonl"]:
        (features / name).write_bytes(name.encode())
    wheels = tmp_path / "wheels"
    wheels.mkdir()
    for name in P.WHEELS:
        (wheels / name).write_bytes(name.encode())
    return features, wheels


def test_build_contains_train_validation_arrays_only_and_verifies(tmp_path):
    features, wheels = _inputs(tmp_path)
    pkg = P.build(tmp_path / "pkg", features_dir=features, wheels_dir=wheels, dell_wheelhouse_lines=["ab  virtualenv.pyz"])
    assert sorted(p.name for p in (pkg / "data").iterdir()) == sorted(P.FEATURE_FILES)
    for rel in P.CODE_FILES:
        assert (pkg / "code" / rel).is_file()
    reqs = (pkg / "requirements_r3_small.txt").read_text(encoding="utf-8").split()
    assert "scikit-learn==1.5.2" in reqs and "torch==2.5.1+cu121" in reqs
    assert RUN.verify_manifest(pkg, pkg / "MANIFEST.sha256") == []
    for script in ("setup_env_small.sh", "start_small.sh"):
        data = (pkg / script).read_bytes()
        assert b"\r" not in data and b"CUDA_VISIBLE_DEVICES" in data or script == "setup_env_small.sh"


def test_build_refuses_existing_directory_and_missing_wheels(tmp_path):
    features, wheels = _inputs(tmp_path)
    (tmp_path / "pkg").mkdir()
    with pytest.raises(FileExistsError):
        P.build(tmp_path / "pkg", features_dir=features, wheels_dir=wheels, dell_wheelhouse_lines=[])
    (wheels / P.WHEELS[0]).unlink()
    with pytest.raises(FileNotFoundError):
        P.build(tmp_path / "pkg2", features_dir=features, wheels_dir=wheels, dell_wheelhouse_lines=[])


def _wheel(path, name, version, requires):
    import zipfile
    meta = "Metadata-Version: 2.1\nName: %s\nVersion: %s\n" % (name, version) + "".join("Requires-Dist: %s\n" % r for r in requires)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("%s-%s.dist-info/METADATA" % (name.replace("-", "_"), version), meta)
    return path


def test_missing_dependencies_finds_what_neither_the_package_nor_dell_provides(tmp_path):
    _wheel(tmp_path / "joblib-1.6.0-py3-none-any.whl", "joblib", "1.6.0", ["cloudpickle>=3.0"])
    _wheel(tmp_path / "scikit_learn-1.5.2-cp310-cp310-manylinux_2_17_x86_64.whl", "scikit-learn", "1.5.2",
           ["numpy>=1.19.5", "joblib>=1.2.0", "pytest>=7; extra == 'tests'", "tomli; python_version < '3.10'"])
    dell = ["ab  numpy-1.26.4-cp310-cp310-manylinux_2_17_x86_64.whl"]
    assert P.missing_dependencies(tmp_path, dell) == ["joblib requires cloudpickle>=3.0"]
    _wheel(tmp_path / "cloudpickle-3.1.2-py3-none-any.whl", "cloudpickle", "3.1.2", [])
    assert P.missing_dependencies(tmp_path, dell) == []


def test_shipped_wheels_include_cloudpickle_for_joblib():
    assert "cloudpickle-3.1.2-py3-none-any.whl" in P.WHEELS and "cloudpickle==3.1.2" in P.REQUIREMENTS
