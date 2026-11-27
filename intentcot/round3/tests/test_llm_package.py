"""Package 1 builder: code, train / validation prompts only, wheels, scripts, complete SHA manifest."""
import json
import lzma
import tarfile

import pytest

from intentcot.round3.llm import package as P
from intentcot.round3.llm import run as RUN


def _inputs(tmp_path):
    features = tmp_path / "features"
    features.mkdir()
    for name in P.PROMPT_FILES + ["test_full_T16_prompts.jsonl", "train_full_T16.npz"]:
        (features / name).write_text(json.dumps({"sample_id": "m/1/0", "label": "gain_height", "prompt": name}) + "\n",
                                     encoding="utf-8")
    wheels = tmp_path / "wheels"
    wheels.mkdir()
    for name in P.WHEELS:
        (wheels / name).write_bytes(name.encode())
    model_sha = tmp_path / "model.sha256"
    model_sha.write_text("ab  config.json\n", encoding="utf-8")
    return features, wheels, model_sha


def test_build_contains_only_train_validation_prompts_and_verifies(tmp_path):
    features, wheels, model_sha = _inputs(tmp_path)
    pkg = tmp_path / "pkg"
    P.build(pkg, features_dir=features, wheels_dir=wheels, model_sha_file=model_sha,
            dell_wheelhouse_lines=["cd  virtualenv.pyz"])
    data = sorted(p.name for p in (pkg / "data").iterdir())
    assert data == sorted(n + ".xz" for n in P.PROMPT_FILES)
    assert not any("test" in n for n in data)
    assert json.loads(lzma.decompress((pkg / "data" / (P.PROMPT_FILES[0] + ".xz")).read_bytes()))["prompt"] == P.PROMPT_FILES[0]
    for rel in P.CODE_FILES:
        assert (pkg / "code" / rel).is_file()
    for name in ("setup_env.sh", "start.sh", "README.md", "requirements_r3_llm.txt", "model_expected.sha256",
                 "dell_wheelhouse_expected.sha256"):
        assert (pkg / name).is_file()
    reqs = (pkg / "requirements_r3_llm.txt").read_text(encoding="utf-8").split()
    assert "torch==2.5.1+cu121" in reqs and "transformers==4.57.6" in reqs and not any("vllm" in r for r in reqs)
    assert RUN.verify_manifest(pkg, pkg / "MANIFEST.sha256") == []
    for script in ("setup_env.sh", "start.sh"):
        assert b"\r" not in (pkg / script).read_bytes()


def test_build_refuses_an_existing_directory_and_missing_wheels(tmp_path):
    features, wheels, model_sha = _inputs(tmp_path)
    (tmp_path / "pkg").mkdir()
    with pytest.raises(FileExistsError):
        P.build(tmp_path / "pkg", features_dir=features, wheels_dir=wheels, model_sha_file=model_sha, dell_wheelhouse_lines=[])
    (wheels / P.WHEELS[0]).unlink()
    with pytest.raises(FileNotFoundError):
        P.build(tmp_path / "pkg2", features_dir=features, wheels_dir=wheels, model_sha_file=model_sha, dell_wheelhouse_lines=[])


def test_archive_has_one_top_directory_and_a_sha_file(tmp_path):
    features, wheels, model_sha = _inputs(tmp_path)
    pkg = tmp_path / "r3_llm_pkg1_test"
    P.build(pkg, features_dir=features, wheels_dir=wheels, model_sha_file=model_sha, dell_wheelhouse_lines=[])
    tar_path, digest = P.archive(pkg)
    with tarfile.open(tar_path) as tf:
        assert {n.split("/")[0] for n in tf.getnames()} == {pkg.name}
    assert (tar_path.parent / (tar_path.name + ".sha256")).read_text(encoding="utf-8").split()[0] == digest
