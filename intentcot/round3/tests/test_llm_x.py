"""Exploratory X1 (model scale) / X2 (A1 early windows), supplement_v1_addendum4."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from intentcot.round3.llm import data as D
from intentcot.round3.tests.test_llm import fake_rows, needs_tok, tiny, write_rows


def test_registered_conditions_unchanged_and_exploratory_windows_resolve(tmp_path):
    assert set(D.CONDITIONS) == {"primary", "S5", "S4"}
    assert D.EXPLORATORY_CONDITIONS == {"T2": ("full", 2), "T4": ("full", 4)}
    write_rows(tmp_path / "train_full_T2_prompts.jsonl", fake_rows(2))
    assert D.prompt_file(tmp_path, "train", "T2").name == "train_full_T2_prompts.jsonl"
    with pytest.raises(KeyError):
        D.prompt_file(tmp_path, "train", "T3")


def test_registered_plan_still_has_ten_jobs():
    from intentcot.round3.llm import run as RUN
    jobs = RUN.plan_jobs({c: 10 for c in D.CONDITIONS}, {c: 1.0 for c in D.CONDITIONS})
    assert len(jobs) == 10


@pytest.fixture(scope="module")
def tok():
    from intentcot.round3.tests.test_llm import SNAPSHOT
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(SNAPSHOT), local_files_only=True)


@needs_tok
def test_train_score_records_the_spec_base_model(tmp_path, tok):
    from intentcot.round3.llm import job as J
    data = tmp_path / "data"
    write_rows(data / "train_full_T2_prompts.jsonl", fake_rows(4, seed=1))
    write_rows(data / "validation_full_T2_prompts.jsonl", fake_rows(3, seed=2))
    spec = {"job_id": "A1_T2_s0", "kind": "train_score", "condition": "T2", "seed": 0, "model_dir": "unused",
            "data_dir": str(data), "out_dir": str(tmp_path / "out"), "device": "cpu", "epochs": 1,
            "max_train": None, "max_val": None, "base_model_id": "Qwen/Qwen2.5-0.5B-Instruct@7ae5576"}
    status = J.run_job(spec, loaders={"tokenizer": lambda d: tok, "model": lambda d: tiny(len(tok))})
    assert status["state"] == "COMPLETED", status.get("error")
    cfg = json.loads((tmp_path / "out" / "config.json").read_text())
    assert cfg["base_model"] == "Qwen/Qwen2.5-0.5B-Instruct@7ae5576" and cfg["condition"] == "T2"


def test_testjob_prompt_stem_and_shift_flag():
    from intentcot.round3.llm import testjob as TJ
    assert TJ.prompt_stem("test", "T4") == "test_full_T4_prompts.jsonl"
    assert TJ.wants_shift({"condition": "primary"}) and not TJ.wants_shift({"condition": "primary", "shift": False})
    assert not TJ.wants_shift({"condition": "T2"})


def test_hosts_allow_only_their_registered_gpus():
    from intentcot.round3.llm import xrun as X
    assert X.allowed("dell") == (0, 1, 2) and X.allowed("asus") == (0,)
    with pytest.raises(ValueError):
        X.parse_gpus("asus", "1")
    with pytest.raises(ValueError):
        X.parse_gpus("dell", "3")
    csv = "0, %s, 604 MiB\n1, GPU-x, 2277 MiB\n" % X.UUIDS["asus"][0]
    assert X.check_gpus("asus", (0,), csv, "GPU-x, 99\n") == []
    assert X.check_gpus("asus", (0,), csv.replace("604", "4000"), "") != []


def test_x_selection_picks_epochs_and_records_run_paths(tmp_path):
    from intentcot.round3 import select as SEL
    from intentcot.round3.features import LABELS
    from intentcot.round3.llm import xselect as XS
    ids = ["YearZeroLE/1/%d" % i for i in range(12)]
    truth = [LABELS[i % 6] for i in range(12)]
    ref = dict(zip(ids, truth))
    job = tmp_path / "jobs" / "X1_0.5B_s0"
    for e, wrong in ((1, 4), (2, 1), (3, 1)):
        preds = [LABELS[(LABELS.index(t) + (1 if i < wrong else 0)) % 6] for i, t in enumerate(truth)]
        rows = []
        for s, t, p in zip(ids, truth, preds):
            sc = [-5.0] * 6
            sc[LABELS.index(p)] = -0.1
            rows.append({"sample_id": s, "label": t, "scores": sc, "pred": p})
        write_rows(job / "scores" / ("epoch_%d.jsonl" % e), rows)
    (job / "adapters_sha256.json").write_text(json.dumps({str(e): {"adapter_model.safetensors": "%064d" % e} for e in (1, 2, 3)}))
    out = XS.select_runs(tmp_path / "jobs", ["X1_0.5B_s0"], ref, remote_dir="/home/asus/x/run_01")
    r = out["X1_0.5B_s0"]
    assert r["selected_epoch"] == 2
    assert r["adapter_dir"] == "/home/asus/x/run_01/jobs/X1_0.5B_s0/train/epoch_2/adapter"
    assert r["adapter_sha256"]["adapter_model.safetensors"] == "%064d" % 2
    assert r["validation_macro_f1"] == SEL.a1_job(job, ref)["validation_macro_f1"]


def test_x_train_plans_follow_the_registration():
    from intentcot.round3.llm import xpackage as XP
    x1 = XP.train_plan("X1")
    assert x1["host"] == "asus" and sorted(x1["models"]) == ["0.5B", "1.5B"]
    assert sorted(j["job_id"] for j in x1["jobs"]) == sorted("X1_%s_s%d" % (m, s) for m in ("0.5B", "1.5B") for s in (0, 1, 2))
    assert all(j["condition"] == "primary" and j["kind"] == "train_score" and j["epochs"] == 3 for j in x1["jobs"])
    assert {j["base_model_id"] for j in x1["jobs"]} == {
        "Qwen/Qwen2.5-0.5B-Instruct@7ae557604adf67be50417f59c2c2f167def9a775",
        "Qwen/Qwen2.5-1.5B-Instruct@989aa7980e4cf806f80c7fef2b1adb7bc71aa306"}
    x2 = XP.train_plan("X2")
    assert x2["host"] == "dell" and list(x2["models"]) == ["7B"]
    assert sorted(j["job_id"] for j in x2["jobs"]) == sorted("X2_T%d_s%d" % (T, s) for T in (2, 4) for s in (0, 1, 2))


def test_x_train_package_has_only_needed_train_validation_prompts(tmp_path):
    from intentcot.round3.llm import run as RUN
    from intentcot.round3.llm import xpackage as XP
    if not (XP.SUPP / "train_full_T2_prompts.jsonl").is_file():
        pytest.skip("features not built")
    pkg = XP.build_train(tmp_path / "pkg", "X2")
    names = sorted(p.name for p in (pkg / "data").iterdir())
    assert names == sorted("%s_full_T%d_prompts.jsonl.xz" % (s, T) for s in ("train", "validation") for T in (2, 4))
    assert RUN.verify_manifest(pkg, pkg / "MANIFEST.sha256") == []
    assert (pkg / "python_path.txt").read_text().strip().endswith("/venv/bin/python")
    assert b"\r\n" not in (pkg / "start_x.sh").read_bytes()


def test_host_versions_use_package_metadata_and_check_cuda_separately():
    from intentcot.round3.llm import xrun as X
    assert X.VERSIONS["asus"]["torch"] == "2.5.1" and X.TORCH_CUDA == {"dell": "12.1", "asus": "12.4"}
    assert X.env_problems("asus", {"versions": dict(X.VERSIONS["asus"]), "torch_cuda": "12.4", "cuda_available": True}) == []
    assert X.env_problems("asus", {"versions": dict(X.VERSIONS["asus"]), "torch_cuda": "12.1", "cuda_available": True})


@pytest.mark.parametrize("bad", ["C:/Program Files/Git/home/user/x/run_01", "home/user/x/run_01", "/home/user/x\\run_01", "/home/user/x/run_01/"])
def test_x_selection_refuses_a_remote_dir_that_is_not_a_posix_path(bad):
    # Git Bash rewrites a leading /home/... argument into C:/Program Files/Git/home/... (x2 test v1 failed on it)
    from intentcot.round3.llm import xselect as XS
    with pytest.raises(ValueError):
        XS.check_remote_dir(bad)
    assert XS.check_remote_dir("/home/user/x/run_01") == "/home/user/x/run_01"


def test_x_selection_run_dir_relative_to_repo_root(monkeypatch):
    from intentcot.round3.llm import xselect as XS
    monkeypatch.chdir(XS.ROOT)
    assert XS.repo_relative("runs/round3/X2/x2_train_01") == "runs/round3/X2/x2_train_01"
    assert XS.repo_relative(XS.ROOT / "runs/round3/X2/x2_train_01") == "runs/round3/X2/x2_train_01"


def test_local_plan_maps_remote_adapters_and_models_to_local_copies(tmp_path):
    from intentcot.round3.llm import xlocal as XL
    plan = {"host": "asus", "models": {"0.5B": {"dir": "/home/asus/m/Qwen2.5-0.5B-Instruct", "expected": "model_expected_0.5B.sha256"}},
            "jobs": [{"job_id": "X1_0.5B_s0", "kind": "a1_test", "condition": "primary", "seed": 0, "model": "0.5B",
                      "adapter_dir": "/home/asus/x/x1_train_02/jobs/X1_0.5B_s0/train/epoch_3/adapter",
                      "adapter_sha256": {"a": "b"}, "shift": False}]}
    local = XL.localize(plan, tmp_path / "adapters", {"0.5B": tmp_path / "Qwen2.5-0.5B-Instruct"})
    j = local["jobs"][0]
    assert j["adapter_dir"] == str(tmp_path / "adapters" / "X1_0.5B_s0")
    assert j["remote_adapter_dir"].startswith("/home/asus/") and j["adapter_sha256"] == {"a": "b"}
    assert local["models"]["0.5B"]["dir"] == str(tmp_path / "Qwen2.5-0.5B-Instruct")
    assert local["host"] == "desktop" and plan["host"] == "asus"
