"""Test stage on mu72 for the X7 / X8 jobs trained there (teststage.mu72_stage; X7 implementation note supplement 4
section 4, X8 supplement 2 section 4). Fake data only: a tiny X7-GR model as a cpu_mu72 job, fake test and shift files.
Run with .venv/x7."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import tarfile

import pytest

from intentcot.round3 import closed as C
from intentcot.round3.tests.test_x6 import fake_npz
from intentcot.round3.teststage import mu72_stage as MS
from intentcot.round3.teststage import predict as P
from intentcot.round3.teststage import x3metrics as X3M
from intentcot.round3.teststage.x7predict import FEATURE_FILES

pytest.importorskip("torch")


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _root(tmp_path, monkeypatch):
    from intentcot.round3.x7 import job as XJ
    from intentcot.round3.x7 import remote
    root = tmp_path / "root"
    feat = root / "data/intent/round3_features_v1"
    for obs, nat in (("full", False), ("natural", True)):
        fake_npz(feat / ("train_%s_T16.npz" % obs), 120, 1, nat)
        fake_npz(feat / ("validation_%s_T16.npz" % obs), 60, 2, nat)
    for rel in FEATURE_FILES:
        path = root / "data/intent" / rel
        if rel.endswith(".npz"):
            fake_npz(path, 30, 3, "natural" in rel)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('{"sample_id": "x"}\n')
    for rel, names in (("runs/round3/R3-01/features_manifest.json", ["validation_full_T16.npz", "validation_natural_T16.npz"]),):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(json.dumps({"files_sha256": {n: _sha(feat / n) for n in names}}))
    (root / MS.R3_05).parent.mkdir(parents=True, exist_ok=True)
    (root / MS.R3_05).write_text(json.dumps({"files_sha256": {rel: _sha(root / "data/intent" / rel) for rel in FEATURE_FILES}}))
    jdir = root / "runs/round3/X7/train_cpu_mu72_01/jobs/X7-GR_primary_s0"
    spec = {"job_id": "X7-GR_primary_s0", "model": "X7-GR", "condition": "primary", "seed": 0, "queue": "cpu_mu72",
            "data_dir": str(feat), "out_dir": str(jdir), "device": "cpu",
            "grid": [{"E": 16, "H": 16, "dropout": 0.0}], "max_epochs": 2, "patience": 2}
    assert XJ.run_job(spec)["state"] == "COMPLETED"
    rel = lambda p: p.relative_to(root).as_posix()  # noqa: E731
    sel = {"selected": {"X7-GR_primary_s0": {"model": "X7-GR", "condition": "primary", "seed": 0, "queue": "cpu_mu72",
                                             "model_file": rel(jdir / "model.pt"), "model_sha256": _sha(jdir / "model.pt"),
                                             "val_predictions": rel(jdir / "val_predictions.jsonl"),
                                             "val_predictions_sha256": _sha(jdir / "val_predictions.jsonl")}}}
    (root / MS.SELECTION["X7"]).parent.mkdir(parents=True, exist_ok=True)
    (root / MS.SELECTION["X7"]).write_text(json.dumps(sel))
    monkeypatch.setattr(C, "enforce", lambda *a, **k: None)
    monkeypatch.setattr(X3M, "_committed", lambda p: True)
    monkeypatch.setattr(remote, "code_files", lambda: [])
    return root


def _use_root(monkeypatch, root):
    monkeypatch.setattr(MS, "ROOT", root)
    monkeypatch.setattr(P, "FEAT", root / "data/intent/round3_features_v1")
    monkeypatch.setattr(P, "SHIFT_FEAT", root / "data/intent/round3_shift_features_v1")


def test_pack_run_receive_on_fake_data(tmp_path, monkeypatch):
    root = _root(tmp_path, monkeypatch)
    _use_root(monkeypatch, root)
    pkg = tmp_path / "pkg.tar"
    digest, stage = MS.pack(["X7"], pkg)
    assert stage["experiments"]["X7"]["jobs"] == ["X7-GR_primary_s0"] and _sha(pkg) == digest
    with tarfile.open(pkg) as tf:
        names = tf.getnames()
    assert not any("round3_features_v1/train_" in n for n in names)   # validation and test features only
    assert {"data/intent/" + r for r in FEATURE_FILES} <= set(names) and MS.LISTING in names
    remote_dir = tmp_path / "mu72"
    with tarfile.open(pkg) as tf:
        tf.extractall(remote_dir)
    _use_root(monkeypatch, remote_dir)
    with pytest.raises(SystemExit, match="separate processes"):
        MS.run(["cpu_mu72", "pf"])
    out_digest = MS.run(["cpu_mu72"])
    out_tar = remote_dir / "mu72_stage_out_cpu_mu72.tar"
    man = json.loads((remote_dir / "runs/round3/X7/predictions_manifest_cpu_mu72.json").read_text())
    assert man["validation_rescore_changed"] == {"X7-GR_primary_s0": 0} and man["tolerance"] == 0
    assert sorted(man["files_sha256"]) == sorted("%s/X7-GR_primary_s0.jsonl" % w
                                                 for w in ("test_primary", "shift/SH1", "shift/SH2", "shift/SH3"))
    assert man["selection_x7_sha256"] == _sha(root / MS.SELECTION["X7"])
    _use_root(monkeypatch, root)
    with pytest.raises(SystemExit, match="SHA differs"):
        MS.receive(out_tar, "0" * 64)
    placed = MS.receive(out_tar, out_digest)
    assert "runs/round3/X7/predictions_manifest_cpu_mu72.json" in placed and len(placed) == 5
    rows = (root / "runs/round3/X7/predictions/test_primary/X7-GR_primary_s0.jsonl").read_text().splitlines()
    assert len(rows) == 30 and set(json.loads(rows[0])) == {"sample_id", "label", "pred"}
    with pytest.raises(SystemExit, match="exists"):
        MS.receive(out_tar, out_digest)


def test_run_stops_on_a_changed_package_file(tmp_path, monkeypatch):
    root = _root(tmp_path, monkeypatch)
    _use_root(monkeypatch, root)
    MS.pack(["X7"], tmp_path / "pkg.tar")
    remote_dir = tmp_path / "mu72"
    with tarfile.open(tmp_path / "pkg.tar") as tf:
        tf.extractall(remote_dir)
    vp = next(remote_dir.rglob("val_predictions.jsonl"))
    vp.write_text(vp.read_text().replace('"pred": "', '"pred": "x', 1))
    _use_root(monkeypatch, remote_dir)
    with pytest.raises(SystemExit, match="package files differ"):
        MS.run(["cpu_mu72"])
    assert not (remote_dir / "runs/round3/X7/predictions").exists()


def test_receive_refuses_unlisted_files_and_uncommitted_selection(tmp_path, monkeypatch):
    root = _root(tmp_path, monkeypatch)
    _use_root(monkeypatch, root)
    sel_sha = _sha(root / MS.SELECTION["X7"])
    pred = b'{"sample_id": "a", "label": "x", "pred": "y"}\n'
    man = {"selection_x7_sha256": sel_sha, "files_sha256": {"test_primary/J.jsonl": hashlib.sha256(pred).hexdigest()}}
    entries = [("runs/round3/X7/predictions_manifest_cpu_mu72.json", json.dumps(man).encode()),
               ("runs/round3/X7/predictions/test_primary/J.jsonl", pred), ("runs/round3/X7/extra.txt", b"x")]
    tar = tmp_path / "out.tar"
    MS._write_tar(tar, entries)
    with pytest.raises(SystemExit, match="unexpected files"):
        MS.receive(tar, _sha(tar))
    MS._write_tar(tar, entries[:2])
    monkeypatch.setattr(X3M, "_committed", lambda p: False)
    with pytest.raises(SystemExit, match="committed"):
        MS.receive(tar, _sha(tar))
    monkeypatch.setattr(X3M, "_committed", lambda p: True)
    assert len(MS.receive(tar, _sha(tar))) == 2


def test_queues_tolerances_and_job_filter():
    assert MS.QUEUES == {"X7": ("pf", "cpu_mu72"), "X8": ("gpu_mu72",)}
    assert MS.TOLERANCE == {"pf": 12, "cpu_mu72": 0, "gpu_mu72": 12}
    assert MS.DEVICE == {"pf": "cuda", "cpu_mu72": "cpu", "gpu_mu72": "cuda"}
    sel = {"selected": {"a": {"queue": "cpu"}, "b": {"queue": "pf"}, "c": {"queue": "cpu_mu72"}, "d": {"queue": "gpu_mu72"}}}
    assert MS.remote_jobs(sel, "X7") == ["b", "c"] and MS.remote_jobs(sel, "X8") == ["d"]
    assert io is not None
