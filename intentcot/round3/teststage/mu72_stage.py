"""Test stage on mu72 for the X7 / X8 jobs trained there (X7 implementation note supplements 3 and 4 section 4, X8
supplement 2 section 4), after the selection files are committed.

    desktop: python -m intentcot.round3.teststage.mu72_stage pack --experiment X7 --experiment X8 --out <pkg.tar>
    mu72:    python -m intentcot.round3.teststage.mu72_stage run --queue cpu_mu72      (inside the unpacked package)
             python -m intentcot.round3.teststage.mu72_stage run --queue pf --queue gpu_mu72
    desktop: python -m intentcot.round3.teststage.mu72_stage receive --tar <returned tar> --sha256 <digest>

pack: the selected models of queues pf / cpu_mu72 (X7) and gpu_mu72 (X8), SHA-checked against the committed selection
files; their validation predictions; the validation features (R3-01 manifest) and the test and planner-shift features
(R3-05 test_features_manifest); the code (x7.remote.code_files); PACKAGE.sha256.json. run: checks every SHA, re-scores
the validation maps on the job's device (pf and gpu_mu72 on the GPU, at most 12 of 2,400 changed; cpu_mu72 on the CPU,
none changed) and stops on any excess, and only then reads the test files and predicts, without refit (primary models:
test primary and SH1-SH3; natural-visibility models: test natural). It writes runs/round3/<X7|X8>/predictions/... and
runs/round3/<X7|X8>/predictions_manifest_<queue>.json and packs them. receive: checks the returned tar and every file
against its manifest and the committed selection file, then places them in the repository. The mu72 package and its
outputs are deleted afterwards (recorded in the run record).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import tarfile

from intentcot.round3 import closed
from intentcot.round3.features import LABELS

ROOT = closed.ROOT
QUEUES = {"X7": ("pf", "cpu_mu72"), "X8": ("gpu_mu72",)}
SELECTION = {"X7": "runs/round3/selection/selection_x7.json", "X8": "runs/round3/selection/selection_x8.json"}
TOLERANCE = {"pf": 12, "cpu_mu72": 0, "gpu_mu72": 12}
DEVICE = {"pf": "cuda", "cpu_mu72": "cpu", "gpu_mu72": "cuda"}
VALIDATION = ("validation_full_T16.npz", "validation_natural_T16.npz")
R3_01 = "runs/round3/R3-01/features_manifest.json"
R3_05 = "runs/round3/R3-05/test_features_manifest.json"
STAGE = "MU72_STAGE.json"
LISTING = "PACKAGE.sha256.json"


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def remote_jobs(sel, experiment):
    return sorted(j for j, s in sel["selected"].items() if s["queue"] in QUEUES[experiment])


# ---------------------------------------------------------------- desktop: pack

def pack(experiments, out):
    from intentcot.round3.teststage import gate as G
    from intentcot.round3.teststage import x3metrics as X3M
    from intentcot.round3.teststage.x7predict import FEATURE_FILES
    from intentcot.round3.x7 import remote
    closed.enforce(G.TEST_GUARD)
    out = Path(out)
    if out.exists():
        raise SystemExit("%s exists" % out)
    entries, stage = [], {"experiments": {}, "code_commit": subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip(),
        "packed": datetime.now(timezone.utc).isoformat()}
    for exp in experiments:
        if not X3M._committed(ROOT / SELECTION[exp]):
            raise SystemExit("%s must be committed first" % SELECTION[exp])
        sel = json.loads((ROOT / SELECTION[exp]).read_text(encoding="utf-8"))
        jobs = remote_jobs(sel, exp)
        for job in jobs:
            s = sel["selected"][job]
            for key, sha_key in (("model_file", "model_sha256"), ("val_predictions", "val_predictions_sha256")):
                data = (ROOT / s[key]).read_bytes()
                if _sha(data) != s[sha_key]:
                    raise SystemExit("STOP: %s of %s differs from %s" % (key, job, SELECTION[exp]))
                entries.append((s[key], data))
        entries.append((SELECTION[exp], (ROOT / SELECTION[exp]).read_bytes()))
        stage["experiments"][exp] = {"selection_sha256": _sha((ROOT / SELECTION[exp]).read_bytes()), "jobs": jobs}
    registered = json.loads((ROOT / R3_01).read_text(encoding="utf-8"))["files_sha256"]
    for name in VALIDATION:
        data = (ROOT / "data/intent/round3_features_v1" / name).read_bytes()
        if _sha(data) != registered[name]:
            raise SystemExit("STOP: %s differs from the R3-01 manifest" % name)
        entries.append(("data/intent/round3_features_v1/" + name, data))
    test_manifest = json.loads((ROOT / R3_05).read_text(encoding="utf-8"))["files_sha256"]
    for rel in FEATURE_FILES:
        data = (ROOT / "data/intent" / rel).read_bytes()
        if _sha(data) != test_manifest[rel]:
            raise SystemExit("STOP: test feature file changed: %s" % rel)
        entries.append(("data/intent/" + rel, data))
    entries += [(R3_01, (ROOT / R3_01).read_bytes()), (R3_05, (ROOT / R3_05).read_bytes())]
    entries += [(p.relative_to(ROOT).as_posix(), p.read_bytes()) for p in remote.code_files()]
    entries.append((STAGE, json.dumps(stage, indent=1).encode("utf-8")))
    listing = {rel: _sha(data) for rel, data in entries}
    _write_tar(out, entries + [(LISTING, json.dumps(listing, indent=1).encode("utf-8"))])
    digest = _sha(out.read_bytes())
    Path(str(out) + ".sha256").write_text("%s  %s\n" % (digest, out.name), encoding="utf-8", newline="\n")
    return digest, stage


def _write_tar(out, entries):
    with tarfile.open(out, "w") as tf:
        for rel, data in entries:
            info = tarfile.TarInfo(rel)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))


# ---------------------------------------------------------------- mu72: run

def check_listing(base):
    listing = json.loads((base / LISTING).read_text(encoding="utf-8"))
    bad = [rel for rel, digest in listing.items() if _sha((base / rel).read_bytes()) != digest]
    if bad:
        raise SystemExit("STOP: package files differ from %s: %s" % (LISTING, bad[:5]))
    return listing


def run(queues):
    """One process per device kind, as on the desktop: the CPU queue without the GPU determinism switches its jobs were
    trained without, the GPU queues with them."""
    kinds = {DEVICE[q] for q in queues}
    if len(kinds) != 1:
        raise SystemExit("run the CPU queue and the GPU queues in separate processes")
    out_tar = "mu72_stage_out_%s.tar" % "_".join(sorted(queues))
    from intentcot.round3.small import data as D
    from intentcot.round3.teststage import gate as G
    from intentcot.round3.teststage import predict as P
    from intentcot.round3.teststage.x7predict import FEATURE_FILES, rescore_check
    closed.enforce(G.TEST_GUARD)
    base = ROOT
    check_listing(base)
    stage = json.loads((base / STAGE).read_text(encoding="utf-8"))
    import torch
    torch.set_num_threads(1)
    from threadpoolctl import threadpool_limits
    from intentcot.round3.x7 import job as XJ
    if kinds == {"cuda"}:
        XJ.deterministic_gpu()
    loaded, rescored = {}, {}
    with threadpool_limits(limits=1):
        for exp, info in stage["experiments"].items():
            sel = json.loads((base / SELECTION[exp]).read_text(encoding="utf-8"))
            if _sha((base / SELECTION[exp]).read_bytes()) != info["selection_sha256"]:
                raise SystemExit("STOP: %s differs from the packed one" % SELECTION[exp])
            infer = _infer(exp)
            jobs = [j for j in info["jobs"] if sel["selected"][j]["queue"] in queues]
            if exp == "X7" and any(sel["selected"][j]["queue"] == "pf" for j in jobs):
                from intentcot.round3.x7 import pfn
                problems = pfn.check_checkpoint()
                if problems:
                    raise SystemExit("STOP: " + "; ".join(problems))
            if exp == "X8" and jobs:
                from intentcot.round3.x8 import vendor_loader as VL8
                if VL8.check_blobs():
                    raise SystemExit("STOP: " + "; ".join(VL8.check_blobs()))
            for job in jobs:
                s = sel["selected"][job]
                if _sha((base / s["model_file"]).read_bytes()) != s["model_sha256"]:
                    raise SystemExit("STOP: model file of %s differs from %s" % (job, SELECTION[exp]))
                kind, model = infer.load((base / s["model_file"]).parent)
                if kind != s["model"]:
                    raise SystemExit("STOP: %s model kind %s" % (job, kind))
                va, s_va, c_va = XJ.inputs(base / "data/intent/round3_features_v1", "validation", s["condition"])
                rows = [json.loads(l) for l in (base / s["val_predictions"]).read_text(encoding="utf-8").splitlines() if l.strip()]
                q = s["queue"]
                rescored[job] = rescore_check(job, va["sample_id"], infer.predict(kind, model, s_va, c_va, device=DEVICE[q]),
                                              rows, TOLERANCE[q])
                loaded[job] = (exp, q, kind, model, s["condition"])
                print(job, q, "validation re-score changed", rescored[job], flush=True)
        # every re-score passed; only now the test files are read
        test_manifest = json.loads((base / R3_05).read_text(encoding="utf-8"))["files_sha256"]
        for rel in FEATURE_FILES:
            if _sha((base / "data/intent" / rel).read_bytes()) != test_manifest[rel]:
                raise SystemExit("STOP: test feature file changed: %s" % rel)
        arrays = {"primary": {"test_primary": P.load_features("test", "full_T16")},
                  "S4": {"test_S4": P.load_features("test", "natural_T16")}}
        arrays["primary"].update({"shift/%s" % sh: P.load_features("shift", "full_T16", sh) for sh in P.SHIFTS})
        files = {}
        for job, (exp, q, kind, model, cond) in loaded.items():
            infer = _infer(exp)
            for where, arr in arrays[cond].items():
                seq, static = D.encode(arr, "gru")
                pred = infer.predict(kind, model, seq, static, device=DEVICE[q])
                rel = "runs/round3/%s/predictions/%s/%s.jsonl" % (exp, where, job)
                path = base / rel
                if path.exists():
                    raise SystemExit("%s exists" % path)
                P._write_rows(path, [{"sample_id": str(sid), "label": LABELS[int(l)], "pred": LABELS[int(p)]}
                                     for sid, l, p in zip(arr["sample_id"], arr["label"], pred)])
                files.setdefault((exp, q), {})["%s/%s.jsonl" % (where, job)] = _sha(path.read_bytes())
            print(job, flush=True)
    outputs = []
    for (exp, q), fs in sorted(files.items()):
        man = {"time": datetime.now(timezone.utc).isoformat(), "queue": q, "device": DEVICE[q], "host": "mu72",
               "code_commit": stage["code_commit"], "selection_%s_sha256" % exp.lower(): stage["experiments"][exp]["selection_sha256"],
               "validation_rescore_changed": {j: rescored[j] for j in rescored if loaded[j][:2] == (exp, q)},
               "tolerance": TOLERANCE[q], "torch": torch.__version__,
               "gpu": torch.cuda.get_device_name(0) if DEVICE[q] == "cuda" else None,
               "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"), "files_sha256": fs}
        rel = "runs/round3/%s/predictions_manifest_%s.json" % (exp, q)
        (base / rel).write_text(json.dumps(man, indent=1) + "\n", encoding="utf-8", newline="\n")
        outputs.append(rel)
        outputs += ["runs/round3/%s/predictions/%s" % (exp, f) for f in fs]
    _write_tar(base / out_tar, [(rel, (base / rel).read_bytes()) for rel in outputs])
    digest = _sha((base / out_tar).read_bytes())
    print("%s  %s" % (digest, out_tar))
    return digest


def _infer(exp):
    if exp == "X7":
        from intentcot.round3.x7 import infer
    else:
        from intentcot.round3.x8 import infer
    return infer


# ---------------------------------------------------------------- desktop: receive

def receive(tar_path, digest):
    from intentcot.round3.teststage import gate as G
    from intentcot.round3.teststage import x3metrics as X3M
    closed.enforce(G.TEST_GUARD)
    data = Path(tar_path).read_bytes()
    if _sha(data) != digest:
        raise SystemExit("STOP: returned tar SHA differs")
    with tarfile.open(fileobj=io.BytesIO(data)) as tf:
        members = {m.name: tf.extractfile(m).read() for m in tf.getmembers() if m.isfile()}
    manifests = {n: json.loads(b) for n, b in members.items() if "/predictions_manifest_" in n}
    placed = []
    for name, man in manifests.items():
        exp = name.split("/")[2]
        sel_path = ROOT / SELECTION[exp]
        if not X3M._committed(sel_path) or man["selection_%s_sha256" % exp.lower()] != _sha(sel_path.read_bytes()):
            raise SystemExit("STOP: %s was not made from the committed %s" % (name, SELECTION[exp]))
        for rel, d in man["files_sha256"].items():
            key = "runs/round3/%s/predictions/%s" % (exp, rel)
            if _sha(members[key]) != d:
                raise SystemExit("STOP: %s differs from its manifest" % key)
    expected = set(manifests) | {"runs/round3/%s/predictions/%s" % (n.split("/")[2], r)
                                 for n, m in manifests.items() for r in m["files_sha256"]}
    if set(members) != expected:
        raise SystemExit("STOP: unexpected files in the returned tar: %s" % sorted(set(members) ^ expected)[:5])
    for name in sorted(members):
        path = ROOT / name
        if path.exists():
            raise SystemExit("%s exists" % path)
    for name in sorted(members):
        path = ROOT / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(members[name])
        placed.append(name)
    return placed


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pack")
    p.add_argument("--experiment", action="append", choices=sorted(QUEUES), required=True)
    p.add_argument("--out", required=True)
    rp = sub.add_parser("run")
    rp.add_argument("--queue", action="append", choices=sorted(TOLERANCE), required=True)
    r = sub.add_parser("receive")
    r.add_argument("--tar", required=True)
    r.add_argument("--sha256", required=True)
    args = ap.parse_args(argv)
    if args.cmd == "pack":
        digest, stage = pack(args.experiment, args.out)
        print(json.dumps({e: len(v["jobs"]) for e, v in stage["experiments"].items()}), digest)
    elif args.cmd == "run":
        run(args.queue)
    else:
        print("\n".join(receive(args.tar, args.sha256)))


if __name__ == "__main__":
    main()
