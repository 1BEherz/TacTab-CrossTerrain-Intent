"""RR-03 R-S2 dell packages (implementation_note.md section 3). Built on the desktop under TEST_GUARD.

    python -m intentcot.round3.llm.s2package selftest --out <dir>   # validation, first 5 of the drawn sample
    python -m intentcot.round3.llm.s2package gen --out <dir>        # 4 groups x 300 (3 test maps, validation)
    python -m intentcot.round3.llm.s2package score --gen-run <returned gen run> --out <dir>

selftest / gen: per group, the sampled tanks (sorted sample_ids, a fresh random.Random(20261031).sample(ids, 300); the
two validation maps together) with the A1 primary prompt + newline + the registered request, {label} = A1 seed-0
primary prediction (test: R3-05 test_01 test.jsonl; validation: R3-03 formal_01 epoch_3.jsonl). The selftest package
also carries the six wheels (SHA-checked against runs/round3/reruns/s2/wheels.sha256) and setup_s2_vendor.sh, which
installs them with pip --no-deps --target into a directory beside the package on dell.
score: parses and checks the returned explanations, draws the control channels once over all groups, builds the
original / counterfactual / control prompts from the npz, and carries the committed A1 predictions of the sampled
tanks. The sample ids and A1 labels (samples.json) and the scope with the control draws (scope.json) are written to
runs/round3/reruns/s2/; prompt texts stay in the package only.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import lzma
from pathlib import Path
import shutil

import numpy as np

from intentcot.round3 import closed
from intentcot.round3.llm import package as P1
from intentcot.round3.llm import run as RUN
from intentcot.round3.llm import xpackage as XP
from intentcot.round3.llm import s1package as S1P
from intentcot.round3.teststage import s1 as S1
from intentcot.round3.teststage import s2 as S2
from intentcot.round3.teststage.s2data import (GROUPS, RECORD, TEST_MAPS, VAL_SCORE_FILE, VAL_SCORES,  # noqa: F401
                                              _arrays, _check_validation, _rows, load_groups, parse_outputs)

ROOT = closed.ROOT
HERE = Path(__file__).resolve().parent
CODE_FILES = XP.CODE_FILES + ("intentcot/round3/llm/s2job.py", "intentcot/round3/teststage/__init__.py",
                              "intentcot/round3/teststage/s2.py")
WHEELS = ROOT / "server_packages/s2_wheels"
WHEELS_SHA = RECORD / "wheels.sha256"
VENDOR_DIR = XP.HOSTS["dell"]["work"] + "/s2_vendor_20261106"


def _common(pkg, plan, wheels=False):
    for rel in CODE_FILES:
        P1._copy_lf(ROOT / rel, pkg / "code" / rel)
    P1._copy_lf(XP.MODELS["7B"]["sha"], pkg / "model_expected_7B.sha256")
    src = S1.FEAT / "test_full_T16_prompts.jsonl"  # the xrun preflight counts the test prompts
    (pkg / "data" / (src.name + ".xz")).write_bytes(lzma.compress(src.read_bytes(), preset=9))
    if wheels:
        want = {}
        for line in WHEELS_SHA.read_text(encoding="utf-8").splitlines():
            digest, name = line.split(None, 1)
            want[name.lstrip("*")] = digest
        (pkg / "wheels").mkdir()
        for name, digest in sorted(want.items()):
            if S1.sha256(WHEELS / name) != digest:
                raise SystemExit("STOP: wheel %s does not match wheels.sha256" % name)
            shutil.copyfile(WHEELS / name, pkg / "wheels" / name)
        P1._copy_lf(HERE / "package_files" / "setup_s2_vendor.sh", pkg / "setup_s2_vendor.sh")
    plan = dict(plan, host="dell", models={"7B": {"dir": XP.MODELS["7B"]["dir"], "expected": "model_expected_7B.sha256"}})
    (pkg / "plan.json").write_text(json.dumps(plan, indent=1) + "\n", encoding="utf-8", newline="\n")
    (pkg / "python_path.txt").write_text(XP.HOSTS["dell"]["python"] + "\n", encoding="utf-8", newline="\n")
    P1._copy_lf(HERE / "package_files" / "start_x.sh", pkg / "start_x.sh")
    RUN.write_manifest(pkg, pkg / "MANIFEST.sha256")
    return pkg


def _gen_job(group, n, selftest=False):
    job = {"job_id": "S2_gen_%s%s" % (group, "_selftest" if selftest else ""), "kind": "s2_gen", "group": group,
           "condition": "primary", "model": "7B", "base_model_id": XP.MODELS["7B"]["id"], "vendor_dir": VENDOR_DIR,
           "cost": n}
    if selftest:
        job["selftest"] = {"n": 5}
    return job


def build_gen(pkg_dir, selftest=False):
    pkg = Path(pkg_dir)
    if pkg.exists():
        raise FileExistsError(pkg)
    groups = load_groups()
    (pkg / "data").mkdir(parents=True)
    sha = {}
    for g in (("validation",) if selftest else GROUPS):
        rows = groups[g][:5] if selftest else groups[g]
        path = pkg / "data" / ("s2_inputs_%s.jsonl" % g)
        path.write_text("".join(json.dumps({"sample_id": i, "message": S2.user_message(p, a)}) + "\n"
                                for i, p, _, a in rows), encoding="utf-8", newline="\n")
        sha[g] = S1.sha256(path)
    record = RECORD / "samples.json"
    rec = {"time": datetime.now(timezone.utc).isoformat(), "rule": "sorted sample_ids, random.Random(20261031).sample(ids, 300); "
           "validation: YearZeroLE and AutomatonLE together", "a1_label_source": {"test": S1.A1_TEST.relative_to(ROOT).as_posix(),
           "validation": VAL_SCORE_FILE.relative_to(ROOT).as_posix()},
           "groups": {g: [{"sample_id": i, "a1_label": a} for i, _, _, a in groups[g]] for g in GROUPS}}
    if record.exists():
        if json.loads(record.read_text(encoding="utf-8"))["groups"] != rec["groups"]:
            raise SystemExit("STOP: samples.json does not reproduce")
    else:
        record.write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8", newline="\n")
    jobs = [_gen_job("validation", 5, True)] if selftest else [_gen_job(g, len(groups[g])) for g in GROUPS]
    plan = {"exp": "S2", "stage": "selftest" if selftest else "gen", "jobs": jobs, "inputs_sha256": sha,
            "samples_sha256": S1.sha256(record), "vendor_dir": VENDOR_DIR}
    return _common(pkg, plan, wheels=selftest)


def build_score(pkg_dir, gen_run):
    pkg = Path(pkg_dir)
    if pkg.exists():
        raise FileExistsError(pkg)
    groups = load_groups()
    parsed = parse_outputs(gen_run)
    want = {i for g in GROUPS for i, _, _, _ in groups[g]}
    if set(parsed) != want:
        raise SystemExit("STOP: returned outputs do not match the sampled tanks")
    arrs = _arrays()
    prompts = {i: p for g in GROUPS for i, p, _, _ in groups[g]}
    labels = {i: l for g in GROUPS for i, _, l, _ in groups[g]}
    a1 = {i: a for g in GROUPS for i, _, _, a in groups[g]}
    # one control draw over all groups (implementation_note.md 3.4)
    items = []
    for sid in sorted(parsed, key=str):
        p = parsed[sid]
        if p["status"] == "ok":
            t = S2.table_from_prompt(prompts[sid])
            scope = [k for k, c in enumerate(p["claims"]) if S2.judge(c, t)]
            if scope:
                items.append((sid, p["claims"], scope))
    controls = S2.control_channels(items)
    (pkg / "data").mkdir(parents=True)
    scope_rec, sha = [], {}
    for g in GROUPS:
        ids = [i for i, _, _, _ in groups[g]]
        split = "validation" if g == "validation" else "test"
        arr = arrs[split]
        pos = {str(s): n for n, s in enumerate(arr["sample_id"])}
        sub = {i: parsed[i] for i in ids}
        rows, _ = S2.counterfactual_rows(sub, {i: prompts[i] for i in ids}, arr, pos, {i: labels[i] for i in ids},
                                         controls=[c for c in controls if c[0] in sub])
        path = pkg / "data" / ("s2_cf_%s.jsonl" % g)
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8", newline="\n")
        sha[g] = S1.sha256(path)
        (pkg / "data" / ("s2_committed_%s.jsonl" % g)).write_text(
            "".join(json.dumps({"sample_id": i, "pred": a1[i]}) + "\n" for i in ids), encoding="utf-8", newline="\n")
        for r in rows:
            if r["variant"] != "orig":
                scope_rec.append({"group": g, "sample_id": r["sample_id"], "claim": r["claim"], "variant": r["variant"],
                                  "control_channel": r.get("control_channel"), "unchanged": r["unchanged"]})
    rec = {"time": datetime.now(timezone.utc).isoformat(), "gen_run": Path(gen_run).resolve().relative_to(ROOT).as_posix(),
           "gen_files_sha256": S1.sha256(Path(gen_run) / "FILES.sha256"),
           "control_rule": "one random.Random(20261031); claims in scope sorted by sample_id (string), then claim order; "
                           "rng.choice over the channels no claim of the explanation names, in CHANNELS order",
           "controls": [list(c) for c in controls], "rows": scope_rec}
    (RECORD / "scope.json").write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8", newline="\n")
    adapter = S1P._selected_adapter()
    jobs = [{"job_id": "S2_score_%s" % g, "kind": "s2_score", "group": g, "condition": "primary", "model": "7B",
             "base_model_id": XP.MODELS["7B"]["id"], "adapter_dir": adapter["adapter_dir"],
             "adapter_sha256": dict(adapter["adapter_sha256"]), "cost": 1} for g in GROUPS]
    plan = {"exp": "S2", "stage": "score", "jobs": jobs, "inputs_sha256": sha,
            "scope_sha256": S1.sha256(RECORD / "scope.json")}
    return _common(pkg, plan)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("selftest", "gen", "score"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--gen-run")
    args = ap.parse_args()
    from intentcot.round3.teststage import gate as G
    closed.enforce(G.TEST_GUARD)
    pkg = build_score(args.out, args.gen_run) if args.stage == "score" else build_gen(args.out, args.stage == "selftest")
    tar_path, digest = P1.archive(pkg)
    print("%s  %s (%d bytes)" % (digest, tar_path, tar_path.stat().st_size))


if __name__ == "__main__":
    main()
