"""RR-02 R-S1 A1 dell package (implementation_note.md 2.3-2.4, supplements 1-2). Runs on the desktop under TEST_GUARD.

    python -m intentcot.round3.llm.s1package --stage selftest --out <dir>   # 2 small jobs (k = 0 + one k = 128 update pair)
    python -m intentcot.round3.llm.s1package --stage formal --out <dir>     # 30 jobs: per map k = 0 + 3 k x 3 subsets

Jobs come from the committed subsets.json (reproduced by teststage.s1.load_subsets, which also applies the verified
empty-arena record). The package carries the test prompts (xz), the committed R3-05 A1 test scores of each map's
evaluation pool (for the k = 0 check) and the code; the base model and the selected adapter already sit on dell and are
SHA-checked there. Started on dell with start_x.sh (xrun scheduler, GPU0-2 only).
"""
from __future__ import annotations

import argparse
import json
import lzma
from pathlib import Path

from intentcot.round3 import closed
from intentcot.round3.llm import package as P1
from intentcot.round3.llm import run as RUN
from intentcot.round3.llm import testrun as TR
from intentcot.round3.llm import xpackage as XP
from intentcot.round3.teststage import s1 as S1

ROOT = closed.ROOT
HERE = Path(__file__).resolve().parent
CODE_FILES = XP.CODE_FILES + ("intentcot/round3/llm/s1a1job.py",)
SELECTION = ROOT / "runs/round3/selection/selection_v1.json"
SELECTION_REGISTRY = ROOT / "runs/round3/selection/SHA256.json"
TEST_RUN = ROOT / "runs/round3/R3-05/test_01"
EPOCHS = 5
SELFTEST = {"k0": {"max_eval": 24}, "train": {"k": 128, "j": 0, "max_updates": 2, "max_eval": 8}}


def _job(m, k, j, train_ids, eval_ids, adapter):
    jid = "S1_A1_%s_k0" % m if k == 0 else "S1_A1_%s_k%d_j%d" % (m, k, j)
    return {"job_id": jid, "kind": "s1_a1_k0" if k == 0 else "s1_a1", "map": m, "k": int(k), "j": int(j),
            "condition": "primary", "model": "7B", "base_model_id": XP.MODELS["7B"]["id"], "epochs": EPOCHS,
            "train_ids": list(train_ids), "eval_ids": list(eval_ids), "adapter_dir": adapter["adapter_dir"],
            "adapter_sha256": dict(adapter["adapter_sha256"]),
            "cost": EPOCHS * len(train_ids) + len(eval_ids) // 3}


def plan_jobs(pool_info, subs, adapter, selftest=False):
    if selftest:
        m = next(iter(pool_info))
        ev = pool_info[m]["evaluation_ids"]
        t = SELFTEST["train"]
        k0 = dict(_job(m, 0, 0, [], ev, adapter), selftest={"max_updates": 0, "max_eval": SELFTEST["k0"]["max_eval"]})
        tr = dict(_job(m, t["k"], t["j"], S1.kshot_ids(m, subs[m][t["k"]][t["j"]]), ev, adapter),
                  selftest={"max_updates": t["max_updates"], "max_eval": t["max_eval"]})
        for x in (k0, tr):
            x["job_id"] += "_selftest"
        return [k0, tr]
    jobs = []
    for m, p in pool_info.items():
        jobs.append(_job(m, 0, 0, [], p["evaluation_ids"], adapter))
        for k in (8, 32, 128):
            for j in S1.SUBSETS:
                jobs.append(_job(m, k, j, S1.kshot_ids(m, subs[m][k][j]), p["evaluation_ids"], adapter))
    return jobs


def committed_rows(by_id, ids):
    missing = [i for i in ids if i not in by_id]
    if missing:
        raise SystemExit("STOP: committed A1 test scores miss %d evaluation tanks (%s)" % (len(missing), missing[:3]))
    return [by_id[i] for i in ids]


def _selected_adapter():
    reg = json.loads(SELECTION_REGISTRY.read_text(encoding="utf-8"))
    want = next(v for k, v in reg.items() if k.endswith("selection_v1.json"))
    if RUN._sha(SELECTION) != want:
        raise SystemExit("STOP: selection_v1.json SHA changed")
    return TR.adapters_from_selection(json.loads(SELECTION.read_text(encoding="utf-8")))["A1_primary_s0"]


def build(pkg_dir, stage):
    from intentcot.round3 import select as SEL
    pkg = Path(pkg_dir)
    if pkg.exists():
        raise FileExistsError(pkg)
    index, split, pool_info, subs = S1.load_subsets()
    adapter = _selected_adapter()
    jobs = plan_jobs(pool_info, subs, adapter, selftest=(stage == "selftest"))
    SEL.verify_files(TEST_RUN)  # R3-05 returned files, including the committed A1 test scores
    by_id = {r["sample_id"]: r for r in S1._rows(S1.A1_TEST)}
    S1.check_test_features(("test_full_T16_prompts.jsonl",))
    (pkg / "data").mkdir(parents=True)
    src = S1.FEAT / "test_full_T16_prompts.jsonl"
    (pkg / "data" / (src.name + ".xz")).write_bytes(lzma.compress(src.read_bytes(), preset=9))
    for m, p in pool_info.items():
        rows = committed_rows(by_id, p["evaluation_ids"])
        (pkg / "data" / ("s1_k0_committed_%s.jsonl" % m)).write_text("".join(json.dumps(r) + "\n" for r in rows),
                                                                      encoding="utf-8", newline="\n")
    for rel in CODE_FILES:
        P1._copy_lf(ROOT / rel, pkg / "code" / rel)
    P1._copy_lf(XP.MODELS["7B"]["sha"], pkg / "model_expected_7B.sha256")
    plan = {"exp": "S1", "stage": stage, "host": "dell", "jobs": jobs,
            "models": {"7B": {"dir": XP.MODELS["7B"]["dir"], "expected": "model_expected_7B.sha256"}},
            "inputs_sha256": {"subsets": S1.sha256(S1.OUT / "subsets.json"), "empty_arenas": S1.sha256(S1.EMPTY),
                              "selection_v1": RUN._sha(SELECTION), "a1_test_scores": S1.sha256(S1.A1_TEST),
                              "test_prompts": S1.sha256(src)},
            "rules": ["implementation_note.md 2.3-2.4", "implementation_note_supplement1.md", "implementation_note_supplement2.md"]}
    (pkg / "plan.json").write_text(json.dumps(plan, indent=1) + "\n", encoding="utf-8", newline="\n")
    (pkg / "python_path.txt").write_text(XP.HOSTS["dell"]["python"] + "\n", encoding="utf-8", newline="\n")
    P1._copy_lf(HERE / "package_files" / "start_x.sh", pkg / "start_x.sh")
    RUN.write_manifest(pkg, pkg / "MANIFEST.sha256")
    return pkg


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True, choices=("selftest", "formal"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    from intentcot.round3.teststage import gate as G
    closed.enforce(G.TEST_GUARD)
    pkg = build(args.out, args.stage)
    tar_path, digest = P1.archive(pkg)
    print("%s  %s (%d bytes)" % (digest, tar_path, tar_path.stat().st_size))


if __name__ == "__main__":
    main()
