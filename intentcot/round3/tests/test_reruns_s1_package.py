"""RR-02 S1 A1 dell package (implementation_note.md 2.3-2.4, supplement 1-2): job plan from subsets.json, self-test plan,
committed k = 0 rows. Synthetic data only; no test file is opened."""
import pytest

from intentcot.round3.llm import s1package as P
from intentcot.round3.llm import xrun as XR
from intentcot.round3.teststage import s1 as S1

ADAPTER = {"adapter_dir": "/dell/formal_01/jobs/A1_primary_s0/train/epoch_3/adapter",
           "adapter_sha256": {"adapter_model.safetensors": "a" * 64, "adapter_config.json": "b" * 64}}


def _inputs():
    maps = ("FractureLE", "OdysseyLE", "RedshiftLE")
    pool_info, subs = {}, {}
    for i, m in enumerate(maps):
        seeds = list(range(1000 * i, 1000 * i + 40))
        pool_info[m] = {"adaptation_seeds": seeds,
                        "evaluation_ids": ["%s/%d/%d" % (m, 5000 + e, t) for e in range(5) for t in range(3)]}
        subs[m] = {k: {j: S1.subset_seeds(seeds, 10 + i, k, j) for j in S1.SUBSETS} for k in (8, 32, 128)}
    return pool_info, subs


def test_formal_plan_has_thirty_jobs_with_registered_ids_and_disjoint_ids():
    pool_info, subs = _inputs()
    plan = P.plan_jobs(pool_info, subs, ADAPTER)
    ids = [j["job_id"] for j in plan]
    assert len(plan) == 30 and len(set(ids)) == 30
    assert {"S1_A1_FractureLE_k0", "S1_A1_RedshiftLE_k128_j2", "S1_A1_OdysseyLE_k32_j1"} <= set(ids)
    for j in plan:
        assert XR.module_for(j["kind"]) == "intentcot.round3.llm.s1a1job"
        assert j["condition"] == "primary" and j["model"] == "7B" and "selftest" not in j
        assert j["epochs"] == 5  # explicit: xrun would otherwise default the spec to RUN.EPOCHS
        assert j["adapter_dir"] == ADAPTER["adapter_dir"] and j["adapter_sha256"] == ADAPTER["adapter_sha256"]
        assert j["eval_ids"] == pool_info[j["map"]]["evaluation_ids"]
        assert not set(j["train_ids"]) & set(j["eval_ids"])
        if j["k"] == 0:
            assert j["kind"] == "s1_a1_k0" and j["train_ids"] == []
        else:
            assert j["kind"] == "s1_a1"
            assert j["train_ids"] == S1.kshot_ids(j["map"], subs[j["map"]][j["k"]][j["j"]])
            assert len(j["train_ids"]) == 3 * min(j["k"], 40)


def test_selftest_plan_is_small_and_never_reuses_formal_ids():
    pool_info, subs = _inputs()
    formal = {j["job_id"] for j in P.plan_jobs(pool_info, subs, ADAPTER)}
    st = P.plan_jobs(pool_info, subs, ADAPTER, selftest=True)
    assert len(st) == 2 and not {j["job_id"] for j in st} & formal
    assert all(j["job_id"].endswith("_selftest") and j["selftest"]["max_eval"] <= 24 for j in st)
    kinds = sorted(j["kind"] for j in st)
    assert kinds == ["s1_a1", "s1_a1_k0"]
    train = next(j for j in st if j["kind"] == "s1_a1")
    assert train["k"] == 128 and train["selftest"]["max_updates"] == 2


def test_committed_rows_must_cover_the_evaluation_pool():
    pool_info, _ = _inputs()
    ids = pool_info["OdysseyLE"]["evaluation_ids"]
    rows = {i: {"sample_id": i, "label": "climb", "pred": "climb", "scores": [0.0] * 6} for i in ids}
    assert [r["sample_id"] for r in P.committed_rows(rows, ids)] == ids
    del rows[ids[3]]
    with pytest.raises(SystemExit):
        P.committed_rows(rows, ids)
