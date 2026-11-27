"""RR-03 S2 package jobs (implementation_note.md 3.1-3.2). No data is opened."""
from intentcot.round3.llm import s2package as P
from intentcot.round3.llm import xrun as XR


def test_generation_jobs_cover_four_groups_and_selftest_is_validation_first_five():
    jobs = [P._gen_job(g, 300) for g in P.GROUPS]
    assert [j["group"] for j in jobs] == ["FractureLE", "OdysseyLE", "RedshiftLE", "validation"]
    for j in jobs:
        assert j["kind"] == "s2_gen" and XR.module_for(j["kind"]) == "intentcot.round3.llm.s2job"
        assert j["condition"] == "primary" and j["model"] == "7B" and "selftest" not in j
        assert j["vendor_dir"].startswith("/home/user/redblue_round3_llm_20261031/")
    st = P._gen_job("validation", 5, selftest=True)
    assert st["selftest"] == {"n": 5} and st["job_id"].endswith("_selftest")


def test_package_code_includes_the_s2_modules():
    assert {"intentcot/round3/llm/s2job.py", "intentcot/round3/teststage/s2.py",
            "intentcot/round3/teststage/__init__.py", "intentcot/round3/features.py"} <= set(P.CODE_FILES)
