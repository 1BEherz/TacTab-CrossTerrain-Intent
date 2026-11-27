"""RR-03 S2 report without torch (implementation_note_supplement4.md section 2).

1. Equivalence: load_groups, parse_outputs and the npz loading of the new torch-free module
   (intentcot.round3.teststage.s2data) against the original functions of intentcot/round3/llm/s2package.py at 78f2902,
   item by item on the validation samples. Each implementation runs in its own process under
   teststage.gate.TEST_GUARD (the original one imports torch, so it never shares a process with the other); only
   validation outputs are written back to this test.
2. The report process does not import torch.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from intentcot.round3 import features as R
from intentcot.round3.teststage import s2 as S2

from intentcot.round3 import closed

ROOT = closed.ROOT
PY = sys.executable
GEN_RUN = ROOT / "runs/round3/reruns/s2/s2_gen_01"

DUMP = r'''
import importlib.util, json, sys
import numpy as np
from intentcot.round3 import closed
from intentcot.round3.teststage import gate as G
closed.enforce(G.TEST_GUARD)
src, gen_run, out = sys.argv[1], sys.argv[2], sys.argv[3]
if src == "new":
    from intentcot.round3.teststage import s2data as M
else:
    spec = importlib.util.spec_from_file_location("s2package_78f2902", src)
    M = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(M)
groups = M.load_groups()
val_ids = [i for i, _, _, _ in groups["validation"]]
parsed = M.parse_outputs(gen_run)
arrs = M._arrays()
json.dump({"validation_group": [list(x) for x in groups["validation"]],
           "parsed": {i: parsed[i] for i in val_ids},
           "groups_keys": list(groups)}, open(out + ".json", "w", encoding="utf-8"))
np.savez(out + ".npz", **{k: v for k, v in arrs["validation"].items()})
print("torch_loaded", "torch" in sys.modules)
'''


def _run(src, out):
    r = subprocess.run([PY, "-c", DUMP, src, str(GEN_RUN), str(out)], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    return r.stdout


@pytest.mark.skipif(not GEN_RUN.is_dir(), reason="returned S2 generation run required")
def test_new_module_equals_the_original_functions_on_validation(tmp_path):
    old_src = tmp_path / "s2package_78f2902.py"
    old_src.write_text(subprocess.run(["git", "show", "78f2902:intentcot/round3/llm/s2package.py"], cwd=ROOT,
                                      capture_output=True, text=True, check=True).stdout, encoding="utf-8")
    out_old = _run(str(old_src), tmp_path / "old")
    out_new = _run("new", tmp_path / "new")
    assert "torch_loaded True" in out_old and "torch_loaded False" in out_new
    a = json.loads((tmp_path / "old.json").read_text(encoding="utf-8"))
    b = json.loads((tmp_path / "new.json").read_text(encoding="utf-8"))
    assert a["groups_keys"] == b["groups_keys"]
    assert len(a["validation_group"]) == 300
    assert a["validation_group"] == b["validation_group"]  # sample_id, prompt, label, A1 prediction, in order
    assert list(a["parsed"]) == list(b["parsed"]) and a["parsed"] == b["parsed"]
    with np.load(tmp_path / "old.npz") as x, np.load(tmp_path / "new.npz") as y:
        assert sorted(x.files) == sorted(y.files)
        for k in x.files:
            assert x[k].dtype == y[k].dtype and x[k].shape == y[k].shape and np.array_equal(x[k], y[k])


def test_report_process_does_not_import_torch():
    code = ("import sys\n"
            "from intentcot.round3.teststage import s2, s2data, metrics, s1\n"
            "from intentcot.round3 import select\n"
            "import inspect\n"
            "src = inspect.getsource(s2.report)\n"
            "assert 'llm import s2package' not in src and 'teststage import s2data' in src\n"
            "print('torch' in sys.modules)\n")
    r = subprocess.run([PY, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    assert r.stdout.strip() == "False"


# ---------------------------------------------------------------- supplement 5: the full s2_results object serializes
# (moved from test_reruns_s2_jobs.py, which imports torch: the 10,000-resample bootstrap in a process with torch
# and numpy/MKL aborts on the OpenMP conflict; this file never imports torch, like the report process)

def _arr(n=3, seed=0):
    rng = np.random.default_rng(seed)
    seq = rng.normal(size=(n, 16, len(R.CHANNELS))).round(2)
    seq[:, 0, :] = 0.0
    j = R.CHANNELS.index("ramp")
    seq[:, :, j] = rng.integers(0, 2, size=(n, 16))
    j = R.CHANNELS.index("interior")
    seq[:, :, j] = rng.integers(0, 2, size=(n, 16))
    return {"sample_id": np.array(["M/%d/0" % i for i in range(n)]), "seq": seq,
            "patch": rng.integers(0, 2, size=(n, 162)).astype(float), "never_seen": np.zeros(n, int)}



def test_full_s2_results_object_from_synthetic_data_serializes_with_json_dumps():
    groups, test_maps = ("M", "N", "validation"), ("M", "N")
    parsed, prompts, ids, scope_rows, preds = {}, {}, {}, [], {}
    for gi, g in enumerate(groups):
        arr = _arr(n=6, seed=gi)
        arr["sample_id"] = np.array(["%s/%d/%d" % (g, 100 + i // 3, i % 3) for i in range(6)])
        pos = {str(s): i for i, s in enumerate(arr["sample_id"])}
        ids[g] = [str(s) for s in arr["sample_id"]]
        for i, sid in enumerate(ids[g]):
            prompts[sid] = S2.prompt_from_arrays(arr, i)
            t = S2.table_from_prompt(prompts[sid])
            jd, jf = R.CHANNELS.index("dh"), R.CHANNELS.index("fwd")
            if i % 3 == 0:
                claims = [{"channel": "dh", "frame": 4, "value": float(t[4, jd])},                       # correct
                          {"channel": "fwd", "frame_start": 1, "frame_end": 5, "change": float(t[5, jf] - t[1, jf])},
                          {"channel": "lat", "frame": 2, "value": 999.0}]                               # wrong
                parsed[sid] = {"status": "ok", "claims": claims, "group": g, "n_tokens": 80, "ended_with_eos": True}
            elif i % 3 == 1:
                parsed[sid] = {"status": "empty", "claims": [], "group": g, "n_tokens": 3, "ended_with_eos": True}
            else:
                parsed[sid] = {"status": "invalid", "claims": [], "group": g, "n_tokens": 256, "ended_with_eos": False}
        rows, _ = S2.counterfactual_rows({i: parsed[i] for i in ids[g]}, {i: prompts[i] for i in ids[g]}, arr, pos,
                                         {i: "climb" for i in ids[g]})
        for r in rows:
            preds[r["row_id"]] = R.LABELS[(len(r["row_id"]) + (r["variant"] == "cf")) % 6]
            if r["variant"] != "orig":
                scope_rows.append({"group": g, "sample_id": r["sample_id"], "claim": r["claim"], "variant": r["variant"],
                                   "control_channel": r.get("control_channel"), "unchanged": r["unchanged"]})
    origchecks = {g: {"n": 6, "pred_mismatches": 0, "mismatched_ids": [], "limit": 2, "rule": "x"} for g in groups}
    meta = {"inputs_sha256": {"samples": "a" * 64}, "runs": {"gen": "g", "score": "s"}, "score_jobs": ["S2_score_M"],
            "code_commit": "c" * 40}
    out = S2.build_results(scope_rows, preds, parsed, ids, prompts, groups, test_maps, 18, origchecks, meta)
    out["environment"] = S2.environment()
    text = json.dumps(out, indent=1)  # must not raise
    back = json.loads(text)
    assert set(back) >= {"time", "task", "label", "registration", "implementation_note", "interpretation_rule", "groups",
                         "prompt_regeneration_check", "explanations", "counterfactual", "origchecks", "inputs_sha256",
                         "runs", "score_jobs", "code_commit", "environment"}
    assert set(back["explanations"]) == set(back["counterfactual"]) == {"M", "N", "validation", "test_pooled"}
    e = back["explanations"]["test_pooled"]
    assert e["n"] == 12 and e["invalid"] == 4 and e["empty"] == 4 and e["cut_at_max_tokens"] == 4
    assert e["n_claims"] == 12 and e["n_correct_claims"] == 8 and e["all_correct_share"] == 0.0
    for name, ex in out["explanations"].items():  # counts are Python ints, not numpy
        for k in ("n", "n_claims", "n_correct_claims", "invalid", "empty", "cut_at_max_tokens"):
            assert type(ex[k]) is int, (name, k, type(ex[k]))
    c = back["counterfactual"]["test_pooled"]
    assert c["n_claims"] == 8 and len(c["ci"]) == 2 and isinstance(c["unchanged_prompts"]["cf"], int)
    assert back["prompt_regeneration_check"]["all_equal"] is True and back["environment"]["torch_loaded"] in (True, False)
