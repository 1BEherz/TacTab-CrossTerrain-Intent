"""RR-03 R-S2 (implementation_note.md section 3): schema and pure-Python validator, output parsing, printed-table
parsing, claim checking, counterfactual edits and control draws. Validation data and synthetic data only."""
import json
import random

import numpy as np
import pytest

from intentcot.round3 import closed
from intentcot.round3 import features as R
from intentcot.round3.teststage import s2 as S2

FEAT = closed.ROOT / "data/intent/round3_features_v1"


@pytest.fixture(scope="module")
def val():
    with np.load(FEAT / "validation_full_T16.npz") as z:
        arr = {k: z[k] for k in ("sample_id", "seq", "patch", "never_seen")}
    rows = [json.loads(l) for l in (FEAT / "validation_full_T16_prompts.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()]
    return arr, rows


# ---------------------------------------------------------------- request and schema

def test_request_text_is_the_registered_text():
    want = ("The predicted terrain function is open_flank.\n"
            "List at most 3 facts from the table above that support this prediction.\n"
            "Each fact refers to one channel and either one frame (its value) or a frame range (its change from the "
            "first to the last frame of the range).\n"
            "Use the channel names and frame numbers exactly as printed in the table.\n"
            "Answer only with JSON.")
    assert S2.request("open_flank") == want
    assert S2.user_message("P", "open_flank") == "P\n" + want


def test_schema_shape():
    s = S2.SCHEMA
    assert s["type"] == "array" and s["maxItems"] == 3
    a, b = s["items"]["anyOf"]
    assert set(a["required"]) == {"channel", "frame", "value"} and a["additionalProperties"] is False
    assert set(b["required"]) == {"channel", "frame_start", "frame_end", "change"} and b["additionalProperties"] is False
    for x in (a, b):
        assert x["properties"]["channel"]["enum"] == list(R.CHANNELS)
        assert "minimum" not in json.dumps(x)  # frame ranges are judged by the checker, not the schema


@pytest.mark.parametrize("obj,ok", [
    ([], True),
    ([{"channel": "dh", "frame": 3, "value": 0.5}], True),
    ([{"channel": "dh", "frame_start": 0, "frame_end": 15, "change": -1}], True),
    ([{"channel": "dh", "frame": 3, "value": 0.5}] * 4, False),                      # more than 3
    ([{"channel": "seen", "frame": 3, "value": 0.5}], False),                        # not a primary channel
    ([{"channel": "dh", "frame": 3.0, "value": 0.5}], False),                        # frame not integer
    ([{"channel": "dh", "frame": True, "value": 0.5}], False),                       # bool is not an integer
    ([{"channel": "dh", "frame": 3, "value": "0.5"}], False),                        # value not a number
    ([{"channel": "dh", "frame": 3, "value": 0.5, "note": 1}], False),               # extra key
    ([{"channel": "dh", "frame": 3}], False),                                        # missing key
    ([{"channel": "dh", "frame": 3, "value": 0.5, "frame_start": 1}], False),        # mixed variants
    ({"channel": "dh", "frame": 3, "value": 0.5}, False),                            # not a list
    ([{"channel": "dh", "frame": 99, "value": 0.5}], True),                          # out of range: schema-valid
])
def test_validator(obj, ok):
    assert S2.valid(obj) is ok


def test_parse_output_statuses():
    assert S2.parse_output("[]") == {"status": "empty", "claims": []}
    good = S2.parse_output('[{"channel": "lat", "frame": 2, "value": 1.5}]')
    assert good["status"] == "ok" and good["claims"][0]["channel"] == "lat"
    assert S2.parse_output('[{"channel": "lat", "frame": 2, "val')["status"] == "invalid"  # cut at 256 tokens
    assert S2.parse_output('```json\n[]\n```')["status"] == "invalid"
    assert S2.parse_output('[{"channel": "lat", "frame": 2}]')["status"] == "invalid"


# ---------------------------------------------------------------- printed table and claim checking

def test_table_from_prompt_matches_printed_values_on_validation(val):
    arr, rows = val
    pos = {str(s): i for i, s in enumerate(arr["sample_id"])}
    for r in rows[:300]:
        t = S2.table_from_prompt(r["prompt"])
        seq = arr["seq"][pos[r["sample_id"]]]
        assert t.shape == (16, len(R.CHANNELS))
        for j, c in enumerate(R.CHANNELS):
            for i in (0, 7, 15):
                assert R._num(c, seq[i, j]) == R._num(c, t[i, j])


def test_prompts_regenerate_from_npz_on_all_validation_rows(val):
    arr, rows = val
    pos = {str(s): i for i, s in enumerate(arr["sample_id"])}
    for r in rows:
        assert S2.prompt_from_arrays(arr, pos[r["sample_id"]]) == r["prompt"]


def test_claim_judging_tolerance_and_ranges():
    t = np.zeros((16, len(R.CHANNELS)))
    j = R.CHANNELS.index("dist_blue")
    t[3, j], t[9, j] = 10.0, 7.2
    assert S2.judge({"channel": "dist_blue", "frame": 3, "value": 10.15}, t)
    assert S2.judge({"channel": "dist_blue", "frame": 3, "value": 9.85}, t)
    assert not S2.judge({"channel": "dist_blue", "frame": 3, "value": 10.16}, t)
    assert not S2.judge({"channel": "dist_blue", "frame": 16, "value": 0.0}, t)
    assert not S2.judge({"channel": "dist_blue", "frame": -1, "value": 0.0}, t)
    assert S2.judge({"channel": "dist_blue", "frame_start": 3, "frame_end": 9, "change": -2.8}, t)
    assert S2.judge({"channel": "dist_blue", "frame_start": 3, "frame_end": 9, "change": -2.65}, t)
    assert not S2.judge({"channel": "dist_blue", "frame_start": 3, "frame_end": 9, "change": -2.6}, t)
    assert not S2.judge({"channel": "dist_blue", "frame_start": 9, "frame_end": 3, "change": 2.8}, t)
    assert not S2.judge({"channel": "dist_blue", "frame_start": 3, "frame_end": 3, "change": 0.0}, t)


def test_explanation_metrics_count_invalid_and_empty_in_the_denominator():
    t = np.zeros((16, len(R.CHANNELS)))
    parsed = [{"status": "ok", "claims": [{"channel": "dh", "frame": 1, "value": 0.0}]},                 # all right
              {"status": "ok", "claims": [{"channel": "dh", "frame": 1, "value": 0.0},
                                          {"channel": "dh", "frame": 1, "value": 5.0}]},                 # 1 of 2
              {"status": "empty", "claims": []}, {"status": "invalid", "claims": []}]
    m = S2.explanation_metrics(parsed, [t] * 4)
    assert m["n"] == 4 and m["n_claims"] == 3 and m["n_correct_claims"] == 2
    assert m["claim_accuracy"] == pytest.approx(2 / 3) and m["all_correct_share"] == pytest.approx(1 / 4)
    assert m["invalid"] == 1 and m["empty"] == 1 and m["invalid_or_empty_share"] == pytest.approx(2 / 4)


# ---------------------------------------------------------------- counterfactual edits (validation samples)

def test_value_edit_sets_one_cell_to_zero_and_changes_only_that_printed_cell(val):
    arr, rows = val
    i = 0
    seq = arr["seq"][i]
    j = R.CHANNELS.index("dist_blue")
    claim = {"channel": "dist_blue", "frame": 5, "value": 0.0}
    new = S2.edit_seq(seq, claim)
    assert new[5, j] == 0 and np.array_equal(np.delete(new.ravel(), 5 * len(R.CHANNELS) + j),
                                             np.delete(seq.ravel(), 5 * len(R.CHANNELS) + j))
    assert np.array_equal(arr["seq"][i], seq)  # the original is not modified
    before = S2.prompt_from_arrays(arr, i).splitlines()
    after = S2.prompt_from_arrays(arr, i, seq=new).splitlines()
    diff = [k for k, (a, b) in enumerate(zip(before, after)) if a != b]
    assert len(before) == len(after) and diff == [before.index("frame " + " ".join(R.CHANNELS)) + 1 + 5]


def test_change_edit_holds_the_start_value_over_the_range(val):
    arr, _ = val
    seq = arr["seq"][1]
    j = R.CHANNELS.index("fwd")
    new = S2.edit_seq(seq, {"channel": "fwd", "frame_start": 2, "frame_end": 6, "change": 0.0})
    assert np.all(new[2:7, j] == seq[2, j])
    keep = np.ones_like(seq, dtype=bool)
    keep[2:7, j] = False
    assert np.array_equal(new[keep], seq[keep])


def test_edit_on_another_channel_for_controls(val):
    arr, _ = val
    seq = arr["seq"][2]
    claim = {"channel": "fwd", "frame_start": 2, "frame_end": 6, "change": 0.0}
    new = S2.edit_seq(seq, claim, channel="speed")
    js, jf = R.CHANNELS.index("speed"), R.CHANNELS.index("fwd")
    assert np.all(new[2:7, js] == seq[2, js]) and np.array_equal(new[:, jf], seq[:, jf])


def test_control_draws_one_global_rng_sorted_by_sample_id_then_claim_order():
    items = [("b/1/0", [{"channel": "dh", "frame": 1, "value": 0}, {"channel": "fwd", "frame": 2, "value": 0}], [0, 1]),
             ("a/1/0", [{"channel": "lat", "frame": 1, "value": 0}, {"channel": "speed", "frame": 1, "value": 9}], [0])]
    got = S2.control_channels(items)
    rng = random.Random(20261031)
    cand_a = [c for c in R.CHANNELS if c not in ("lat", "speed")]  # every claim of the explanation counts, right or wrong
    cand_b = [c for c in R.CHANNELS if c not in ("dh", "fwd")]
    want = [("a/1/0", 0, rng.choice(cand_a)), ("b/1/0", 0, rng.choice(cand_b)), ("b/1/0", 1, rng.choice(cand_b))]
    assert got == want
