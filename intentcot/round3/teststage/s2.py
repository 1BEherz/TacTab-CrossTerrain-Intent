"""RR-03 R-S2 explanation check and counterfactual test (round3_registered_reruns.md section 5,
runs/round3/reruns/implementation_note.md section 3). Secondary / supplementary, run after the test results.

This module holds the pure parts used on the desktop and on dell: the registered request text, the JSON schema used for
constrained decoding and its pure-Python validator, output parsing, parsing of the printed table, claim checking,
explanation metrics, the counterfactual / control edits and the control-channel draws.
"""
from __future__ import annotations

import json
import random
import re

import numpy as np

from intentcot.round3 import features as R

SEED = 20261031
N_SAMPLE = 300
MAX_NEW_TOKENS = 256
TOL = 0.15
EPS = 1e-9
T = 16
CHANNELS = tuple(R.CHANNELS)  # primary condition only; no `seen`
REQUEST = ("The predicted terrain function is {label}.\n"
           "List at most 3 facts from the table above that support this prediction.\n"
           "Each fact refers to one channel and either one frame (its value) or a frame range (its change from the "
           "first to the last frame of the range).\n"
           "Use the channel names and frame numbers exactly as printed in the table.\n"
           "Answer only with JSON.")
VALUE_KEYS = ("channel", "frame", "value")
CHANGE_KEYS = ("channel", "frame_start", "frame_end", "change")
SCHEMA = {
    "type": "array", "maxItems": 3,
    "items": {"anyOf": [
        {"type": "object", "additionalProperties": False, "required": list(VALUE_KEYS),
         "properties": {"channel": {"type": "string", "enum": list(CHANNELS)}, "frame": {"type": "integer"},
                        "value": {"type": "number"}}},
        {"type": "object", "additionalProperties": False, "required": list(CHANGE_KEYS),
         "properties": {"channel": {"type": "string", "enum": list(CHANNELS)}, "frame_start": {"type": "integer"},
                        "frame_end": {"type": "integer"}, "change": {"type": "number"}}}]}}


def request(label):
    return REQUEST.format(label=label)


def user_message(prompt, label):
    """A1 primary prompt + newline + the registered request (implementation_note.md 3.2)."""
    return prompt + "\n" + request(label)


# ---------------------------------------------------------------- schema check and parsing

def _is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def _is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def kind(item):
    keys = set(item) if isinstance(item, dict) else None
    if keys == set(VALUE_KEYS):
        return "value"
    if keys == set(CHANGE_KEYS):
        return "change"
    return None


def valid_item(item):
    k = kind(item)
    if k is None or item["channel"] not in CHANNELS:
        return False
    if k == "value":
        return _is_int(item["frame"]) and _is_num(item["value"])
    return _is_int(item["frame_start"]) and _is_int(item["frame_end"]) and _is_num(item["change"])


def valid(obj):
    """Pure-Python check with the same rules as SCHEMA."""
    return isinstance(obj, list) and len(obj) <= 3 and all(valid_item(x) for x in obj)


def parse_output(text):
    """invalid: not json.loads-able or not schema-valid (e.g. cut at 256 tokens); empty: a valid []; ok otherwise."""
    try:
        obj = json.loads(text)
    except (ValueError, TypeError):
        return {"status": "invalid", "claims": []}
    if not valid(obj):
        return {"status": "invalid", "claims": []}
    return {"status": "empty" if not obj else "ok", "claims": obj}


# ---------------------------------------------------------------- printed table and checking

def table_from_prompt(prompt):
    """Values as printed in the prompt (frame row x channel column)."""
    lines = prompt.splitlines()
    head = "frame " + " ".join(CHANNELS)
    if lines.count(head) != 1:
        raise ValueError("table header not found once")
    start = lines.index(head) + 1
    table = np.empty((T, len(CHANNELS)))
    for i in range(T):
        parts = lines[start + i].split()
        if len(parts) != len(CHANNELS) + 1 or parts[0] != str(i):
            raise ValueError("bad table row %d: %r" % (i, lines[start + i]))
        table[i] = [float(x) for x in parts[1:]]
    if re.match(r"^\d+ ", lines[start + T]):
        raise ValueError("table has more than %d rows" % T)
    return table


def features_dict(arr, i, seq=None):
    return {"T": T, "never_seen": int(arr["never_seen"][i]), "channels": list(CHANNELS),
            "seq": arr["seq"][i] if seq is None else seq, "patch": arr["patch"][i]}


def prompt_from_arrays(arr, i, seq=None):
    """A1 prompt (features.prompt_text, definitions=False) from the npz arrays, optionally with an edited seq."""
    return R.prompt_text(features_dict(arr, i, seq))


def _frame_ok(f):
    return _is_int(f) and 0 <= f < T


def judge(claim, table):
    j = CHANNELS.index(claim["channel"]) if claim.get("channel") in CHANNELS else None
    if j is None:
        return False
    if kind(claim) == "value":
        return _frame_ok(claim["frame"]) and abs(claim["value"] - table[claim["frame"], j]) <= TOL + EPS
    if kind(claim) == "change":
        s, e = claim["frame_start"], claim["frame_end"]
        return (_frame_ok(s) and _frame_ok(e) and s < e
                and abs(claim["change"] - (table[e, j] - table[s, j])) <= TOL + EPS)
    return False


def explanation_metrics(parsed, tables):
    n = len(parsed)
    claims = correct = all_right = 0
    counts = {"ok": 0, "empty": 0, "invalid": 0}
    for p, t in zip(parsed, tables):
        counts[p["status"]] += 1
        if p["status"] != "ok":
            continue
        ok = [judge(c, t) for c in p["claims"]]
        claims += int(len(ok))
        correct += int(sum(bool(x) for x in ok))
        all_right += int(bool(ok) and all(ok))
    return {"n": n, "n_claims": claims, "n_correct_claims": correct,
            "claim_accuracy": correct / claims if claims else None, "all_correct_share": all_right / n if n else None,
            "invalid": counts["invalid"], "empty": counts["empty"],
            "invalid_or_empty_share": (counts["invalid"] + counts["empty"]) / n if n else None}


# ---------------------------------------------------------------- counterfactual and control

def edit_seq(seq, claim, channel=None):
    """value: seq[frame, ch] = 0; change: seq[start..end, ch] = seq[start, ch]. channel overrides the edited channel
    (control edit on the same frames). Returns a copy."""
    new = np.array(seq, copy=True)
    j = CHANNELS.index(channel or claim["channel"])
    if kind(claim) == "value":
        new[claim["frame"], j] = 0
    elif kind(claim) == "change":
        s, e = claim["frame_start"], claim["frame_end"]
        new[s:e + 1, j] = seq[s, j]
    else:
        raise ValueError("not a claim: %r" % claim)
    return new


def control_channels(items):
    """items: (sample_id, all claims of the explanation, indices of the claims in scope). One Random(20261031); scope
    sorted by sample_id (string), then claim order; candidates are the channels no claim of the explanation names,
    in CHANNELS order. Returns [(sample_id, claim index, control channel)]."""
    rng = random.Random(SEED)
    out = []
    for sid, claims, scope in sorted(items, key=lambda x: str(x[0])):
        used = {c["channel"] for c in claims}
        cand = [c for c in CHANNELS if c not in used]
        for k in sorted(scope):
            out.append((sid, k, rng.choice(cand)))
    return out


# ---------------------------------------------------------------- sampling, counterfactual rows, flip statistics

def sample_ids(ids, n=N_SAMPLE):
    """implementation_note.md 3.2: sort the sample_ids, then a fresh random.Random(20261031).sample(ids, n)."""
    return random.Random(SEED).sample(sorted(ids), n)


def counterfactual_rows(parsed, prompts, arr, pos, labels, controls=None):
    """Rows to score with A1 for one or more groups: every sampled tank's original prompt, and for every claim judged
    correct a counterfactual edit (cf) and a control edit (ctl) of the same frames on the drawn control channel.
    parsed / prompts / labels are keyed by sample_id; arr / pos give the npz arrays. controls: the result of
    control_channels over all groups (drawn here from these parsed explanations if not given). Returns (rows, scope)."""
    items = []
    for sid in sorted(parsed, key=str):
        p = parsed[sid]
        if p["status"] != "ok":
            continue
        t = table_from_prompt(prompts[sid])
        scope = [k for k, c in enumerate(p["claims"]) if judge(c, t)]
        if scope:
            items.append((sid, p["claims"], scope))
    if controls is None:
        controls = control_channels(items)
    ctl = {(sid, k): ch for sid, k, ch in controls}
    rows = []
    for sid in sorted(parsed, key=str):
        rows.append({"row_id": "%s|orig" % sid, "sample_id": sid, "variant": "orig", "label": labels[sid],
                     "prompt": prompts[sid]})
    for sid, claims, scope in items:
        i = pos[sid]
        if prompt_from_arrays(arr, i) != prompts[sid]:
            raise ValueError("prompt does not regenerate from the npz for %s" % sid)
        for k in scope:
            c = claims[k]
            cf = prompt_from_arrays(arr, i, seq=edit_seq(arr["seq"][i], c))
            ch = ctl[(sid, k)]
            cp = prompt_from_arrays(arr, i, seq=edit_seq(arr["seq"][i], c, channel=ch))
            rows.append({"row_id": "%s|cf|%d" % (sid, k), "sample_id": sid, "variant": "cf", "claim": k,
                         "label": labels[sid], "prompt": cf, "unchanged": cf == prompts[sid]})
            rows.append({"row_id": "%s|ctl|%d" % (sid, k), "sample_id": sid, "variant": "ctl", "claim": k,
                         "control_channel": ch, "label": labels[sid], "prompt": cp, "unchanged": cp == prompts[sid]})
    return rows, [(sid, k, ctl[(sid, k)]) for sid, _, scope in items for k in scope]


def episode_of(sample_id):
    m, seed, _ = str(sample_id).rsplit("/", 2)
    return (m, int(seed))


def flip_stats(claims, episodes, B=None, seed=SEED):
    """claims: dicts with episode, cf_flip, ctl_flip. episodes: every sampled episode (map, seed) of the group, also
    those without claims. Paired bootstrap over episodes within each map (teststage.metrics.boot_weights,
    default_rng(20261031)); each resample recomputes both flip rates from the claims of the drawn episodes."""
    from intentcot.round3.teststage import metrics as MT
    B = MT.B if B is None else B
    names = sorted(set(episodes))
    maps = tuple(sorted({e[0] for e in names}))
    u = MT.Units(len(names), None, np.array([maps.index(e[0]) for e in names]), maps, names)
    at = {e: i for i, e in enumerate(names)}
    n, cf, ct = np.zeros(u.n), np.zeros(u.n), np.zeros(u.n)
    for c in claims:
        i = at[tuple(c["episode"])]
        n[i] += 1
        cf[i] += c["cf_flip"]
        ct[i] += c["ctl_flip"]
    total = n.sum()
    out = {"n_claims": int(total), "n_episodes": u.n,
           "cf_flip_rate": float(cf.sum() / total) if total else None,
           "ctl_flip_rate": float(ct.sum() / total) if total else None}
    out["difference"] = out["cf_flip_rate"] - out["ctl_flip_rate"] if total else None
    if not total:
        out["ci"] = None
        return out
    W = MT.boot_weights(u, B=B, seed=seed).astype(float)
    nn = W @ n
    ok = nn > 0
    diff = (W @ cf - W @ ct)[ok] / nn[ok]
    out["ci"] = [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))]
    out["bootstrap"] = {"B": int(B), "seed": seed, "resamples_without_claims": int((~ok).sum())}
    return out


# ---------------------------------------------------------------- report (desktop, TEST_GUARD)

def _group_metrics(parsed, groups, prompts):
    out = {}
    for name, ids in groups.items():
        m = explanation_metrics([parsed[i] for i in ids], [table_from_prompt(prompts[i]) for i in ids])
        m["cut_at_max_tokens"] = int(sum(not parsed[i]["ended_with_eos"] for i in ids))
        out[name] = m
    return out


def environment():
    import platform
    import sys
    return {"python": platform.python_version(), "numpy": np.__version__, "torch_loaded": "torch" in sys.modules,
            "executable": sys.executable}


def build_results(scope_rows, preds, parsed, ids, prompts, groups, test_maps, regen, origchecks, meta):
    """The s2_results object from the scope rows, the scored predictions ({row_id: pred}), the parsed explanations,
    the sampled ids per group and their prompts (moved out of report unchanged, implementation_note_supplement5.md)."""
    from datetime import datetime, timezone
    claims = {g: [] for g in groups}
    unchanged = {g: {"cf": 0, "ctl": 0} for g in groups}
    for row in scope_rows:
        if row["unchanged"]:
            unchanged[row["group"]][row["variant"]] += 1
        if row["variant"] != "cf":
            continue
        sid, k = row["sample_id"], row["claim"]
        o = preds["%s|orig" % sid]
        claims[row["group"]].append({"sample_id": sid, "claim": k, "episode": episode_of(sid),
                                     "cf_flip": int(preds["%s|cf|%d" % (sid, k)] != o),
                                     "ctl_flip": int(preds["%s|ctl|%d" % (sid, k)] != o)})
    sets = {g: [g] for g in groups}
    sets["test_pooled"] = list(test_maps)
    expl = _group_metrics(parsed, {s: [i for g in gs for i in ids[g]] for s, gs in sets.items()}, prompts)
    flips = {s: flip_stats([c for g in gs for c in claims[g]], [episode_of(i) for g in gs for i in ids[g]])
             for s, gs in sets.items()}
    for s, gs in sets.items():
        flips[s]["unchanged_prompts"] = {v: sum(unchanged[g][v] for g in gs) for v in ("cf", "ctl")}
    out = {"time": datetime.now(timezone.utc).isoformat(), "task": "RR-03 R-S2",
           "label": "secondary / supplementary; run after the test results; no multiplicity correction",
           "registration": "round3_registered_reruns.md section 5", "implementation_note": "implementation_note.md section 3",
           "interpretation_rule": "if the interval of the difference is not clearly above 0, only 'explanations can be "
                                  "checked' may be said, not 'explanations drove the decision' (package section 5)",
           "groups": {g: len(ids[g]) for g in groups}, "prompt_regeneration_check": {"n": regen, "all_equal": True},
           "explanations": expl, "counterfactual": flips, "origchecks": origchecks,
           **meta}
    return out


def report(gen_run, score_run, out_path, registry):
    """Writes s2_results.json (implementation_note.md 3.3-3.4)."""
    from datetime import datetime, timezone
    from pathlib import Path
    import subprocess
    from intentcot.round3 import closed
    from intentcot.round3 import select as SEL
    from intentcot.round3.teststage import s2data as P
    from intentcot.round3.teststage import s1 as S1
    root = closed.ROOT
    gen_run, score_run, out_path = Path(gen_run), Path(score_run), Path(out_path)
    if out_path.exists():
        raise SystemExit("%s exists" % out_path)
    SEL.verify_files(score_run)
    groups = P.load_groups()
    parsed = P.parse_outputs(gen_run)
    arrs = P._arrays()
    prompts = {i: p for g in P.GROUPS for i, p, _, _ in groups[g]}
    ids = {g: [i for i, _, _, _ in groups[g]] for g in P.GROUPS}
    regen = 0
    for g in P.GROUPS:
        arr = arrs["validation" if g == "validation" else "test"]
        pos = {str(s): n for n, s in enumerate(arr["sample_id"])}
        for i in ids[g]:
            if prompt_from_arrays(arr, pos[i]) != prompts[i]:
                raise SystemExit("STOP: prompt of %s does not regenerate from the npz" % i)
            regen += 1
    scope = json.loads((P.RECORD / "scope.json").read_text(encoding="utf-8"))
    plan = json.loads((score_run / "jobs_plan.json").read_text(encoding="utf-8"))
    preds, origchecks = {}, {}
    for g in P.GROUPS:
        job = score_run / "jobs" / ("S2_score_%s" % g)
        for r in (json.loads(l) for l in (job / "scores.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()):
            preds[r["row_id"]] = r["pred"]
        origchecks[g] = json.loads((job / "origcheck.json").read_text(encoding="utf-8"))
    meta = {"inputs_sha256": {"samples": S1.sha256(P.RECORD / "samples.json"), "scope": S1.sha256(P.RECORD / "scope.json"),
                              "gen_files": S1.sha256(gen_run / "FILES.sha256"), "score_files": S1.sha256(score_run / "FILES.sha256")},
            "runs": {"gen": gen_run.resolve().relative_to(root).as_posix(), "score": score_run.resolve().relative_to(root).as_posix()},
            "score_jobs": [j["job_id"] for j in plan],
            "code_commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True).stdout.strip()}
    out = build_results(scope["rows"], preds, parsed, ids, prompts, P.GROUPS, P.TEST_MAPS, regen, origchecks, meta)
    import platform
    import sys
    if "torch" in sys.modules:  # implementation_note_supplement4.md: the report process must not load torch
        raise SystemExit("STOP: torch is loaded in the report process")
    out["environment"] = environment()
    out_path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    reg = json.loads(Path(registry).read_text(encoding="utf-8"))
    for p in (out_path, P.RECORD / "samples.json", P.RECORD / "scope.json"):
        reg[p.relative_to(Path(registry).parent).as_posix()] = S1.sha256(p)
    Path(registry).write_text(json.dumps(reg, indent=1) + "\n", encoding="utf-8", newline="\n")
    return out


def main(argv=None):
    import argparse
    from intentcot.round3 import closed
    ap = argparse.ArgumentParser(description="RR-03 R-S2 report")
    sub = ap.add_subparsers(dest="cmd", required=True)
    rep = sub.add_parser("report")
    rep.add_argument("--gen-run", required=True)
    rep.add_argument("--score-run", required=True)
    args = ap.parse_args(argv)
    from intentcot.round3.teststage import gate as G
    closed.enforce(G.TEST_GUARD)
    root = closed.ROOT
    out = report(args.gen_run, args.score_run, root / "runs/round3/reruns/s2_results.json",
                 root / "runs/round3/reruns/SHA256.json")
    print(json.dumps({"explanations": {s: {k: out["explanations"][s][k] for k in
                                           ("claim_accuracy", "all_correct_share", "invalid", "empty", "invalid_or_empty_share")}
                                       for s in out["explanations"]},
                      "counterfactual": {s: {k: v for k, v in out["counterfactual"][s].items() if k != "bootstrap"}
                                         for s in out["counterfactual"]}}, indent=1))


if __name__ == "__main__":
    main()
