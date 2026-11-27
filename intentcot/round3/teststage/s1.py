"""RR-02 R-S1 few-shot adaptation on the test maps (round3_prereg.yaml secondary.S1, supplement_v1.md section 6,
runs/round3/reruns/implementation_note.md section 2). Secondary / supplementary, run after the test results.

    python -m intentcot.round3.teststage.s1 empty-arenas       # runs/round3/reruns/s1/empty_arenas.json (supplement 1)
    python -m intentcot.round3.teststage.s1 subsets            # runs/round3/reruns/s1/subsets.json
    python -m intentcot.round3.teststage.s1 small              # A2 / A2-unified / A3 / A4 on the desktop CPU
    python -m intentcot.round3.teststage.s1 report --a1-run runs/round3/reruns/s1/<returned dell run>

Pools: a tank belongs to the adaptation or evaluation pool of its map by its arena (s1_split.json, SHA-checked).
Subset j of size k: random.Random(20261031 + 1000*map_index + 10*k + j).sample(pool, min(k, len(pool))) over the
adaptation-pool episodes sorted by seed; map_index 10 / 11 / 12 from s1_split.json (user decision). k = 0 is the start
model and must reproduce the committed test predictions exactly.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import subprocess

import numpy as np

from intentcot.round3 import closed
from intentcot.round3 import features as R
from intentcot.round3.teststage import metrics as MT

ROOT = closed.ROOT
FEAT = ROOT / "data/intent/round3_features_v1"
PREREG_SHA = ROOT / "runs/round3/prereg/SHA256.json"
SPLIT = ROOT / "runs/round3/prereg/s1_split.json"
TEST_MANIFEST = ROOT / "runs/round3/R3-05/test_features_manifest.json"
PRED_MANIFEST = ROOT / "runs/round3/R3-05/predictions_manifest.json"
R3_02 = ROOT / "runs/round3/R3-02/small_01/jobs"
DESK = ROOT / "runs/round3/R3-05/desktop/test"
A1_TEST = ROOT / "runs/round3/R3-05/test_01/jobs/A1_primary_s0/scores/test.jsonl"
OUT = ROOT / "runs/round3/reruns/s1"
RESULTS = ROOT / "runs/round3/reruns/s1_results.json"
REGISTRY = ROOT / "runs/round3/reruns/SHA256.json"
EMPTY = ROOT / "runs/round3/reruns/s1/empty_arenas.json"
COLLECTION = ROOT / "reports/sc2_terrain_function_v2_20261030/collection/sha256_manifest.json"
SPAWN_ERROR = "created tanks do not sit on the planned spawns"  # tools/terrain_function_v2_sc2.py, SPAWN_MATCH_MAX 2.5
REGISTERED_FAILURES = {"FractureLE": [
    "runs/round3_planning/review_brief_20261030.md line 96: Fracture (test map) one arena, 21 episodes, every episode "
    "failed; spawn on a ramp, the three tanks push each other off the planned spawns (> 2.5 cells)",
    "runs/round3_planning/collection_v2_plan_DRAFT.md line 189: failures concentrated in 3 arenas, every episode failed; "
    "Fracture (test map) 1 arena (21 episodes); spawn on a slope",
    "reports/sc2_terrain_function_v2_20261030/collection/summary_nontest.md test-map table: FractureLE 400 files, "
    "379 episodes, 21 failures"]}
SEED_BASE = 20261031
K_VALUES = (0, 8, 32, 128)
SUBSETS = (0, 1, 2)
TANKS = (0, 1, 2)
START = {"A2": "A2_primary", "A3": "A3_primary_s0", "A4": "A4_primary_s0"}
SMALL_ARMS = ("A2", "A2u", "A3", "A4")
LABELS = R.LABELS


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------- pools and sampling

def split_mismatches(index, split):
    """Per map: arenas listed in s1_split.json without any tank in the index, and index arenas not listed."""
    out = {}
    for m, sp in split["maps"].items():
        listed = set(sp["adaptation"]) | set(sp["evaluation"])
        present = {r["arena_id"] for r in index if r["map"] == m}
        if listed != present:
            out[m] = {"listed_without_tanks": {"adaptation": sorted(set(sp["adaptation"]) - present),
                                               "evaluation": sorted(set(sp["evaluation"]) - present)},
                      "tanks_in_unlisted_arenas": sorted(present - listed)}
    return out


def round_robin(seeds, n_arenas):
    """Arena of each planned seed under tools/terrain_function_v2.plan_map: order[i % n], order shuffled by seeds[0]."""
    order = list(range(n_arenas))
    random.Random(seeds[0]).shuffle(order)
    return {s: order[i % n_arenas] for i, s in enumerate(seeds)}


def check_empty_arenas(planned, episodes, failures, n_arenas, error_text):
    """implementation_note_supplement1.md section 2. planned: seeds in plan order; episodes: {seed: arena_id} of the
    successful episodes; failures: {seed: error string}. Every condition must hold for ok."""
    rr = round_robin(list(planned), n_arenas)
    ep, fa = set(episodes), set(failures)
    by_arena = {}
    for s in sorted(fa):
        by_arena.setdefault(str(rr.get(s)), []).append(s)
    arenas_with_episodes = {episodes[s] for s in ep}
    failed_arenas = sorted(int(a) for a in by_arena if a != "None")
    checks = {
        "failures_are_the_missing_seeds": not (ep & fa) and (ep | fa) == set(planned),
        "round_robin_reproduces_every_episode_arena": all(rr.get(s) == a for s, a in episodes.items()),
        "failures_in_one_arena": len(by_arena) == 1 and "None" not in by_arena,
        "failed_arena_has_no_episode": bool(failed_arenas) and not (set(failed_arenas) & arenas_with_episodes),
        "every_failure_is_the_spawn_matching_error": all(error_text in str(e) for e in failures.values()),
    }
    return {"ok": all(checks.values()), "checks": checks, "n_planned": len(planned), "n_episodes": len(ep),
            "n_failures": len(fa), "empty_arenas": failed_arenas, "failed_seeds_by_arena": by_arena,
            "n_mismatched_episode_arenas": sum(rr.get(s) != a for s, a in episodes.items())}


def pools(index, split, empty=None):
    """Pools by arena. A listed arena without tanks is allowed only if it is in `empty` ({map: [arena ids]}, from the
    verified empty_arenas.json); a recorded empty arena with tanks, or tanks in an unlisted arena, stop."""
    empty = {m: set(v) for m, v in (empty or {}).items()}
    bad = {}
    for m, d in split_mismatches(index, split).items():
        missing = set(d["listed_without_tanks"]["adaptation"]) | set(d["listed_without_tanks"]["evaluation"])
        if d["tanks_in_unlisted_arenas"] or missing != empty.get(m, set()):
            bad[m] = d
    for m, arenas in empty.items():  # a recorded empty arena must be listed in s1_split.json and have no tank
        sp = split["maps"].get(m)
        present = {r["arena_id"] for r in index if r["map"] == m}
        if sp is None or arenas & present or not arenas <= set(sp["adaptation"]) | set(sp["evaluation"]):
            bad.setdefault(m, {"recorded_empty_arenas": sorted(arenas)})
    if bad:
        raise ValueError("STOP: test index arenas do not match s1_split.json: %s" % json.dumps(bad, default=sorted))
    out = {}
    for m, sp in split["maps"].items():
        adapt, evals = set(sp["adaptation"]), set(sp["evaluation"])
        if adapt & evals:
            raise ValueError("%s: arenas in both pools" % m)
        rows = [r for r in index if r["map"] == m]
        if any((r["arena_id"] in adapt) + (r["arena_id"] in evals) != 1 for r in rows):
            raise ValueError("%s: a tank is not in exactly one pool" % m)
        tanks = {}
        for r in rows:
            tanks.setdefault(r["seed"], []).append(int(r["sample_id"].rsplit("/", 1)[1]))
        bad = [s for s, t in tanks.items() if sorted(t) != list(TANKS)]
        if bad:
            raise ValueError("%s: episodes without exactly tanks 0, 1, 2: %s" % (m, bad[:5]))
        out[m] = {"map_index": sp["map_index"],
                  "adaptation_seeds": sorted({int(r["seed"]) for r in rows if r["arena_id"] in adapt}),
                  "evaluation_ids": [r["sample_id"] for r in rows if r["arena_id"] in evals],
                  "adaptation_arenas": sorted(adapt), "evaluation_arenas": sorted(evals),
                  "empty_arenas": sorted(empty.get(m, set()))}
    return out


def subset_seeds(pool, map_index, k, j):
    if k == 0:
        return []
    return random.Random(SEED_BASE + 1000 * map_index + 10 * k + j).sample(list(pool), min(k, len(pool)))


def subsets(pool_info, split):
    return {m: {k: {j: subset_seeds(p["adaptation_seeds"], split["maps"][m]["map_index"], k, j) for j in SUBSETS}
                for k in K_VALUES if k > 0} for m, p in pool_info.items()}


def kshot_ids(m, seeds):
    return ["%s/%d/%d" % (m, s, t) for s in sorted(seeds) for t in TANKS]


def check_same_predictions(new, committed, ids):
    missing = [i for i in ids if i not in new or i not in committed]
    if missing:
        raise ValueError("k = 0 check: %d ids missing" % len(missing))
    diff = [i for i in ids if new[i] != committed[i]]
    if diff:
        raise ValueError("STOP: k = 0 predictions differ from the committed test predictions on %d of %d tanks (%s)"
                         % (len(diff), len(ids), diff[:3]))
    return len(ids)


def check_disjoint(train_ids, eval_ids):
    both = set(train_ids) & set(eval_ids)
    if both:
        raise ValueError("training and evaluation tanks are not disjoint: %s" % sorted(both)[:3])


# ---------------------------------------------------------------- small-model adaptation

def a2_original(model, X_train, y_train, Xk, yk, seed=0):
    from sklearn.linear_model import LogisticRegression
    sc, C = model["scaler"], model["estimator"].C
    w = len(y_train) / (3 * len(yk))
    X = sc.transform(np.r_[X_train, Xk])
    sw = np.r_[np.ones(len(y_train)), np.full(len(yk), w)]
    est = LogisticRegression(C=C, solver="lbfgs", max_iter=2000, tol=1e-4, random_state=seed).fit(X, np.r_[y_train, yk],
                                                                                                    sample_weight=sw)
    return {"scaler": sc, "estimator": est, "kshot_weight": w}


def a2_unified(model, Xk, yk, max_iter=20):
    """LogisticRegression(warm_start=True, lbfgs, max_iter) from the selected coefficients on the k-shot tanks only,
    with all six classes kept (sklearn's own multinomial objective; see the implementation note section 2.4)."""
    from scipy import optimize
    from sklearn._loss.loss import HalfMultinomialLoss
    from sklearn.linear_model._linear_loss import LinearModelLoss
    est0, sc = model["estimator"], model["scaler"]
    X = np.asarray(sc.transform(Xk), dtype=np.float64)
    y = np.asarray(yk, dtype=np.float64)
    n_classes = len(est0.classes_)
    if list(est0.classes_) != list(range(6)):
        raise ValueError("start model classes are %s" % est0.classes_)
    loss = LinearModelLoss(base_loss=HalfMultinomialLoss(n_classes=n_classes), fit_intercept=True)
    w0 = np.hstack([est0.coef_, est0.intercept_[:, None]]).ravel(order="F")
    l2 = 1.0 / (est0.C * len(y))
    res = optimize.minimize(loss.loss_gradient, w0, method="L-BFGS-B", jac=True, args=(X, y, None, l2, 1),
                            options={"maxiter": max_iter, "maxls": 50, "gtol": est0.tol, "ftol": 64 * np.finfo(float).eps})
    w = res.x.reshape((n_classes, -1), order="F")
    est = copy.deepcopy(est0)
    est.set_params(warm_start=True, max_iter=max_iter)
    est.coef_, est.intercept_ = w[:, :-1].copy(), w[:, -1].copy()
    est.n_iter_ = np.array([int(res.nit)], dtype=np.int32)
    return {"scaler": sc, "estimator": est, "lbfgs": {"nit": int(res.nit), "message": str(res.message)}}


def a3_adapt(model, Xk, yk, epochs=20, seed=0):
    est = copy.deepcopy(model["estimator"])
    if hasattr(est, "_optimizer"):
        del est._optimizer  # the next partial_fit builds a fresh Adam
    est.set_params(batch_size=min(64, len(yk)), random_state=seed)  # partial_fit re-seeds its shuffle from random_state
    X = model["scaler"].transform(Xk)
    for _ in range(epochs):
        est.partial_fit(X, yk)
    return {"scaler": model["scaler"], "estimator": est}


def a4_adapt(model, seq, static, y, epochs=20, lr=1e-4, seed=0):
    import torch
    from intentcot.round3.small import models as M
    s = (seq - np.reshape(model["seq_mean"], (1, 1, -1))) / np.reshape(model["seq_std"], (1, 1, -1))
    c = (static - np.reshape(model["static_mean"], (1, -1))) / np.reshape(model["static_std"], (1, -1))
    t = lambda a: torch.tensor(a, dtype=torch.float32)  # noqa: E731
    s, c, yt = t(s), t(c), torch.tensor(np.asarray(y), dtype=torch.long)
    torch.manual_seed(seed)
    net = M._gru_net(model["channels"], model["static_dim"], model["hidden"])
    net.load_state_dict(copy.deepcopy(model["state_dict"]))
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    gen = torch.Generator().manual_seed(seed)
    batch = min(32, len(yt))
    for _ in range(epochs):
        net.train()
        for idx in torch.randperm(len(yt), generator=gen).split(batch):
            opt.zero_grad()
            torch.nn.functional.cross_entropy(net(s[idx], c[idx]), yt[idx]).backward()
            opt.step()
    out = {k: v for k, v in model.items() if k != "state_dict"}
    out["state_dict"] = {k: v.detach().clone() for k, v in net.state_dict().items()}
    out["adapt"] = {"epochs": epochs, "optimizer": "Adam lr %s" % lr, "batch": batch, "seed": seed}
    return out


# ---------------------------------------------------------------- gains

def _f1_boot(ev, preds, u, W, keep):
    U = MT.unit_confusions(ev, preds, u, keep)
    return float(MT.macro_f1_counts(U.sum(axis=0)[None])[0]), MT.macro_f1_counts(MT.resampled(U, W))


def gain_table(ev, preds, u, W, ks=(8, 32, 128)):
    """preds[arm][k] = list of {sample_id: label} (k = 0: one dict). Per arm, scope (each map present, pooled) and k:
    the subset F1s, their mean, the gain over k = 0, and the bootstrap gain draws (kept in memory, not written)."""
    maps = list(dict.fromkeys(r["map"] for r in ev))
    scopes = {m: [r["map"] == m for r in ev] for m in maps}
    scopes["pooled"] = None
    tab = {}
    for arm, by_k in preds.items():
        tab[arm] = {}
        for scope, keep in scopes.items():
            f0, b0 = _f1_boot(ev, by_k[0][0], u, W, keep)
            row = {"0": {"f1": f0}}
            for k in ks:
                pts, boots = zip(*(_f1_boot(ev, p, u, W, keep) for p in by_k[k]))
                row[str(k)] = {"f1_subsets": list(pts), "f1": float(np.mean(pts)), "gain": float(np.mean(pts)) - f0,
                               "_boot_gain": np.mean(boots, axis=0) - b0}
            tab[arm][scope] = row
    return tab


def gain_difference(tab, a, b, scope, k):
    ra, rb = tab[a][scope][str(k)], tab[b][scope][str(k)]
    d = ra["_boot_gain"] - rb["_boot_gain"]
    return {"estimate": ra["gain"] - rb["gain"], "ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
            "B": int(len(d))}


def public(tab):
    return {arm: {sc: {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in row.items()}
                  for sc, row in by.items()} for arm, by in tab.items()}


# ---------------------------------------------------------------- loading (test stage)

def _rows(path):
    return MT._rows(path)


def load_split():
    reg = json.loads(PREREG_SHA.read_text(encoding="utf-8"))
    want = next(v for k, v in reg.items() if k.endswith("s1_split.json"))
    if sha256(SPLIT) != want:
        raise SystemExit("STOP: s1_split.json SHA changed")
    return json.loads(SPLIT.read_text(encoding="utf-8"))


def check_test_features(names):
    files = json.loads(TEST_MANIFEST.read_text(encoding="utf-8"))["files_sha256"]
    for name in names:
        if sha256(FEAT / name) != files["round3_features_v1/" + name]:
            raise SystemExit("STOP: %s changed since the test build" % name)


def load_empty():
    """{map: [arena ids]} from the verified empty_arenas.json (SHA in the reruns registry), or {} if not written."""
    if not EMPTY.exists():
        return {}
    reg = json.loads(REGISTRY.read_text(encoding="utf-8"))
    if reg.get(EMPTY.relative_to(REGISTRY.parent).as_posix()) != sha256(EMPTY):
        raise SystemExit("STOP: empty_arenas.json is not registered or changed")
    rec = json.loads(EMPTY.read_text(encoding="utf-8"))
    if not rec["ok"]:
        raise SystemExit("STOP: the empty-arena check did not pass")
    return {m: v["check"]["empty_arenas"] for m, v in rec["maps"].items()}


def load_pools():
    check_test_features(("test_index.jsonl",))
    index = MT.load_index(FEAT / "test_index.jsonl")
    split = load_split()
    return index, split, pools(index, split, empty=load_empty())


def cmd_empty_arenas(args):
    """implementation_note_supplement1.md section 2: derive the arena of the failed episodes of every map that has a
    listed arena without tanks. Reads failure files (SHA-checked, `error` only) under TEST_GUARD; no plan file, no log."""
    import sys
    if EMPTY.exists():
        raise SystemExit("%s exists" % EMPTY)
    check_test_features(("test_index.jsonl",))
    index = MT.load_index(FEAT / "test_index.jsonl")
    split = load_split()
    sys.path[:0] = [str(ROOT / "tools")]
    import terrain_function_v2 as V
    manifest = json.loads(COLLECTION.read_text(encoding="utf-8"))
    if manifest["root"] != "data/intent/sc2_terrain_function_v2_20261030":
        raise SystemExit("STOP: unexpected collection manifest root")
    out, ok = {}, True
    for m, d in split_mismatches(index, split).items():
        missing = sorted(set(d["listed_without_tanks"]["adaptation"]) | set(d["listed_without_tanks"]["evaluation"]))
        files = manifest["maps"][m]
        planned = V.seeds_for(split["maps"][m]["map_index"])
        names = {int(Path(k).stem) for k in files if "/episodes/" in k or "/failures/" in k}
        failures, fsha = {}, {}
        for k, want in sorted(files.items()):
            if "/failures/" not in k:
                continue
            path = ROOT / manifest["root"] / k
            got = sha256(path)
            if got != want:
                raise SystemExit("STOP: %s SHA differs from the collection manifest" % k)
            failures[int(path.stem)] = json.loads(path.read_text(encoding="utf-8"))["error"]
            fsha[k] = got
        episodes = {}
        for r in index:
            if r["map"] == m:
                episodes[int(r["seed"])] = r["arena_id"]
        check = check_empty_arenas(planned, episodes, failures, split["maps"][m]["n_arenas"], SPAWN_ERROR)
        check["checks"]["manifest_files_are_the_planned_seeds"] = names == set(planned)
        check["checks"]["derived_empty_arenas_equal_the_listed_arenas_without_tanks"] = check["empty_arenas"] == missing
        check["ok"] = all(check["checks"].values())
        ok = ok and check["ok"] and not d["tanks_in_unlisted_arenas"]
        out[m] = {"listed_without_tanks": d["listed_without_tanks"], "tanks_in_unlisted_arenas": d["tanks_in_unlisted_arenas"],
                  "check": check, "failure_errors": sorted(set(failures.values())), "failure_files_sha256": fsha,
                  "pool": "evaluation" if set(missing) <= set(split["maps"][m]["evaluation"]) else "adaptation",
                  "registered_failure_records": REGISTERED_FAILURES.get(m, [])}
    rec = {"time": datetime.now(timezone.utc).isoformat(), "task": "RR-02 S1 empty-arena check",
           "rule": "runs/round3/reruns/implementation_note_supplement1.md section 2 (user decision: option 1)",
           "arena_assignment": "tools/terrain_function_v2.py plan_map: arena order[i % n_arenas], order = range(n_arenas) "
                               "shuffled by random.Random(seeds[0]); seeds from seeds_for(map_index)",
           "spawn_error": SPAWN_ERROR, "ok": ok, "maps": out, "s1_split_sha256": sha256(SPLIT),
           "test_index_sha256": sha256(FEAT / "test_index.jsonl"), "collection_manifest_sha256": sha256(COLLECTION),
           "code_commit": _git_head()}
    EMPTY.parent.mkdir(parents=True, exist_ok=True)
    EMPTY.write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8", newline="\n")
    reg = json.loads(REGISTRY.read_text(encoding="utf-8")) if REGISTRY.exists() else {}
    reg[EMPTY.relative_to(REGISTRY.parent).as_posix()] = sha256(EMPTY)
    REGISTRY.write_text(json.dumps(reg, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({m: {"ok": v["check"]["ok"], "empty_arenas": v["check"]["empty_arenas"], "checks": v["check"]["checks"],
                          "n_failures": v["check"]["n_failures"], "errors": v["failure_errors"]} for m, v in out.items()},
                     indent=1))
    if not ok:
        raise SystemExit("STOP: the empty-arena check did not pass; no sampling")


def _npz(split):
    with np.load(FEAT / ("%s_full_T16.npz" % split)) as z:
        arr = {k: z[k] for k in ("sample_id", "label", "seq", "patch", "never_seen")}
    arr["obs"] = "full"
    return arr


def _take(arr, ids):
    pos = {str(s): i for i, s in enumerate(arr["sample_id"])}
    sel = np.array([pos[i] for i in ids])
    return {k: (v[sel] if isinstance(v, np.ndarray) else v) for k, v in arr.items()}


def _start_models():
    sums = json.loads(PRED_MANIFEST.read_text(encoding="utf-8"))["model_sha256"]
    out = {}
    for arm, name in START.items():
        path = R3_02 / name / ("model.pt" if arm == "A4" else "model.joblib")
        if sha256(path) != sums[name]:
            raise SystemExit("STOP: start model %s does not match predictions_manifest.json" % path)
        if arm == "A4":
            import torch
            out[arm] = torch.load(path, weights_only=False)
        else:
            import joblib
            out[arm] = joblib.load(path)
    return out


def _predict(arm, model, arr):
    from intentcot.round3.small import data as D
    from intentcot.round3.supp import fixed as FX
    if arm == "A4":
        s, c = D.encode(arr, "gru")
        return FX.gru_predict(model, s, c)
    X = D.encode(arr, "lr" if arm in ("A2", "A2u") else "mlp")
    return model["estimator"].predict(model["scaler"].transform(X))


def _write_preds(path, ids, labels, pred):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as fh:
        for s, l, p in zip(ids, labels, pred):
            fh.write(json.dumps({"sample_id": str(s), "label": LABELS[int(l)], "pred": LABELS[int(p)]}) + "\n")


def _git_head():
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def _empty_summary():
    """Listed arenas without episodes, each with the registered failure record it maps to (supplement 1, section 3)."""
    if not EMPTY.exists():
        return {}
    rec = json.loads(EMPTY.read_text(encoding="utf-8"))
    return {"file": EMPTY.relative_to(ROOT).as_posix(), "sha256": sha256(EMPTY),
            "maps": {m: {"arenas": v["check"]["empty_arenas"], "pool": v["pool"], "episodes": 0,
                         "n_failed_episodes": v["check"]["n_failures"], "error": v["failure_errors"],
                         "registered_failure_records": v["registered_failure_records"]} for m, v in rec["maps"].items()},
            "handling": "pools as in s1_split.json; the arena counts as 0 episodes; nothing moved into the pool"}


def cmd_subsets(args):
    out = OUT / "subsets.json"
    if out.exists():
        raise SystemExit("%s exists" % out)
    index, split, pool_info = load_pools()
    subs = subsets(pool_info, split)
    record = {"time": datetime.now(timezone.utc).isoformat(), "rule": "random.Random(20261031 + 1000*map_index + 10*k + j)"
              ".sample(adaptation-pool episode seeds sorted ascending, min(k, len(pool)))",
              "map_index_note": "map_index from s1_split.json (10 / 11 / 12); the package's 0 / 1 / 2 was a typo (user decision)",
              "s1_split_sha256": sha256(SPLIT), "test_index_sha256": sha256(FEAT / "test_index.jsonl"),
              "empty_arenas": _empty_summary(),
              "maps": {m: {"map_index": p["map_index"], "adaptation_arenas": p["adaptation_arenas"],
                           "evaluation_arenas": p["evaluation_arenas"], "empty_arenas": p["empty_arenas"],
                           "n_adaptation_episodes": len(p["adaptation_seeds"]),
                           "n_evaluation_tanks": len(p["evaluation_ids"]),
                           "subsets": {str(k): {str(j): v for j, v in by_j.items()} for k, by_j in subs[m].items()}}
                       for m, p in pool_info.items()},
              "code_commit": _git_head()}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({m: {"episodes": v["n_adaptation_episodes"], "eval_tanks": v["n_evaluation_tanks"]}
                      for m, v in record["maps"].items()}))


def load_subsets():
    rec = json.loads((OUT / "subsets.json").read_text(encoding="utf-8"))
    index, split, pool_info = load_pools()
    again = subsets(pool_info, split)
    for m in pool_info:
        for k in again[m]:
            for j in SUBSETS:
                if rec["maps"][m]["subsets"][str(k)][str(j)] != again[m][k][j]:
                    raise SystemExit("STOP: subsets.json does not reproduce for %s k=%d j=%d" % (m, k, j))
    return index, split, pool_info, again


def cmd_small(args):
    from threadpoolctl import threadpool_limits
    import torch
    torch.set_num_threads(1)
    small = OUT / "small"
    if small.exists():
        raise SystemExit("%s exists" % small)
    index, split, pool_info, subs = load_subsets()
    check_test_features(("test_full_T16.npz",))
    train_manifest = json.loads((ROOT / "runs/round3/R3-01/features_manifest.json").read_text(encoding="utf-8"))["files_sha256"]
    if sha256(FEAT / "train_full_T16.npz") != train_manifest["train_full_T16.npz"]:
        raise SystemExit("STOP: train_full_T16.npz changed")
    from intentcot.round3.small import data as D
    test, train = _npz("test"), _npz("train")
    X_train, y_train = D.encode(train, "lr"), train["label"]
    starts = _start_models()
    committed = {arm: MT._preds(DESK / ("%s.jsonl" % name)) for arm, name in START.items()}
    log = {"k0_check": {}, "fits": {}}
    with threadpool_limits(limits=1):
        for m, p in pool_info.items():
            ev = _take(test, p["evaluation_ids"])
            for arm in SMALL_ARMS:
                base = "A2" if arm == "A2u" else arm
                pred = _predict(arm, starts[base], ev)
                new = {str(s): LABELS[int(x)] for s, x in zip(ev["sample_id"], pred)}
                log["k0_check"]["%s_%s" % (arm, m)] = check_same_predictions(new, committed[base], p["evaluation_ids"])
                _write_preds(small / ("%s_%s_k0.jsonl" % (arm, m)), ev["sample_id"], ev["label"], pred)
            for k, by_j in subs[m].items():
                for j, seeds in by_j.items():
                    ids = kshot_ids(m, seeds)
                    check_disjoint(ids, p["evaluation_ids"])
                    ks = _take(test, ids)
                    yk = ks["label"]
                    fits = {"A2": a2_original(starts["A2"], X_train, y_train, D.encode(ks, "lr"), yk),
                            "A2u": a2_unified(starts["A2"], D.encode(ks, "lr"), yk),
                            "A3": a3_adapt(starts["A3"], D.encode(ks, "mlp"), yk)}
                    s, c = D.encode(ks, "gru")
                    fits["A4"] = a4_adapt(starts["A4"], s, c, yk)
                    for arm, model in fits.items():
                        _write_preds(small / ("%s_%s_k%d_j%d.jsonl" % (arm, m, k, j)), ev["sample_id"], ev["label"],
                                     _predict(arm, model, ev))
                    log["fits"]["%s_k%d_j%d" % (m, k, j)] = {"n_kshot": len(ids), "classes_in_kshot": sorted(set(map(int, yk))),
                                                             "A2_kshot_weight": fits["A2"]["kshot_weight"],
                                                             "A2u_lbfgs": fits["A2u"]["lbfgs"], "A4": fits["A4"]["adapt"]}
                    print(m, k, j, flush=True)
    files = {p.name: sha256(p) for p in sorted(small.glob("*.jsonl"))}
    (OUT / "small_manifest.json").write_text(json.dumps(
        {"time": datetime.now(timezone.utc).isoformat(), "code_commit": _git_head(), "host": "desktop CPU, one thread",
         "start_models_sha256": {n: json.loads(PRED_MANIFEST.read_text(encoding="utf-8"))["model_sha256"][n] for n in START.values()},
         "a3_shuffle": "MLPClassifier.partial_fit re-seeds its shuffle from random_state = 0 on every call",
         "log": log, "files_sha256": files}, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(log["k0_check"]))


def cmd_report(args):
    if RESULTS.exists():
        raise SystemExit("%s exists" % RESULTS)
    index, split, pool_info, subs = load_subsets()
    a1 = Path(args.a1_run)
    status = json.loads((a1 / "run_status.json").read_text(encoding="utf-8"))
    if status["state"] != "COMPLETED" or status["failed"]:
        raise SystemExit("A1 run not completed")
    from intentcot.round3 import select as SEL
    SEL.verify_files(a1)  # every returned file against FILES.sha256
    eval_ids = [i for m in pool_info for i in pool_info[m]["evaluation_ids"]]
    keep = set(eval_ids)
    ev = [r for r in index if r["sample_id"] in keep]
    small = OUT / "small"
    preds = {arm: {0: [{}]} for arm in ("A1",) + SMALL_ARMS}
    k0_a1 = {}
    for m in pool_info:
        for arm in SMALL_ARMS:
            preds[arm][0][0].update(MT._preds(small / ("%s_%s_k0.jsonl" % (arm, m))))
        job = a1 / "jobs" / ("S1_A1_%s_k0" % m)
        preds["A1"][0][0].update(MT._preds(job / "scores" / "eval.jsonl"))
        k0_a1[m] = json.loads((job / "k0check.json").read_text(encoding="utf-8"))
    committed_a1 = MT._preds(A1_TEST)
    check_same_predictions(preds["A1"][0][0], committed_a1, eval_ids)
    for k in (8, 32, 128):
        for arm in ("A1",) + SMALL_ARMS:
            preds[arm][k] = []
            for j in SUBSETS:
                d = {}
                for m in pool_info:
                    path = (a1 / "jobs" / ("S1_A1_%s_k%d_j%d" % (m, k, j)) / "scores" / "eval.jsonl" if arm == "A1"
                            else small / ("%s_%s_k%d_j%d.jsonl" % (arm, m, k, j)))
                    d.update(MT._preds(path))
                if set(d) != keep:
                    raise SystemExit("STOP: %s k=%d j=%d does not cover the evaluation pool" % (arm, k, j))
                preds[arm][k].append(d)
    tables = {}
    for unit in ("episode", "arena"):
        u = MT.units(ev, unit)
        W = MT.boot_weights(u)  # default_rng(20261031), B = 10,000, within each map
        tab = gain_table(ev, preds, u, W)
        scopes = list(pool_info) + ["pooled"]
        diffs = {"A1_minus_A4": {sc: {str(k): gain_difference(tab, "A1", "A4", sc, k) for k in (8, 32, 128)} for sc in scopes},
                 "A2_minus_A2u": {sc: {str(k): gain_difference(tab, "A2", "A2u", sc, k) for k in (8, 32, 128)} for sc in scopes}}
        tables[unit] = {"table": public(tab), "differences": diffs}
    main = tables["episode"]["differences"]["A1_minus_A4"]
    out = {"time": datetime.now(timezone.utc).isoformat(), "task": "RR-02 R-S1",
           "label": "secondary / supplementary; run after the test results; no multiplicity correction",
           "registration": ["runs/round3/prereg/round3_prereg.yaml secondary.S1", "runs/round3/supplement/supplement_v1.md section 6"],
           "implementation_note": "runs/round3/reruns/implementation_note.md section 2",
           "arms": {"A1": "LoRA continued from the selected seed-0 adapter (dell)", "A2": "original S1 recipe (refit on train + weighted k-shot)",
                    "A2u": "unified recipe (warm start, k-shot only, lbfgs max_iter 20)", "A3": "warm start, 20 epochs",
                    "A4": "warm start, 20 epochs, Adam 1e-4"},
           "best_small_model": "A4 (selection_v1.json best_small_model)",
           "pooled_definition": "macro-F1 over the evaluation-pool tanks of the three maps together",
           "k0_check": {"A1": k0_a1, "A1_committed_equal": len(eval_ids),
                        "small": json.loads((OUT / "small_manifest.json").read_text(encoding="utf-8"))["log"]["k0_check"]},
           "n_evaluation_tanks": {m: len(p["evaluation_ids"]) for m, p in pool_info.items()},
           "empty_arenas": _empty_summary(),
           "main_comparison": {"what": "gain(32) of A1 minus gain(32) of A4, pooled over the three maps",
                               "estimate": main["pooled"]["32"]["estimate"], "episode_ci": main["pooled"]["32"]["ci"],
                               "arena_ci": tables["arena"]["differences"]["A1_minus_A4"]["pooled"]["32"]["ci"],
                               "per_map": {m: {"estimate": main[m]["32"]["estimate"], "episode_ci": main[m]["32"]["ci"],
                                               "arena_ci": tables["arena"]["differences"]["A1_minus_A4"][m]["32"]["ci"]}
                                           for m in pool_info}},
           "bootstrap": {"B": MT.B, "seed": MT.BOOT_SEED, "units": "evaluation-pool episodes (map, seed) resampled within each map; "
                                                                  "arena: evaluation-pool arenas within each map (sensitivity)"},
           "episode": tables["episode"], "arena": tables["arena"],
           "inputs_sha256": {"subsets": sha256(OUT / "subsets.json"), "small_manifest": sha256(OUT / "small_manifest.json"),
                             "a1_files": sha256(a1 / "FILES.sha256"), "s1_split": sha256(SPLIT),
                             "test_index": sha256(FEAT / "test_index.jsonl")},
           "a1_run": a1.resolve().relative_to(ROOT).as_posix(), "code_commit": _git_head()}
    RESULTS.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    reg = json.loads(REGISTRY.read_text(encoding="utf-8")) if REGISTRY.exists() else {}
    for p in (RESULTS, OUT / "subsets.json", OUT / "small_manifest.json"):
        reg[p.relative_to(REGISTRY.parent).as_posix()] = sha256(p)
    REGISTRY.write_text(json.dumps(reg, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(out["main_comparison"], indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("empty-arenas")
    sub.add_parser("subsets")
    sub.add_parser("small")
    rep = sub.add_parser("report")
    rep.add_argument("--a1-run", required=True)
    args = ap.parse_args(argv)
    from intentcot.round3.teststage import gate as G
    closed.enforce(G.TEST_GUARD)
    {"empty-arenas": cmd_empty_arenas, "subsets": cmd_subsets, "small": cmd_small, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()
