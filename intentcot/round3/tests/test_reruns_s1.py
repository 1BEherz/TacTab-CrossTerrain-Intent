"""RR-02 R-S1 (runs/round3/reruns/implementation_note.md section 2): pools, sampling, k = 0 reproduction, small-model
adaptation, gains with the paired episode bootstrap. Synthetic data only; no test file is opened."""
import copy
import random

import numpy as np
import pytest

from intentcot.round3 import features as R
from intentcot.round3.small import models as M
from intentcot.round3.supp import fixed as FX
from intentcot.round3.teststage import metrics as MT
from intentcot.round3.teststage import s1 as S1

LABELS = R.LABELS


def _index(maps=("FractureLE", "OdysseyLE"), arenas=4, eps_per_arena=3, seed=0):
    rng = np.random.default_rng(seed)
    rows, s = [], 100
    for m in maps:
        for a in range(arenas):
            for _ in range(eps_per_arena):
                s += 7
                for t in range(3):
                    rows.append({"sample_id": "%s/%d/%d" % (m, s, t), "map": m, "seed": s, "arena_id": a,
                                 "label": LABELS[int(rng.integers(6))]})
    return rows


def _split(maps=("FractureLE", "OdysseyLE"), arenas=4):
    return {"maps": {m: {"map_index": 10 + i, "adaptation": [0, 2], "evaluation": [1, 3]}
                     for i, m in enumerate(maps)}}


# ---------------------------------------------------------------- pools and sampling

def test_pools_split_by_arena_and_sort_adaptation_episodes_by_seed():
    index = _index()
    pools = S1.pools(index, _split())
    p = pools["FractureLE"]
    assert p["adaptation_seeds"] == sorted(p["adaptation_seeds"])
    assert {r["arena_id"] for r in index if r["map"] == "FractureLE" and r["seed"] in p["adaptation_seeds"]} == {0, 2}
    ev = [r for r in index if r["sample_id"] in set(p["evaluation_ids"])]
    assert {r["arena_id"] for r in ev} == {1, 3} and {r["map"] for r in ev} == {"FractureLE"}
    assert len(p["adaptation_seeds"]) == 6 and len(p["evaluation_ids"]) == 18


def test_pools_stop_on_unknown_arena_or_incomplete_episode():
    index = _index()
    bad = copy.deepcopy(_split())
    bad["maps"]["FractureLE"]["evaluation"] = [1]
    with pytest.raises(ValueError):
        S1.pools(index, bad)
    with pytest.raises(ValueError):
        S1.pools([r for r in index if r["sample_id"] != index[0]["sample_id"]], _split())
    extra = copy.deepcopy(_split())
    extra["maps"]["FractureLE"]["evaluation"] = [1, 3, 9]
    with pytest.raises(ValueError):
        S1.pools(index, extra)


def test_subset_uses_the_registered_formula_with_map_index_from_s1_split():
    pool = list(range(1000, 1200, 2))
    got = S1.subset_seeds(pool, 10, 32, 2)
    assert got == random.Random(20261031 + 1000 * 10 + 10 * 32 + 2).sample(pool, 32)
    assert S1.subset_seeds(pool[:5], 11, 8, 0) == random.Random(20261031 + 11000 + 80).sample(pool[:5], 5)
    assert S1.subset_seeds(pool, 10, 0, 0) == []


def test_subsets_for_all_k_and_kshot_ids_take_all_three_tanks_in_seed_order():
    index = _index()
    split = _split()
    subs = S1.subsets(S1.pools(index, split), split)
    assert sorted(subs["FractureLE"]) == [8, 32, 128]
    assert sorted(subs["FractureLE"][8]) == [0, 1, 2]
    seeds = subs["FractureLE"][8][1]
    assert len(seeds) == 6  # min(k, len(pool))
    ids = S1.kshot_ids("FractureLE", seeds)
    assert ids == ["FractureLE/%d/%d" % (s, t) for s in sorted(seeds) for t in (0, 1, 2)]


def test_k0_check_stops_on_any_changed_prediction():
    a = {"x": "gain_height", "y": "hold_choke"}
    assert S1.check_same_predictions(a, dict(a), ["x", "y"]) == 2
    with pytest.raises(ValueError):
        S1.check_same_predictions(a, {"x": "gain_height", "y": "open_flank"}, ["x", "y"])
    with pytest.raises(ValueError):
        S1.check_same_predictions(a, {"x": "gain_height"}, ["x", "y"])


def test_training_and_evaluation_ids_must_be_disjoint():
    S1.check_disjoint(["a", "b"], ["c"])
    with pytest.raises(ValueError):
        S1.check_disjoint(["a", "b"], ["b", "c"])


# ---------------------------------------------------------------- small-model adaptation

def _data(n=240, d=6, seed=0, classes=6):
    rng = np.random.default_rng(seed)
    y = rng.integers(classes, size=n)
    X = rng.normal(size=(n, d)) + np.eye(6)[y][:, :d] * 2.0
    return X, y


def _lr_model(X, y, C=0.01):
    return FX.lr_fixed(X, y, C=C, seed=0)["model"]


def test_a2_original_reuses_scaler_and_weights_kshot_rows():
    from sklearn.linear_model import LogisticRegression
    Xtr, ytr = _data(300)
    Xk, yk = _data(24, seed=5)
    model = _lr_model(Xtr, ytr)
    before = copy.deepcopy(model["scaler"].mean_)
    out = S1.a2_original(model, Xtr, ytr, Xk, yk)
    assert out["scaler"] is model["scaler"] and np.array_equal(model["scaler"].mean_, before)
    w = np.r_[np.ones(300), np.full(24, 300 / (3 * 24))]
    ref = LogisticRegression(C=0.01, solver="lbfgs", max_iter=2000, tol=1e-4, random_state=0).fit(
        model["scaler"].transform(np.r_[Xtr, Xk]), np.r_[ytr, yk], sample_weight=w)
    assert np.allclose(out["estimator"].coef_, ref.coef_)
    assert out["kshot_weight"] == pytest.approx(300 / 72)


def test_a2_unified_matches_sklearn_warm_start_when_all_classes_present():
    from sklearn.linear_model import LogisticRegression
    Xtr, ytr = _data(300)
    Xk, yk = _data(60, seed=3)
    assert len(set(yk)) == 6
    model = _lr_model(Xtr, ytr)
    out = S1.a2_unified(model, Xk, yk)
    ref = copy.deepcopy(model["estimator"])
    ref.set_params(warm_start=True, max_iter=20)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref.fit(model["scaler"].transform(Xk), yk)
    assert np.abs(out["estimator"].coef_ - ref.coef_).max() < 1e-6
    assert np.abs(out["estimator"].intercept_ - ref.intercept_).max() < 1e-6
    Xs = model["scaler"].transform(Xk)
    assert np.array_equal(out["estimator"].predict(Xs), ref.predict(Xs))
    assert not np.array_equal(out["estimator"].coef_, model["estimator"].coef_)


def test_a2_unified_keeps_six_classes_when_kshot_lacks_some():
    Xtr, ytr = _data(300)
    Xk, yk = _data(24, seed=3, classes=3)
    model = _lr_model(Xtr, ytr)
    coef0 = model["estimator"].coef_.copy()
    out = S1.a2_unified(model, Xk, yk)
    assert out["estimator"].coef_.shape == (6, Xtr.shape[1])
    assert list(out["estimator"].classes_) == list(range(6))
    assert np.array_equal(model["estimator"].coef_, coef0)  # the start model is not changed


def test_a3_adapt_resets_optimizer_runs_twenty_epochs_and_leaves_start_untouched():
    Xtr, ytr = _data(300)
    start = FX.mlp_fixed(Xtr, ytr, hidden=[8], epochs=6, seed=0)["model"]
    coefs0 = [c.copy() for c in start["estimator"].coefs_]
    t0 = start["estimator"]._optimizer.t
    Xk, yk = _data(24, seed=4)
    out = S1.a3_adapt(start, Xk, yk)
    est = out["estimator"]
    assert est.batch_size == 24
    assert est._optimizer.t == 20  # fresh Adam: one step per batch, one batch per epoch, 20 epochs
    assert t0 > 20
    assert all(np.array_equal(a, b) for a, b in zip(start["estimator"].coefs_, coefs0))
    assert out["scaler"] is start["scaler"]
    again = S1.a3_adapt(start, Xk, yk)
    assert all(np.array_equal(a, b) for a, b in zip(est.coefs_, again["estimator"].coefs_))


def test_a4_adapt_is_deterministic_keeps_standardisation_and_changes_weights():
    import torch
    rng = np.random.default_rng(0)
    seq, st, y = rng.normal(size=(64, 4, 3)), rng.normal(size=(64, 5)), rng.integers(6, size=64)
    start = FX.gru_fixed(seq, st, y, hidden=8, epochs=2, seed=0)["model"]
    sd0 = {k: v.clone() for k, v in start["state_dict"].items()}
    out = S1.a4_adapt(start, seq[:24], st[:24], y[:24])
    again = S1.a4_adapt(start, seq[:24], st[:24], y[:24])
    assert all(torch.equal(out["state_dict"][k], again["state_dict"][k]) for k in sd0)
    assert any(not torch.equal(out["state_dict"][k], sd0[k]) for k in sd0)
    assert all(torch.equal(start["state_dict"][k], sd0[k]) for k in sd0)
    assert np.array_equal(out["seq_mean"], start["seq_mean"]) and np.array_equal(out["static_std"], start["static_std"])
    assert out["adapt"] == {"epochs": 20, "optimizer": "Adam lr 0.0001", "batch": 24, "seed": 0}


def test_a4_adapt_batch_is_capped_at_32():
    rng = np.random.default_rng(1)
    seq, st, y = rng.normal(size=(96, 4, 3)), rng.normal(size=(96, 5)), rng.integers(6, size=96)
    start = FX.gru_fixed(seq, st, y, hidden=8, epochs=1, seed=0)["model"]
    assert S1.a4_adapt(start, seq, st, y, epochs=1)["adapt"]["batch"] == 32


# ---------------------------------------------------------------- gains and bootstrap

def _preds(index, acc, seed):
    rng = np.random.default_rng(seed)
    return {r["sample_id"]: (r["label"] if rng.random() < acc else LABELS[int(rng.integers(6))]) for r in index}


def test_gain_table_point_values_and_identical_arms_give_zero_difference():
    index = _index(arenas=6, eps_per_arena=5)
    ev = [r for r in index if r["arena_id"] in (1, 3, 5)]
    u = MT.units(ev, "episode")
    W = MT.boot_weights(u, B=200, seed=1)
    p0 = _preds(ev, 0.5, 0)
    arm = {0: [p0], 32: [_preds(ev, 0.7, s) for s in (1, 2, 3)]}
    tab = S1.gain_table(ev, {"A1": arm, "A4": copy.deepcopy(arm)}, u, W, ks=(32,))
    f0 = MT.point(ev, p0)["macro_f1"]
    fk = np.mean([MT.point(ev, p)["macro_f1"] for p in arm[32]])
    assert tab["A1"]["pooled"]["32"]["gain"] == pytest.approx(fk - f0)
    assert tab["A1"]["pooled"]["32"]["f1_subsets"] == pytest.approx([MT.point(ev, p)["macro_f1"] for p in arm[32]])
    keep = [r["map"] == "FractureLE" for r in ev]
    assert tab["A1"]["FractureLE"]["0"]["f1"] == pytest.approx(MT.point(ev, p0, keep)["macro_f1"])
    d = S1.gain_difference(tab, "A1", "A4", "pooled", 32)
    assert d["estimate"] == pytest.approx(0.0) and d["ci"] == pytest.approx([0.0, 0.0])


def test_gain_difference_is_paired_over_episodes():
    index = _index(arenas=6, eps_per_arena=5)
    ev = [r for r in index if r["arena_id"] in (1, 3, 5)]
    u = MT.units(ev, "episode")
    W = MT.boot_weights(u, B=300, seed=2)
    p0 = _preds(ev, 0.5, 0)
    good = {0: [p0], 32: [_preds(ev, 0.95, s) for s in (1, 2, 3)]}
    flat = {0: [p0], 32: [p0, p0, p0]}
    tab = S1.gain_table(ev, {"A1": good, "A4": flat}, u, W, ks=(32,))
    d = S1.gain_difference(tab, "A1", "A4", "pooled", 32)
    assert d["estimate"] > 0.2 and d["ci"][0] > 0
    assert tab["A4"]["pooled"]["32"]["gain"] == pytest.approx(0.0)


# ---------------------------------------------------------------- empty arena (implementation_note_supplement1.md)

SPAWN_ERR = "RuntimeError('created tanks do not sit on the planned spawns')"


def test_round_robin_is_a_permutation_per_block_and_seeded_by_the_first_seed():
    seeds = list(range(917010000, 917010400))
    rr = S1.round_robin(seeds, 19)
    order = list(range(19))
    random.Random(seeds[0]).shuffle(order)
    assert [rr[s] for s in seeds[:19]] == order
    for b in range(0, 400 - 19, 19):
        assert sorted(rr[s] for s in seeds[b:b + 19]) == list(range(19))
    assert all(rr[seeds[i]] == rr[seeds[i + 19]] for i in range(400 - 19))


def _collection(empty_arena=9, n=19, n_seeds=400):
    seeds = list(range(917010000, 917010000 + n_seeds))
    rr = S1.round_robin(seeds, n)
    episodes = {s: a for s, a in rr.items() if a != empty_arena}
    failures = {s: SPAWN_ERR for s, a in rr.items() if a == empty_arena}
    return seeds, episodes, failures


def test_empty_arena_check_passes_only_when_every_condition_holds():
    seeds, ep, fa = _collection()
    rep = S1.check_empty_arenas(seeds, ep, fa, 19, "created tanks do not sit on the planned spawns")
    assert rep["ok"] and rep["empty_arenas"] == [9] and rep["n_failures"] == len(fa) == 21
    assert rep["failed_seeds_by_arena"] == {"9": sorted(fa)}
    # one failure in another arena
    ep2, fa2 = dict(ep), dict(fa)
    s = next(iter(ep2))
    fa2[s] = SPAWN_ERR
    del ep2[s]
    assert not S1.check_empty_arenas(seeds, ep2, fa2, 19, "created tanks do not sit on the planned spawns")["ok"]
    # a different error
    fa3 = dict(fa)
    fa3[next(iter(fa3))] = "RuntimeError('timeout')"
    assert not S1.check_empty_arenas(seeds, ep, fa3, 19, "created tanks do not sit on the planned spawns")["ok"]
    # an episode whose arena differs from the round robin
    ep4 = dict(ep)
    s = next(iter(ep4))
    ep4[s] = (ep4[s] + 1) % 19
    assert not S1.check_empty_arenas(seeds, ep4, fa, 19, "created tanks do not sit on the planned spawns")["ok"]
    # a seed both an episode and a failure, or a planned seed missing
    ep5 = dict(ep)
    ep5[next(iter(fa))] = 9
    assert not S1.check_empty_arenas(seeds, ep5, fa, 19, "created tanks do not sit on the planned spawns")["ok"]
    ep6 = dict(ep)
    del ep6[next(iter(ep6))]
    assert not S1.check_empty_arenas(seeds, ep6, fa, 19, "created tanks do not sit on the planned spawns")["ok"]


def test_pools_allow_a_listed_empty_arena_only_when_recorded():
    index = [r for r in _index() if not (r["map"] == "FractureLE" and r["arena_id"] == 3)]
    with pytest.raises(ValueError):
        S1.pools(index, _split())
    p = S1.pools(index, _split(), empty={"FractureLE": [3]})
    ev = {r["arena_id"] for r in index if r["sample_id"] in set(p["FractureLE"]["evaluation_ids"])}
    assert ev == {1} and p["FractureLE"]["empty_arenas"] == [3] and p["OdysseyLE"]["empty_arenas"] == []
    assert sum(len(v["evaluation_ids"]) + 3 * len(v["adaptation_seeds"]) for v in p.values()) == len(index)
    with pytest.raises(ValueError):  # recorded as empty but has tanks
        S1.pools(_index(), _split(), empty={"FractureLE": [3]})
    with pytest.raises(ValueError):  # a different arena is missing
        S1.pools(index, _split(), empty={"FractureLE": [1]})
    extra = copy.deepcopy(_split())
    extra["maps"]["FractureLE"]["evaluation"] = [1]
    with pytest.raises(ValueError):  # tanks in an unlisted arena still stop
        S1.pools(_index(), extra, empty={"FractureLE": [3]})
