"""X10 estimators (supplement_v1_addendum12): IEEE TAES (2025-2026) target motion/intent recognition methods.

X10-MM  MetaMLIR (Ma, An & Huang, IEEE TAES 62:8681-8691, 2026): two-level heterogeneous meta-learning pipeline
        rewritten from official mazz-alt/MetaMLIR (commit ba0ad48):
          Level 1:
            1) 3-block 1D-CNN Backbone (32->64->128, BN, ReLU, MaxPool1d) + Inverted Sinusoidal Positional Encoding
               (along the time axis before flattening so single-sample inference is batch-invariant, D11) + 32-unit
               ReLU terrain branch (D0) + Inverted_Encoding_CHead (Linear -> Sigmoid -> Linear)
            2) DecisionTreeClassifier(min_samples_leaf=40, criterion="entropy") on standardized [flat_seq, static]
            3) KNeighborsClassifier(n_neighbors=k) on standardized [flat_seq, static]
          Level 2:
            LogisticRegression(C=C, solver="lbfgs") stacking [p_knn, p_dt, p_nn], trained on 5-fold stratified OOF
            probabilities within the training set (D12, no map names read) to prevent in-sample overfitting of KNN/CNN.

X10-MN  MIC-Net Intention Layer (Tong, Cai, Hu & Zhang, IEEE TAES 61(5):13286-13304, 2025): BiGRU + Multi-Head
        Self-Attention with residual LayerNorm + temporal mean pooling + 32-unit ReLU terrain branch (D0) -> Linear(6).

Training reads train / validation only and loads no saved weights (a unit test parses this module).
"""
from __future__ import annotations

import math

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
import torch
import torch.nn as nn
import torch.nn.functional as F

from intentcot.round3.x7 import models as XM

N_CLASSES = XM.N_CLASSES          # 6
STATIC_OUT = XM.STATIC_OUT        # 32
EVAL_BATCH = XM.EVAL_BATCH        # 512

# X10-MM (MetaMLIR)
MM_CNN_GRID = tuple({"kernel_size": k, "lr": lr} for k in (3, 5, 7) for lr in (1e-3, 3e-4))
MM_META_GRID = tuple({"k_knn": k, "C": c} for k in (3, 15) for c in (0.1, 1.0))
MM_BATCH, MM_MAX_EPOCHS, MM_PATIENCE = 32, 100, 10
MM_BETAS, MM_DROPOUT, MM_FINAL_CH = (0.9, 0.99), 0.2, 128
MM_DT_MIN_LEAF, MM_OOF_FOLDS = 40, 5

# X10-MN (MIC-Net Intention Layer: BiGRU + Multi-Head Attention)
MN_GRID = tuple({"hidden": h, "heads": nh, "lr": lr}
                for h in (64, 128) for nh in (4, 8) for lr in (1e-3, 3e-4))
MN_BATCH, MN_MAX_EPOCHS, MN_PATIENCE, MN_CLIP, MN_DROPOUT = 64, 100, 10, 4.0, 0.1


# ---------------------------------------------------------------- X10-MM (MetaMLIR)

class MetaMLIRBackboneICH(nn.Module):
    """MetaMLIR Level-1 CNN Backbone + Inverted Sinusoidal Positional Encoding + CHead + D0 terrain branch."""

    def __init__(self, channels, static_dim, T, g):
        super().__init__()
        k1 = int(g["kernel_size"])
        self.conv_block1 = nn.Sequential(
            nn.Conv1d(channels, 32, kernel_size=k1, stride=1, bias=False, padding=k1 // 2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2, padding=1),
            nn.Dropout(MM_DROPOUT),
        )
        self.conv_block2 = nn.Sequential(
            nn.Conv1d(32, 64, kernel_size=8, stride=1, bias=False, padding=4),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2, padding=1),
        )
        self.conv_block3 = nn.Sequential(
            nn.Conv1d(64, MM_FINAL_CH, kernel_size=8, stride=1, bias=False, padding=4),
            nn.BatchNorm1d(MM_FINAL_CH),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2, padding=1),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, channels, T)
            out = self.conv_block3(self.conv_block2(self.conv_block1(dummy)))
            self.out_len = int(out.shape[2])
            self.flat_dim = int(out.shape[1] * out.shape[2])
        # Inverted sinusoidal positional encoding along temporal dimension (D11)
        pos = torch.arange(0, self.out_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, MM_FINAL_CH, 2, dtype=torch.float32) * -(math.log(10000.0) / MM_FINAL_CH))
        pe = torch.zeros(self.out_len, MM_FINAL_CH, dtype=torch.float32)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("inv_pe", pe.flip(0).transpose(0, 1).unsqueeze(0))   # (1, 128, out_len)
        self.static = nn.Linear(static_dim, STATIC_OUT)
        head_dim = self.flat_dim + STATIC_OUT
        self.linear1 = nn.Linear(head_dim, head_dim)
        self.linear2 = nn.Linear(head_dim, N_CLASSES)

    def forward(self, seq, static):
        x = seq.transpose(1, 2)
        x = self.conv_block3(self.conv_block2(self.conv_block1(x)))
        x = x + self.inv_pe[:, :, :x.shape[2]]
        h = x.reshape(x.shape[0], -1)
        z = torch.relu(self.static(static))
        emb = torch.sigmoid(self.linear1(torch.cat([h, z], dim=1)))
        return self.linear2(emb)


def mm_cnn_net(channels, static_dim, T, g):
    return MetaMLIRBackboneICH(channels, static_dim, T, g)


def _flat_tabular(seq, static):
    return np.concatenate([seq.reshape(seq.shape[0], -1), static], axis=1).astype(np.float32)


def _train_single_cnn(seq_tr, st_tr, ytr, seq_eval, st_eval, g, epochs, seed, device):
    """Train one MetaMLIR Level-1 CNN for a fixed number of epochs on already-standardized arrays."""
    XM._seed(seed, device)
    C, S, T = int(seq_tr.shape[2]), int(st_tr.shape[1]), int(seq_tr.shape[1])
    net = mm_cnn_net(C, S, T, g).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=float(g["lr"]), betas=MM_BETAS, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(epochs)))
    xtr = torch.tensor(seq_tr, dtype=torch.float32, device=device)
    ctr = torch.tensor(st_tr, dtype=torch.float32, device=device)
    y_t = torch.tensor(ytr, dtype=torch.long, device=device)
    gen = torch.Generator().manual_seed(int(seed))
    n = len(ytr)
    for _ in range(int(epochs)):
        net.train()
        order = torch.randperm(n, generator=gen)
        for start in range(0, n, MM_BATCH):
            idx = order[start:start + MM_BATCH].to(device)
            opt.zero_grad()
            loss = F.cross_entropy(net(xtr[idx], ctr[idx]), y_t[idx])
            loss.backward()
            opt.step()
        sched.step()
    xev = torch.tensor(seq_eval, dtype=torch.float32, device=device)
    cev = torch.tensor(st_eval, dtype=torch.float32, device=device)
    logits = XM.logits_in_batches(net, xev, cev, EVAL_BATCH)
    return F.softmax(logits, dim=1).numpy(), XM._state(net)


def fit_mm(seq_tr, st_tr, ytr, seq_va, st_va, yva, seed, cnn_grid=MM_CNN_GRID, meta_grid=MM_META_GRID,
           max_epochs=MM_MAX_EPOCHS, patience=MM_PATIENCE, n_folds=MM_OOF_FOLDS, device="cpu"):
    # Step 1: Select Level-1 CNN config and epoch on validation macro-F1 using shared XM.fit_neural
    def _opt(net, g, n):
        opt = torch.optim.Adam(net.parameters(), lr=float(g["lr"]), betas=MM_BETAS, weight_decay=0.0)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(max_epochs)))
        return opt, sched

    cnn_res = XM.fit_neural("X10-MM-CNN", cnn_grid, mm_cnn_net, _opt, seq_tr, st_tr, ytr, seq_va, st_va, yva, seed,
                            batch=lambda g: MM_BATCH, max_epochs=max_epochs, patience=patience, loss=F.cross_entropy,
                            clip=None, eval_batch=EVAL_BATCH, device=device,
                            describe={"batch": MM_BATCH, "optimizer": "Adam(betas=(0.9,0.99)) + CosineAnnealingLR"})
    cnn_model = cnn_res["model"]
    best_cnn_cfg = cnn_model["config"]
    best_cnn_epoch = int(cnn_res["selected"]["epoch"])
    p_nn_va = cnn_res["val_proba"].astype(np.float64)

    # Standardized arrays (same norm as cnn_model)
    (s_tr, s_va), (c_tr, c_va), norm = XM.standardise_inputs(seq_tr, st_tr, (seq_va,), (st_va,))
    x_tr_tab = _flat_tabular(s_tr, c_tr)
    x_va_tab = _flat_tabular(s_va, c_va)

    # Step 2: 5-fold stratified OOF probabilities inside training set (D12)
    skf = StratifiedKFold(n_splits=int(n_folds), shuffle=True, random_state=int(seed))
    folds = list(skf.split(x_tr_tab, ytr))

    oof_nn = np.zeros((len(ytr), N_CLASSES), dtype=np.float64)
    oof_dt = np.zeros((len(ytr), N_CLASSES), dtype=np.float64)
    for fi, (ti, vi) in enumerate(folds):
        p_nn_f, _ = _train_single_cnn(s_tr[ti], c_tr[ti], ytr[ti], s_tr[vi], c_tr[vi],
                                      best_cnn_cfg, best_cnn_epoch, int(seed) * 100 + fi + 1, device)
        oof_nn[vi] = p_nn_f
        dt_f = DecisionTreeClassifier(min_samples_leaf=MM_DT_MIN_LEAF, criterion="entropy", random_state=int(seed))
        dt_f.fit(x_tr_tab[ti], ytr[ti])
        oof_dt[vi] = dt_f.predict_proba(x_tr_tab[vi])

    # Full-train DT
    dt_full = DecisionTreeClassifier(min_samples_leaf=MM_DT_MIN_LEAF, criterion="entropy", random_state=int(seed))
    dt_full.fit(x_tr_tab, ytr)
    p_dt_va = dt_full.predict_proba(x_va_tab)

    # Step 3: Evaluate Level-2 meta-grid (k_knn x C) on validation macro-F1 (strictly greater replaces)
    knn_cache = {}
    best_f1 = -1.0
    best_meta = None
    meta_trace = []
    for gi, mg in enumerate(meta_grid):
        k_knn = int(mg["k_knn"])
        if k_knn not in knn_cache:
            oof_knn = np.zeros((len(ytr), N_CLASSES), dtype=np.float64)
            for ti, vi in folds:
                kn_f = KNeighborsClassifier(n_neighbors=k_knn)
                kn_f.fit(x_tr_tab[ti], ytr[ti])
                oof_knn[vi] = kn_f.predict_proba(x_tr_tab[vi])
            kn_full = KNeighborsClassifier(n_neighbors=k_knn)
            kn_full.fit(x_tr_tab, ytr)
            p_knn_va = kn_full.predict_proba(x_va_tab)
            knn_cache[k_knn] = (oof_knn, kn_full, p_knn_va)
        oof_knn, kn_full, p_knn_va = knn_cache[k_knn]

        z_tr = np.concatenate([oof_knn, oof_dt, oof_nn], axis=1)
        z_va = np.concatenate([p_knn_va, p_dt_va, p_nn_va], axis=1)
        lr_meta = LogisticRegression(C=float(mg["C"]), solver="lbfgs", max_iter=1000)
        lr_meta.fit(z_tr, ytr)
        proba_va = lr_meta.predict_proba(z_va)
        pred_va = proba_va.argmax(1)
        f1 = float(XM.macro_f1(yva, pred_va))
        meta_trace.append({"meta_grid_index": gi, "config": dict(mg), "validation_macro_f1": f1})
        if f1 > best_f1:
            best_f1 = f1
            best_meta = (gi, dict(mg), kn_full, lr_meta, pred_va, proba_va)

    gi, best_mg, kn_full, lr_meta, val_pred, val_proba = best_meta
    model_bundle = {
        "kind": "X10-MM",
        "cnn_config": dict(best_cnn_cfg),
        "cnn_epoch": best_cnn_epoch,
        "meta_config": best_mg,
        "channels": int(seq_tr.shape[2]),
        "static_dim": int(st_tr.shape[1]),
        "T": int(seq_tr.shape[1]),
        **norm,
        "cnn_state_dict": cnn_model["state_dict"],
        "dt": dt_full,
        "knn": kn_full,
        "meta_lr": lr_meta,
    }
    selected = {
        "model": "X10-MM",
        "validation_macro_f1": best_f1,
        "cnn_selected": cnn_res["selected"],
        "meta_grid_index": gi,
        "meta_config": best_mg,
        "oof_folds": int(n_folds),
        "dt_min_samples_leaf": MM_DT_MIN_LEAF,
    }
    return {
        "model": model_bundle,
        "selected": selected,
        "val_pred": val_pred,
        "val_proba": val_proba,
        "trace": {"cnn_trace": cnn_res["trace"], "meta_trace": meta_trace},
    }


# ---------------------------------------------------------------- X10-MN (MIC-Net Intention Layer)

class MICNetIntention(nn.Module):
    """MIC-Net Intention Layer (Tong et al., IEEE TAES 2025): BiGRU + Multi-Head Attention + D0 terrain branch."""

    def __init__(self, channels, static_dim, T, g):
        super().__init__()
        h = int(g["hidden"])
        nh = int(g["heads"])
        d_bi = 2 * h
        self.gru = nn.GRU(channels, h, num_layers=1, batch_first=True, bidirectional=True)
        self.attn = nn.MultiheadAttention(embed_dim=d_bi, num_heads=nh, dropout=MN_DROPOUT, batch_first=True)
        self.norm = nn.LayerNorm(d_bi)
        self.drop = nn.Dropout(MN_DROPOUT)
        self.head = XM.TerrainHead(d_bi, static_dim)

    def forward(self, seq, static):
        out, _ = self.gru(seq)
        attn_out, _ = self.attn(out, out, out, need_weights=False)
        h = self.norm(out + self.drop(attn_out)).mean(dim=1)
        return self.head(h, static)


def mn_net(channels, static_dim, T, g):
    return MICNetIntention(channels, static_dim, T, g)


def fit_mn(seq_tr, st_tr, ytr, seq_va, st_va, yva, seed, grid=MN_GRID, max_epochs=MN_MAX_EPOCHS, patience=MN_PATIENCE,
           device="cpu"):
    opt = lambda net, g, n: (torch.optim.Adam(net.parameters(), lr=float(g["lr"])), None)  # noqa: E731
    return XM.fit_neural("X10-MN", grid, mn_net, opt, seq_tr, st_tr, ytr, seq_va, st_va, yva, seed,
                         batch=lambda g: MN_BATCH, max_epochs=max_epochs, patience=patience, loss=F.cross_entropy,
                         clip=MN_CLIP, eval_batch=EVAL_BATCH, device=device,
                         describe={"batch": MN_BATCH, "optimizer": "Adam(lr grid)", "clip": MN_CLIP,
                                   "dropout": MN_DROPOUT, "eval_batch": EVAL_BATCH,
                                   "upstream": "MIC-Net Intention Layer (Tong et al., IEEE TAES 2025)"})


def build(model):
    kind = model["kind"]
    C, S, T = model["channels"], model["static_dim"], model["T"]
    if kind == "X10-MM":
        net, state = mm_cnn_net(C, S, T, model["cnn_config"]), model["cnn_state_dict"]
    elif kind == "X10-MN":
        net, state = mn_net(C, S, T, model["config"]), model["state_dict"]
    else:
        raise ValueError("not an X10 model: %r" % kind)
    net.load_state_dict(state)
    net.eval()
    return net
