"""X7 estimators and validation-only selection (supplement_v1_addendum9 sections 2-3; runs/round3/X7/implementation_note.md
sections 3-8). TabPFN v2 (X7-PF) is in x7.pfn.

X7-GR  GRNet (Chiari et al., ICAPS 2023): input projection (D2), LSTM, word attention, six sigmoid outputs (D3).
X7-GM  GRAML (Shamir & Mirsky, IJCAI 2025): Siamese LSTM, exp(-L1) similarity, pair BCE, per-class library.
X7-TN  TimesNet (Wu et al., ICLR 2023): vendored Time-Series-Library model, our terrain branch and output layer.
X7-MT  ModernTCN (Luo & Wang, ICLR 2024): vendored model, our terrain branch and output layer.
X7-OF  GPT4TS / One Fits All (Zhou et al., NeurIPS 2023): rewritten from the official code; pretrained GPT-2 (first six
       layers, only LayerNorm and position embeddings trained) read from the fixed local directory GPT2_DIR.

Training reads train / validation only. Apart from GPT-2 in of_net, nothing here loads saved weights (a unit test parses
this module). Inputs are the A4 GRU encoding standardised exactly as A4. Selection: strictly greater validation macro-F1
replaces the current best, so ties keep the earlier grid point, then the earlier epoch.
"""
from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from intentcot.round3.small import models as M
from intentcot.round3.x5 import models as X5
from intentcot.round3.x5.infer import _apply_norm as apply_norm
from intentcot.round3.x7 import vendor_loader as VL

macro_f1 = M.macro_f1
standardise_inputs = X5.standardise_inputs
STATIC_OUT = 32
N_CLASSES = 6
EVAL_BATCH = 512

# X7-GR (grid order: E outer, H, dropout inner)
GR_GRID = tuple({"E": e, "H": h, "dropout": p} for e in (100, 200) for h in (256, 512) for p in (0.0, 0.15))
GR_LR, GR_BETAS, GR_EPS, GR_BATCH, GR_MAX_EPOCHS, GR_PATIENCE = 1e-3, (0.9, 0.99), 1e-7, 64, 100, 10
GR_ATT_EPS = 1e-7

# X7-GM
GM_HIDDEN = (8, 32, 128)
GM_LIBRARY = (5, 50)
GM_PAIRS, GM_BATCH, GM_MAX_EPOCHS, GM_PATIENCE = 40000, 32, 20, 5
GM_ADADELTA = {"lr": 1.0, "rho": 0.9, "eps": 1e-6, "weight_decay": 0.1}

# X7-TN (official UEA configurations, in tie order)
TN_GRID = ({"e_layers": 2, "d_model": 16, "d_ff": 32, "top_k": 3},
           {"e_layers": 2, "d_model": 32, "d_ff": 64, "top_k": 3},
           {"e_layers": 2, "d_model": 64, "d_ff": 256, "top_k": 3})
TN_LR, TN_BATCH, TN_MAX_EPOCHS, TN_PATIENCE, TN_CLIP, TN_DROPOUT, TN_NUM_KERNELS = 1e-3, 16, 30, 10, 4.0, 0.1, 6
TN_EVAL_BATCH = 16

# X7-MT (official UEA configurations a, b, c, in tie order)
MT_GRID = (
    {"name": "a", "patch_size": 1, "patch_stride": 1, "num_blocks": [1], "large_size": [13], "small_size": [5],
     "dims": [32], "ffn_ratio": 1, "dropout": 0.1, "class_dropout": 0.1, "lr": 1e-3, "batch": 32},
    {"name": "b", "patch_size": 1, "patch_stride": 1, "num_blocks": [1], "large_size": [13], "small_size": [5],
     "dims": [256], "ffn_ratio": 4, "dropout": 0.1, "class_dropout": 0.1, "lr": 1e-3, "batch": 32},
    {"name": "c", "patch_size": 8, "patch_stride": 4, "num_blocks": [1, 1], "large_size": [13, 13], "small_size": [5, 5],
     "dims": [32, 64], "ffn_ratio": 1, "dropout": 0.1, "class_dropout": 0.0, "lr": 5e-4, "batch": 64},
)
MT_MAX_EPOCHS, MT_PATIENCE, MT_CLIP, MT_PCT_START, MT_ADJUST_EVERY = 100, 10, 4.0, 0.3, 5
MT_FIXED = {"stem_ratio": 6, "downsample_ratio": 2, "dw_dims": [256, 256, 256, 256], "small_kernel_merged": False,
            "head_dropout": 0.0, "use_multi_scale": False, "revin": 1, "affine": 0, "subtract_last": 0, "freq": "h",
            "individual": 0, "pred_len": 96, "kernel_size": 25, "decomposition": 0}

# X7-OF (grid order: (patch, stride) outer, lr inner)
OF_GRID = tuple({"patch": p, "stride": s, "lr": lr} for p, s in ((4, 2), (8, 4)) for lr in (1e-3, 1e-4))
OF_BATCH, OF_EPOCHS, OF_LAYERS, OF_D, OF_DROPOUT = 64, 50, 6, 768, 0.1
GPT2_DIR = Path("C:/Users/user/models/gpt2")
GPT2_SAFETENSORS_SHA256 = "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707"
GPT2_CONFIG_SHA256 = "0daed7749b4f02b8f76240d5444551d7b08712dab4d0adb8239c56ba823bb7b4"


# ---------------------------------------------------------------- shared

class TerrainHead(nn.Module):
    """[backbone features, ReLU(Linear(static -> 32))] -> Linear -> 6 (deviation D0)."""

    def __init__(self, feat_dim, static_dim):
        super().__init__()
        self.static = nn.Linear(static_dim, STATIC_OUT)
        self.out = nn.Linear(feat_dim + STATIC_OUT, N_CLASSES)

    def forward(self, feat, static):
        return self.out(torch.cat([feat, torch.relu(self.static(static))], dim=1))


def _seed(seed, device):
    torch.manual_seed(seed)
    if torch.device(device).type == "cuda":
        torch.cuda.manual_seed_all(seed)


def _prepare(seq_tr, st_tr, seq_va, st_va, device):
    (s_tr, s_va), (c_tr, c_va), norm = standardise_inputs(seq_tr, st_tr, (seq_va,), (st_va,))
    t = lambda a: torch.tensor(a, dtype=torch.float32, device=device)  # noqa: E731
    return t(s_tr), t(s_va), t(c_tr), t(c_va), norm


def logits_in_batches(net, seq, static, batch):
    """Eval-mode logits in file order, `batch` rows at a time (TimesNet's periods depend on the batch)."""
    net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(seq), batch):
            out.append(net(seq[i:i + batch], static[i:i + batch]).float().cpu())
    return torch.cat(out)


def _state(net, keep=None):
    return {k: v.detach().cpu().clone() for k, v in net.state_dict().items() if keep is None or keep(k)}


class Stopper:
    """Patience counter: an epoch whose score does not exceed this grid point's best so far adds one (note sections 4-7)."""

    def __init__(self, patience):
        self.patience, self.best, self.stale = patience, -1.0, 0

    def update(self, score):
        if score > self.best:
            self.best, self.stale = score, 0
            return False
        self.stale += 1
        return self.patience is not None and self.stale >= self.patience


def fit_neural(kind, grid, build, optimiser, seq_tr, st_tr, ytr, seq_va, st_va, yva, seed, *, batch, max_epochs,
               patience, loss, clip=None, epoch_end=None, eval_batch=EVAL_BATCH, device="cpu", keep=None, describe=None):
    """Shared loop for X7-GR, TN, MT and OF. build(C, S, T, g) -> net; optimiser(net, g, n_batches) -> (opt, state);
    batch(g) -> batch size; epoch_end(opt, state, epoch) after each epoch; keep(key) filters the saved state_dict."""
    dev = torch.device(device)
    S_tr, S_va, C_tr, C_va, norm = _prepare(seq_tr, st_tr, seq_va, st_va, dev)
    Y_tr = torch.tensor(ytr, dtype=torch.long, device=dev)
    T, channels, static_dim = int(seq_tr.shape[1]), int(seq_tr.shape[2]), int(st_tr.shape[1])
    trace, best = [], None
    for gi, g in enumerate(grid):
        _seed(seed, dev)
        net = build(channels, static_dim, T, g).to(dev)
        bs = batch(g)
        n_batches = math.ceil(len(Y_tr) / bs)
        opt, state = optimiser(net, g, n_batches)
        gen = torch.Generator().manual_seed(seed)
        stop = Stopper(patience)
        for epoch in range(1, max_epochs + 1):
            net.train()
            for idx in torch.randperm(len(Y_tr), generator=gen).split(bs):
                idx = idx.to(dev)
                opt.zero_grad()
                loss(net(S_tr[idx], C_tr[idx]), Y_tr[idx]).backward()
                if clip:
                    nn.utils.clip_grad_norm_(net.parameters(), max_norm=clip)
                opt.step()
            if epoch_end is not None:
                epoch_end(opt, state, epoch)
            logits = logits_in_batches(net, S_va, C_va, eval_batch)
            pred = logits.argmax(1).numpy()
            score = macro_f1(yva, pred)
            trace.append(dict(_plain(g), grid_index=gi, epoch=epoch, validation_macro_f1=score,
                              lr=float(opt.param_groups[0]["lr"])))
            if best is None or score > best[0]:
                best = (score, gi, epoch, _state(net, keep), pred, torch.softmax(logits, 1).numpy())
            if stop.update(score):
                break
    g = grid[best[1]]
    model = dict(norm, kind=kind, state_dict=best[3], config=_plain(g), T=T, channels=channels, static_dim=static_dim)
    selected = dict(_plain(g), grid_index=best[1], epoch=best[2], validation_macro_f1=best[0], max_epochs=max_epochs,
                    patience=patience, **(describe or {}))
    return {"trace": trace, "selected": selected, "model": model, "val_pred": best[4], "val_proba": best[5]}


def _plain(g):
    return {k: (list(v) if isinstance(v, (list, tuple)) else v) for k, v in g.items()}


# ---------------------------------------------------------------- X7-GR (GRNet)

class TimeSharedDropout(nn.Module):
    """Keras LSTM(dropout=p): one Bernoulli mask per sample and feature, shared by all time steps."""

    def __init__(self, p):
        super().__init__()
        self.p = p

    def forward(self, x):
        if not self.training or self.p == 0:
            return x
        mask = x.new_empty(x.shape[0], 1, x.shape[2]).bernoulli_(1 - self.p) / (1 - self.p)
        return x * mask


class WordAttention(nn.Module):
    """Official AttentionWeights + ContextVector: e_t = tanh(h_t . w + b_t), a = exp(e) / (sum exp(e) + eps), c = sum a_t h_t."""

    def __init__(self, hidden, T):
        super().__init__()
        limit = math.sqrt(6.0 / (hidden + 1))  # Keras glorot_uniform for a (hidden, 1) kernel
        self.w = nn.Parameter(torch.empty(hidden).uniform_(-limit, limit))
        self.b = nn.Parameter(torch.zeros(T))

    def weights(self, h):
        e = torch.tanh(h @ self.w + self.b)
        a = torch.exp(e)
        return a / (a.sum(1, keepdim=True) + GR_ATT_EPS)

    def forward(self, h):
        return (self.weights(h).unsqueeze(-1) * h).sum(1)


class GRNet(nn.Module):
    def __init__(self, channels, static_dim, T, E, H, dropout):
        super().__init__()
        self.in_proj = nn.Linear(channels, E)
        self.drop = TimeSharedDropout(dropout)
        self.lstm = nn.LSTM(E, H, batch_first=True)
        for name, p in self.lstm.named_parameters():
            if name.startswith("weight_ih"):
                for k in range(4):
                    nn.init.xavier_uniform_(p.data[k * H:(k + 1) * H])
            elif name.startswith("weight_hh"):
                for k in range(4):
                    nn.init.orthogonal_(p.data[k * H:(k + 1) * H])
            else:
                nn.init.zeros_(p)
        with torch.no_grad():                       # unit forget bias (PyTorch gate order i, f, g, o)
            self.lstm.bias_ih_l0[H:2 * H] = 1.0
        self.att = WordAttention(H, T)
        self.head = TerrainHead(H, static_dim)
        nn.init.xavier_uniform_(self.head.out.weight)
        nn.init.zeros_(self.head.out.bias)

    def forward(self, seq, static):
        h, _ = self.lstm(self.drop(self.in_proj(seq)))
        return self.head(self.att(h), static)


def gr_net(channels, static_dim, T, g):
    return GRNet(channels, static_dim, T, g["E"], g["H"], g["dropout"])


def gr_loss(logits, y):
    return F.binary_cross_entropy_with_logits(logits, F.one_hot(y, N_CLASSES).float())


def fit_gr(seq_tr, st_tr, ytr, seq_va, st_va, yva, seed, grid=GR_GRID, max_epochs=GR_MAX_EPOCHS, patience=GR_PATIENCE,
           device="cpu"):
    opt = lambda net, g, n: (torch.optim.Adam(net.parameters(), lr=GR_LR, betas=GR_BETAS, eps=GR_EPS), None)  # noqa: E731
    return fit_neural("X7-GR", grid, gr_net, opt, seq_tr, st_tr, ytr, seq_va, st_va, yva, seed,
                      batch=lambda g: GR_BATCH, max_epochs=max_epochs, patience=patience, loss=gr_loss, device=device,
                      describe={"batch": GR_BATCH, "optimizer": "Adam(lr 1e-3, betas (0.9, 0.99), eps 1e-7)",
                                "loss": "BCE on one-hot, six sigmoid outputs"})


# ---------------------------------------------------------------- X7-GM (GRAML)

class GMNet(nn.Module):
    """One LSTM shared by both Siamese branches; the embedding is the last hidden state (gr_libs LstmObservations)."""

    def __init__(self, in_dim, hidden):
        super().__init__()
        self.lstm = nn.LSTM(in_dim, hidden, batch_first=True)
        for name, p in self.lstm.named_parameters():
            (nn.init.xavier_uniform_ if "weight" in name else nn.init.zeros_)(p)

    def embed(self, x):
        _, (h, _) = self.lstm(x)
        return h[-1]

    def forward(self, x1, x2):
        return similarity(self.embed(x1), self.embed(x2))


def gm_net(in_dim, hidden):
    return GMNet(in_dim, hidden)


def similarity(v1, v2):
    return torch.exp(-torch.abs(v1 - v2).sum(-1))


def gm_inputs(seq, static):
    """Each step's input is [x_t, static] (deviation D0 for GRAML)."""
    T = seq.shape[1]
    return np.concatenate([seq, np.repeat(static[:, None, :], T, axis=1)], axis=2).astype(np.float32)


def make_pairs(y, seed, n_pairs=GM_PAIRS):
    """Even k: two different samples of one uniformly drawn class; odd k: one sample each of two different classes."""
    rng = np.random.default_rng(seed)
    by_class = [np.flatnonzero(y == c) for c in range(N_CLASSES)]
    first, second, same = np.empty(n_pairs, np.int64), np.empty(n_pairs, np.int64), np.empty(n_pairs, np.float32)
    for k in range(n_pairs):
        if k % 2 == 0:
            c = int(rng.integers(N_CLASSES))
            i, j = rng.choice(by_class[c], 2, replace=False)
            same[k] = 1.0
        else:
            c1, c2 = rng.choice(N_CLASSES, 2, replace=False)
            i, j = rng.choice(by_class[c1]), rng.choice(by_class[c2])
            same[k] = 0.0
        first[k], second[k] = i, j
    return first, second, same


def library(y, seed, size=max(GM_LIBRARY)):
    """(6, size) training-row indices: per class (in class order) drawn without replacement with default_rng(seed + 1);
    the s = 5 library is the first five of each row."""
    rng = np.random.default_rng(seed + 1)
    return np.stack([rng.choice(np.flatnonzero(y == c), size, replace=False) for c in range(N_CLASSES)])


def recognise(net, query, lib_inputs, s, batch=EVAL_BATCH):
    """Class scores = mean similarity to the first s library traces of each class (paper eq. 3); (n, 6) scores."""
    net.eval()
    with torch.no_grad():
        L = lib_inputs.shape[1]
        v_lib = net.embed(lib_inputs.reshape(-1, *lib_inputs.shape[2:]))           # (6 * L, h)
        out = []
        for i in range(0, len(query), batch):
            v = net.embed(query[i:i + batch])
            sim = torch.exp(-torch.cdist(v, v_lib, p=1)).reshape(len(v), N_CLASSES, L)
            out.append(sim[:, :, :s].mean(-1).cpu())
    return torch.cat(out)


def fit_gm(seq_tr, st_tr, ytr, seq_va, st_va, yva, seed, hidden=GM_HIDDEN, libraries=GM_LIBRARY, n_pairs=GM_PAIRS,
           max_epochs=GM_MAX_EPOCHS, patience=GM_PATIENCE, device="cpu"):
    (s_tr, s_va), (c_tr, c_va), norm = standardise_inputs(seq_tr, st_tr, (seq_va,), (st_va,))
    X_tr = torch.tensor(gm_inputs(s_tr, c_tr), device=device)
    X_va = torch.tensor(gm_inputs(s_va, c_va), device=device)
    first, second, same = make_pairs(np.asarray(ytr), seed, n_pairs)
    lib_idx = library(np.asarray(ytr), seed, max(libraries))
    lib_inputs = X_tr[torch.tensor(lib_idx.reshape(-1))].reshape(N_CLASSES, lib_idx.shape[1], *X_tr.shape[1:])
    P1, P2, Y = torch.tensor(first), torch.tensor(second), torch.tensor(same, device=device)
    trace, best = [], None
    for gi, h in enumerate(hidden):
        _seed(seed, device)
        net = gm_net(X_tr.shape[2], h).to(device)
        opt = torch.optim.Adadelta(net.parameters(), **GM_ADADELTA)
        gen = torch.Generator().manual_seed(seed)
        stop = Stopper(patience)
        for epoch in range(1, max_epochs + 1):
            net.train()
            for idx in torch.randperm(n_pairs, generator=gen).split(GM_BATCH):
                opt.zero_grad()
                F.binary_cross_entropy(net(X_tr[P1[idx]], X_tr[P2[idx]]), Y[idx]).backward()
                opt.step()
            epoch_best = -1.0
            for s in libraries:
                scores = recognise(net, X_va, lib_inputs, s)
                pred = scores.argmax(1).numpy()          # torch argmax returns the first maximum: ties -> lower class
                score = macro_f1(yva, pred)
                epoch_best = max(epoch_best, score)
                trace.append({"hidden": h, "library": s, "grid_index": gi, "epoch": epoch, "validation_macro_f1": score})
                if best is None or score > best[0]:
                    proba = (scores / scores.sum(1, keepdim=True)).numpy()
                    best = (score, gi, epoch, s, _state(net), pred, proba)
            if stop.update(epoch_best):
                break
    score, gi, epoch, s, state, pred, proba = best
    model = dict(norm, kind="X7-GM", state_dict=state, config={"hidden": hidden[gi], "library": s},
                 library_index=lib_idx[:, :s].tolist(), library_inputs=lib_inputs[:, :s].cpu().clone(),
                 T=int(seq_tr.shape[1]), channels=int(seq_tr.shape[2]), static_dim=int(st_tr.shape[1]))
    selected = {"hidden": hidden[gi], "library": s, "grid_index": gi, "epoch": epoch, "validation_macro_f1": score,
                "max_epochs": max_epochs, "patience": patience, "pairs": n_pairs, "batch": GM_BATCH,
                "optimizer": "Adadelta(lr 1.0, rho 0.9, eps 1e-6, weight_decay 0.1)"}
    return {"trace": trace, "selected": selected, "model": model, "val_pred": pred, "val_proba": proba}


def gm_predict(model, seq, static, device="cpu"):
    s, c = apply_norm(model, seq, static)
    net = gm_net(model["channels"] + model["static_dim"], model["config"]["hidden"])
    net.load_state_dict(model["state_dict"])
    net.to(device)
    X = torch.tensor(gm_inputs(s, c), device=device)
    lib = model["library_inputs"].to(device)
    return recognise(net, X, lib, model["config"]["library"]).argmax(1).numpy()


# ---------------------------------------------------------------- X7-TN (TimesNet)

def tn_configs(channels, T, g):
    return SimpleNamespace(task_name="classification", seq_len=T, label_len=0, pred_len=0, enc_in=channels,
                           c_out=channels, num_class=N_CLASSES, embed="timeF", freq="h", dropout=TN_DROPOUT,
                           num_kernels=TN_NUM_KERNELS, e_layers=g["e_layers"], d_model=g["d_model"], d_ff=g["d_ff"],
                           top_k=g["top_k"])


class TNNet(nn.Module):
    """Vendored TimesNet up to its classification layer (official classification(): embedding, TimesBlocks with LayerNorm,
    GELU, dropout, flatten; the all-ones padding mask is a no-op and is left out), then the terrain head."""

    def __init__(self, channels, static_dim, T, g):
        super().__init__()
        self.core = VL.timesnet().Model(tn_configs(channels, T, g))
        self.core.projection = nn.Identity()          # the official output layer is replaced by the terrain head (D0)
        self.head = TerrainHead(T * g["d_model"], static_dim)

    def features(self, seq):
        c = self.core
        enc = c.enc_embedding(seq, None)
        for i in range(c.layer):
            enc = c.layer_norm(c.model[i](enc))
        out = c.dropout(c.act(enc))
        return out.reshape(out.shape[0], -1)

    def forward(self, seq, static):
        return self.head(self.features(seq), static)


def tn_net(channels, static_dim, T, g):
    return TNNet(channels, static_dim, T, g)


def fit_tn(seq_tr, st_tr, ytr, seq_va, st_va, yva, seed, grid=TN_GRID, max_epochs=TN_MAX_EPOCHS, patience=TN_PATIENCE,
           device="cpu"):
    opt = lambda net, g, n: (torch.optim.RAdam(net.parameters(), lr=TN_LR), None)  # noqa: E731
    return fit_neural("X7-TN", grid, tn_net, opt, seq_tr, st_tr, ytr, seq_va, st_va, yva, seed,
                      batch=lambda g: TN_BATCH, max_epochs=max_epochs, patience=patience, loss=F.cross_entropy,
                      clip=TN_CLIP, eval_batch=TN_EVAL_BATCH, device=device,
                      describe={"batch": TN_BATCH, "optimizer": "RAdam(lr 1e-3)", "clip": TN_CLIP,
                                "eval_batch": TN_EVAL_BATCH})


# ---------------------------------------------------------------- X7-MT (ModernTCN)

def mt_configs(channels, T, g):
    keys = ("patch_size", "patch_stride", "num_blocks", "large_size", "small_size", "dims", "ffn_ratio", "dropout",
            "class_dropout")
    return SimpleNamespace(task_name="classification", enc_in=channels, seq_len=T, num_class=N_CLASSES,
                           **{k: (list(g[k]) if isinstance(g[k], (list, tuple)) else g[k]) for k in keys}, **MT_FIXED)


class MTNet(nn.Module):
    """Vendored ModernTCN up to its classification layer (official classification(): forward_feature, GELU, class
    dropout, flatten), then the terrain head."""

    def __init__(self, channels, static_dim, T, g):
        super().__init__()
        self.core = VL.moderntcn().Model(mt_configs(channels, T, g))
        m = self.core.model
        feat_dim = m.head_class.in_features
        m.head_class = nn.Identity()                  # replaced by the terrain head (D0)
        self.head = TerrainHead(feat_dim, static_dim)

    def features(self, seq):
        m = self.core.model
        x = m.forward_feature(seq.permute(0, 2, 1), te=None)
        x = m.class_dropout(m.act_class(x))
        return x.reshape(x.shape[0], -1)

    def forward(self, seq, static):
        return self.head(self.features(seq), static)


def mt_net(channels, static_dim, T, g):
    return MTNet(channels, static_dim, T, g)


def mt_optimiser(net, g, n_batches, epochs=MT_MAX_EPOCHS):
    """Official: Adam; OneCycleLR is created (which sets the learning rate to lr / 25) but never stepped."""
    opt = torch.optim.Adam(net.parameters(), lr=g["lr"])
    sched = torch.optim.lr_scheduler.OneCycleLR(optimizer=opt, steps_per_epoch=n_batches, pct_start=MT_PCT_START,
                                                epochs=epochs, max_lr=g["lr"])
    return opt, {"lr": g["lr"], "scheduler": sched}


def mt_epoch_end(opt, state, epoch):
    """Official adjust_learning_rate with lradj = type1, called after every fifth epoch: lr = lr0 * 0.5 ** (epoch - 1)."""
    if epoch % MT_ADJUST_EVERY == 0:
        for group in opt.param_groups:
            group["lr"] = state["lr"] * (0.5 ** (epoch - 1))


def fit_mt(seq_tr, st_tr, ytr, seq_va, st_va, yva, seed, grid=MT_GRID, max_epochs=MT_MAX_EPOCHS, patience=MT_PATIENCE,
           device="cpu"):
    opt = lambda net, g, n: mt_optimiser(net, g, n)  # noqa: E731  (OneCycleLR always built for 100 epochs, as official)
    return fit_neural("X7-MT", grid, mt_net, opt, seq_tr, st_tr, ytr, seq_va, st_va, yva, seed,
                      batch=lambda g: g["batch"], max_epochs=max_epochs, patience=patience, loss=F.cross_entropy,
                      clip=MT_CLIP, epoch_end=mt_epoch_end, device=device,
                      describe={"optimizer": "Adam; OneCycleLR created, not stepped; lr0 * 0.5 ** (e - 1) after every fifth epoch",
                                "clip": MT_CLIP})


# ---------------------------------------------------------------- X7-OF (GPT4TS)

def sinusoid(length, d_model):
    """Official PositionalEmbedding (sin on even, cos on odd dimensions)."""
    pe = torch.zeros(length, d_model)
    position = torch.arange(0, length).float().unsqueeze(1)
    div_term = (torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model)).exp()
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe


def patchify(seq, patch, stride):
    """(n, T, C) -> (n, N, patch * C): replicate-pad stride steps on the right, unfold, 'b m n p -> b n (p m)'."""
    x = F.pad(seq.permute(0, 2, 1), (0, stride), mode="replicate")           # == nn.ReplicationPad1d((0, stride))
    x = x.unfold(-1, patch, stride)                                         # (n, C, N, patch)
    n, C, N, P = x.shape
    return x.permute(0, 2, 3, 1).reshape(n, N, P * C)


def n_patches(T, patch, stride):
    return (T - patch) // stride + 2


def check_gpt2_files(directory=GPT2_DIR):
    import hashlib
    problems = []
    for name, want in (("model.safetensors", GPT2_SAFETENSORS_SHA256), ("config.json", GPT2_CONFIG_SHA256)):
        p = Path(directory) / name
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != want:
            problems.append("GPT-2 file %s missing or SHA differs" % p)
    return problems


def trainable(name):
    """Official: GPT-2 parameters whose names contain 'ln' or 'wpe' are trained; every other GPT-2 parameter is frozen."""
    return not name.startswith("gpt2.") or "ln" in name or "wpe" in name


class OFNet(nn.Module):
    def __init__(self, channels, static_dim, T, patch, stride, gpt2_dir=GPT2_DIR):
        super().__init__()
        from transformers.models.gpt2.modeling_gpt2 import GPT2Model
        self.patch, self.stride, self.N = patch, stride, n_patches(T, patch, stride)
        self.token = nn.Conv1d(patch * channels, OF_D, kernel_size=3, padding=1, padding_mode="circular", bias=False)
        nn.init.kaiming_normal_(self.token.weight, mode="fan_in", nonlinearity="leaky_relu")
        self.register_buffer("pe", sinusoid(self.N, OF_D), persistent=False)
        self.drop = nn.Dropout(OF_DROPOUT)
        self.gpt2 = GPT2Model.from_pretrained(str(gpt2_dir), attn_implementation="eager", torch_dtype=torch.float32)
        self.gpt2.h = self.gpt2.h[:OF_LAYERS]
        for name, p in self.named_parameters():
            p.requires_grad = trainable(name)
        self.ln_proj = nn.LayerNorm(OF_D * self.N)
        self.head = TerrainHead(OF_D * self.N, static_dim)

    def forward(self, seq, static):
        x = patchify(seq, self.patch, self.stride)
        x = self.drop(self.token(x.permute(0, 2, 1)).transpose(1, 2) + self.pe[:x.shape[1]].unsqueeze(0))
        h = self.gpt2(inputs_embeds=x).last_hidden_state
        h = self.ln_proj(F.gelu(h).reshape(h.shape[0], -1))
        return self.head(h, static)


def of_net(channels, static_dim, T, g):
    return OFNet(channels, static_dim, T, g["patch"], g["stride"])


def of_keep(net):
    names = {n for n, p in net.named_parameters() if p.requires_grad}
    return lambda k: k in names or not k.startswith("gpt2.")


def fit_of(seq_tr, st_tr, ytr, seq_va, st_va, yva, seed, grid=OF_GRID, epochs=OF_EPOCHS, device="cpu"):
    holder = {}

    def opt(net, g, n):
        holder["keep"] = of_keep(net)
        return torch.optim.RAdam([p for p in net.parameters() if p.requires_grad], lr=g["lr"]), None

    keep = lambda k: holder["keep"](k)  # noqa: E731
    return fit_neural("X7-OF", grid, of_net, opt, seq_tr, st_tr, ytr, seq_va, st_va, yva, seed,
                      batch=lambda g: OF_BATCH, max_epochs=epochs, patience=None, loss=F.cross_entropy, device=device,
                      keep=keep, describe={"batch": OF_BATCH, "optimizer": "RAdam (trainable parameters only)",
                                           "gpt2_layers": OF_LAYERS, "gpt2_safetensors_sha256": GPT2_SAFETENSORS_SHA256})


# ---------------------------------------------------------------- rebuild for inference

def build(model):
    kind, g = model["kind"], model["config"]
    C, S, T = model["channels"], model["static_dim"], model["T"]
    if kind == "X7-GR":
        net = gr_net(C, S, T, g)
    elif kind == "X7-TN":
        net = tn_net(C, S, T, g)
    elif kind == "X7-MT":
        net = mt_net(C, S, T, g)
    elif kind == "X7-OF":
        net = of_net(C, S, T, g)
        missing, unexpected = net.load_state_dict(model["state_dict"], strict=False)
        frozen = {n for n, p in net.named_parameters() if not p.requires_grad}
        buffers = {n for n, _ in net.named_buffers()}
        if unexpected or not set(missing) <= (frozen | buffers):
            raise ValueError("X7-OF state does not match the network: missing %s unexpected %s" % (missing[:3], unexpected[:3]))
        net.eval()
        return net
    else:
        raise ValueError("not a neural X7 model: %r" % kind)
    net.load_state_dict(model["state_dict"])
    net.eval()
    return net
