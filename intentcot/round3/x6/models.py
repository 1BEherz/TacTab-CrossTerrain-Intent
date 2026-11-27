"""X6 estimators and validation-only selection (supplement_v1_addendum8 section 2; runs/round3/X6/implementation_note.md
sections 2-3).

X6-ID: the recognition network of IDERDL (Cao, Xing, Li, Lin, Sci. Rep. 15:13894, 2025) - a per-channel temporal branch of
two TemporalNet modules (four parallel causal dilated convolutions, S = tanh(F) + sigmoid(F)), a Conv1d readout to one node
vector per input channel, a cosine-threshold adjacency and one multi-head graph-attention layer.
X6-TG: TF-GRU (Ma, Han, Zhang, Ping, Sensors 26:5378, 2026) - a GRU with a Mish candidate state, orthogonal gate weights,
threat-adaptive input gating and output fusion, and an entropy term in the loss; the threat inputs are the five red-blue
relation channels of the registration (deviation D5).
Both add the A4 terrain branch (Linear -> 32, ReLU) before the output layer (deviation D0).

Training only: nothing here loads saved weights (a unit test parses this module). Inputs are the A4 GRU encoding
standardised exactly as A4. Selection: strictly greater validation macro-F1 replaces the current best, so ties keep the
earlier grid point, then the earlier epoch / evaluation point.
"""
from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from intentcot.round3.features import CHANNELS
from intentcot.round3.small import models as M
from intentcot.round3.x5 import models as X5

macro_f1 = M.macro_f1
standardise_inputs = X5.standardise_inputs
STATIC_OUT = 32

# X6-ID: grid in tie order (kernel outer, learning rate inner) and fixed structure
ID_KERNELS = (2, 4, 6)
ID_LR = (1e-3, 1e-4)
ID_GRID = tuple({"kernel": k, "lr": lr} for k in ID_KERNELS for lr in ID_LR)
ID_DILATIONS = (1, 2, 4, 8)
ID_BRANCH_FILTERS, ID_NODE_DIM, ID_HEADS, ID_HEAD_DIM, ID_THRESHOLD = 8, 16, 4, 8, 0.5
ID_BATCH, ID_MAX_EPOCHS, ID_PATIENCE, ID_DROPOUT = 256, 200, 10, 0.1

# X6-TG
TG_GRID = tuple({"hidden": h} for h in (32, 64, 128))
TG_LR, TG_BATCH, TG_EPOCHS, TG_EVAL_EVERY, TG_ALPHA, TG_T0, TG_ETA_MIN = 1e-3, 32, 200, 5, 0.1, 10, 1e-5
THREAT_CHANNELS = ("fwd", "dh_blue", "dist_blue", "d_dist_blue", "speed")
THREAT_IDX = tuple(CHANNELS.index(c) for c in THREAT_CHANNELS)


def _tensors(s_tr, s_va, c_tr, c_va, ytr):
    t = lambda a: torch.tensor(a, dtype=torch.float32)  # noqa: E731
    return t(s_tr), t(s_va), t(c_tr), t(c_va), torch.tensor(ytr, dtype=torch.long)


# ---------------------------------------------------------------- X6-ID

class TemporalModule(nn.Module):
    """Four parallel causal dilated Conv1d branches (same kernel, dilations 1, 2, 4, 8), concatenated; tanh(F) + sigmoid(F)."""

    def __init__(self, in_channels, kernel):
        super().__init__()
        self.kernel = kernel
        self.branches = nn.ModuleList(nn.Conv1d(in_channels, ID_BRANCH_FILTERS, kernel_size=kernel, dilation=d)
                                      for d in ID_DILATIONS)

    def forward(self, x):
        f = torch.cat([b(F.pad(x, ((self.kernel - 1) * b.dilation[0], 0))) for b in self.branches], dim=1)
        return torch.tanh(f) + torch.sigmoid(f)


def temporal_module(in_channels, kernel):
    return TemporalModule(in_channels, kernel)


def adjacency(H, threshold=ID_THRESHOLD):
    """(n, C, d) node vectors -> (n, C, C) bool: cosine similarity of L2-normalised vectors > threshold, plus self-loops."""
    with torch.no_grad():
        Hn = H / H.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        A = (Hn @ Hn.transpose(1, 2)) > threshold
        eye = torch.eye(H.shape[1], dtype=torch.bool, device=H.device).unsqueeze(0)
        return A | eye


class GAT(nn.Module):
    """One graph-attention layer (Velickovic et al.): K heads, LeakyReLU(0.2) scores masked by A, ELU per head, concatenated."""

    def __init__(self, in_dim, heads, head_dim):
        super().__init__()
        self.W = nn.ModuleList(nn.Linear(in_dim, head_dim, bias=False) for _ in range(heads))
        self.a = nn.Parameter(torch.empty(heads, 2 * head_dim))
        nn.init.xavier_uniform_(self.a, gain=1.414)
        self.head_dim = head_dim

    def forward(self, h, A):
        outs = []
        for k, W in enumerate(self.W):
            Wh = W(h)                                                     # (n, C, d)
            a1, a2 = self.a[k, :self.head_dim], self.a[k, self.head_dim:]
            e = F.leaky_relu((Wh @ a1).unsqueeze(2) + (Wh @ a2).unsqueeze(1), 0.2)   # e_ij, (n, C, C)
            alpha = torch.softmax(e.masked_fill(~A, float("-inf")), dim=2)
            outs.append(F.elu(alpha @ Wh))
        return torch.cat(outs, dim=2)


class IDNet(nn.Module):
    def __init__(self, channels, static_dim, T, kernel):
        super().__init__()
        self.t1 = TemporalModule(1, kernel)
        self.t2 = TemporalModule(len(ID_DILATIONS) * ID_BRANCH_FILTERS, kernel)
        self.fuse = nn.Conv1d(len(ID_DILATIONS) * ID_BRANCH_FILTERS, ID_NODE_DIM, kernel_size=T)
        self.gat = GAT(ID_NODE_DIM, ID_HEADS, ID_HEAD_DIM)
        self.static = nn.Linear(static_dim, STATIC_OUT)
        self.drop = nn.Dropout(ID_DROPOUT)
        self.out = nn.Linear(ID_HEADS * ID_HEAD_DIM * channels + STATIC_OUT, 6)

    def forward(self, seq, static):
        n, T, C = seq.shape
        x = seq.permute(0, 2, 1).reshape(n * C, 1, T)                    # each channel is one series (one node)
        h = self.fuse(self.t2(self.t1(x))).reshape(n, C, ID_NODE_DIM)
        g = self.gat(h, adjacency(h)).reshape(n, -1)
        return self.out(self.drop(torch.cat([g, torch.relu(self.static(static))], dim=1)))


def id_net(channels, static_dim, T, kernel):
    return IDNet(channels, static_dim, T, kernel)


def fit_id(seq_tr, st_tr, ytr, seq_va, st_va, yva, seed, max_epochs=ID_MAX_EPOCHS, patience=ID_PATIENCE, grid=ID_GRID):
    (s_tr, s_va), (c_tr, c_va), norm = standardise_inputs(seq_tr, st_tr, (seq_va,), (st_va,))
    s_tr, s_va, c_tr, c_va, y_tr = _tensors(s_tr, s_va, c_tr, c_va, ytr)
    T, channels, static_dim = seq_tr.shape[1], seq_tr.shape[2], st_tr.shape[1]
    trace, best = [], None
    for gi, g in enumerate(grid):
        torch.manual_seed(seed)
        net = id_net(channels, static_dim, T, g["kernel"])
        opt = torch.optim.Adam(net.parameters(), lr=g["lr"])
        gen = torch.Generator().manual_seed(seed)
        stale, local = 0, -1.0
        for epoch in range(1, max_epochs + 1):
            net.train()
            for idx in torch.randperm(len(y_tr), generator=gen).split(ID_BATCH):
                opt.zero_grad()
                F.cross_entropy(net(s_tr[idx], c_tr[idx]), y_tr[idx]).backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                logits = net(s_va, c_va)
            pred = logits.argmax(1).numpy()
            score = macro_f1(yva, pred)
            trace.append(dict(g, grid_index=gi, epoch=epoch, validation_macro_f1=score))
            if best is None or score > best[0]:
                best = (score, gi, epoch, copy.deepcopy(net.state_dict()), pred, torch.softmax(logits, 1).numpy())
            if score > local:
                local, stale = score, 0
            else:
                stale += 1
                if stale >= patience:
                    break
    g = grid[best[1]]
    model = dict(norm, kind="X6-ID", state_dict=best[3], kernel=g["kernel"], T=int(T), channels=int(channels),
                 static_dim=int(static_dim))
    selected = dict(g, grid_index=best[1], epoch=best[2], validation_macro_f1=best[0], max_epochs=max_epochs,
                    patience=patience, batch=ID_BATCH, optimizer="Adam (default betas, no weight decay)")
    return {"trace": trace, "selected": selected, "model": model, "val_pred": best[4], "val_proba": best[5]}


# ---------------------------------------------------------------- X6-TG

class TGNet(nn.Module):
    def __init__(self, channels, static_dim, T, hidden):
        super().__init__()
        self.hidden, self.T = hidden, T
        self.W_r = nn.Linear(hidden + channels, hidden)
        self.W_z = nn.Linear(hidden + channels, hidden)
        self.W_h = nn.Linear(hidden + channels, hidden)
        nn.init.orthogonal_(self.W_r.weight)
        nn.init.orthogonal_(self.W_z.weight)
        nn.init.normal_(self.W_h.weight, mean=0.0, std=(1.0 / (hidden + channels)) ** 0.5)  # delta = 1 (unit variance)
        for W in (self.W_r, self.W_z, self.W_h):
            nn.init.zeros_(W.bias)
        self.in_gate = nn.Linear(len(THREAT_IDX), channels)
        self.threat = nn.Linear(len(THREAT_IDX), hidden)
        self.fuse_gate = nn.Linear(hidden, hidden)
        self.static = nn.Linear(static_dim, STATIC_OUT)
        self.out = nn.Linear(hidden + STATIC_OUT, 6)

    def threat_inputs(self, seq):
        return seq[:, :, list(THREAT_IDX)]

    def forward(self, seq, static):
        z = self.threat_inputs(seq)
        x = seq * torch.sigmoid(self.in_gate(z))                           # threat-adaptive input gating
        h = seq.new_zeros(seq.shape[0], self.hidden)
        for t in range(seq.shape[1]):
            u = torch.cat([h, x[:, t]], dim=1)
            r = torch.sigmoid(self.W_r(u))
            zt = torch.sigmoid(self.W_z(u))
            cand = F.mish(self.W_h(torch.cat([r * h, x[:, t]], dim=1)))
            h = (1 - zt) * h + zt * cand
        w = torch.relu(self.threat(z[:, -1]))
        g = torch.sigmoid(self.fuse_gate(w))
        fused = g * h + (1 - g) * w
        return self.out(torch.cat([fused, torch.relu(self.static(static))], dim=1))


def tg_net(channels, static_dim, T, hidden):
    return TGNet(channels, static_dim, T, hidden)


def tg_loss(logits, y, alpha=TG_ALPHA):
    """Cross-entropy + alpha * mean(sum_c p log p) (Algorithm 1, line 15)."""
    logp = F.log_softmax(logits, dim=1)
    return F.cross_entropy(logits, y) + alpha * (logp.exp() * logp).sum(1).mean()


def tg_optimizer(params, lr=TG_LR):
    opt = torch.optim.SGD(params, lr=lr, momentum=0, weight_decay=0)
    return opt, torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=TG_T0, eta_min=TG_ETA_MIN)


def fit_tg(seq_tr, st_tr, ytr, seq_va, st_va, yva, seed, epochs=TG_EPOCHS, eval_every=TG_EVAL_EVERY, grid=TG_GRID, lr=TG_LR):
    (s_tr, s_va), (c_tr, c_va), norm = standardise_inputs(seq_tr, st_tr, (seq_va,), (st_va,))
    s_tr, s_va, c_tr, c_va, y_tr = _tensors(s_tr, s_va, c_tr, c_va, ytr)
    T, channels, static_dim = seq_tr.shape[1], seq_tr.shape[2], st_tr.shape[1]
    trace, best = [], None
    for gi, g in enumerate(grid):
        torch.manual_seed(seed)
        net = tg_net(channels, static_dim, T, g["hidden"])
        opt, sched = tg_optimizer(net.parameters(), lr)
        gen = torch.Generator().manual_seed(seed)
        for epoch in range(1, epochs + 1):
            net.train()
            for idx in torch.randperm(len(y_tr), generator=gen).split(TG_BATCH):
                opt.zero_grad()
                tg_loss(net(s_tr[idx], c_tr[idx]), y_tr[idx]).backward()
                opt.step()
            sched.step()
            if epoch % eval_every:
                continue
            net.eval()
            with torch.no_grad():
                logits = net(s_va, c_va)
            pred = logits.argmax(1).numpy()
            score = macro_f1(yva, pred)
            trace.append(dict(g, grid_index=gi, epoch=epoch, validation_macro_f1=score))
            if best is None or score > best[0]:
                best = (score, gi, epoch, copy.deepcopy(net.state_dict()), pred, torch.softmax(logits, 1).numpy())
    g = grid[best[1]]
    model = dict(norm, kind="X6-TG", state_dict=best[3], hidden=g["hidden"], T=int(T), channels=int(channels),
                 static_dim=int(static_dim))
    selected = dict(g, grid_index=best[1], epoch=best[2], validation_macro_f1=best[0], epochs=epochs, eval_every=eval_every,
                    batch=TG_BATCH, lr=lr, alpha=TG_ALPHA,
                    optimizer="SGD (momentum 0, no weight decay), CosineAnnealingWarmRestarts(T_0=10, eta_min=1e-5) per epoch")
    return {"trace": trace, "selected": selected, "model": model, "val_pred": best[4], "val_proba": best[5]}

