#!/usr/bin/env python3
"""Huawei Tech Arena 2026 - v15 neural choice model (rewritten from v14), causal features, LGB blend.

    pip install numpy pandas scipy scikit-learn lightgbm torch
    (huawei_v10.py must be in the same folder: its parser / click log / causal SVD tables are reused)
    python huawei_nn_v15.py --train train.csv --evaluation evaluation.csv --out submission_nn_v15.csv

WHAT CHANGED vs v14 (and why)
  1. EVENT-LEVEL SIGNAL.  Global AUC mixes "which of the 10 is clicked" with "does this event get a click at all".
     v14's no-click slot only saw the user's mean taste and the time of day.  v15 feeds it exact, causal user
     statistics: number of previous events, how many of them got a click (the user's click propensity), time since
     the previous event / last click, clicks and events in the last 24 h, history length.
  2. CANDIDATE SIDE-FEATURES.  Causal item click-through rate and impressions from earlier days, item popularity
     (all / last 3 days), how often THIS item was already shown to THIS user and how long ago, shown-but-not-clicked
     count, repeat-click count / recency in the full click log.  v14 only had the repeat counts.
  3. FULL CLICK LOG.  Up to 100 previous clicks (v14: 64); the simulator treats a history as a set, so older clicks
     are as informative as recent ones.
  4. SIMPLER HISTORY ENCODER.  Mean taste + one candidate-aware attention.  The recency-penalised second attention
     of v14 is optional (--recent 1): taste has no recency effect in this data.
  5. FROZEN-TABLE TASTE PATH.  The v10 conditional-logit signal (candidate x leave-self-out pooled history in the
     frozen causal SVD space, plus max / top-3 similarity) is computed INSIDE the network and feeds a direct linear
     head and the MLP, so the network no longer has to rediscover it from the noisy free item vectors.
  6. EPOCHS FROM VALIDATION.  The validation run trains up to --epochs with early stopping on the first event per user;
     the refit on all days uses the best epoch count; snapshots of the best --avg-epochs epochs are averaged.
  7. BLEND.  Weights for {v15, v14 NN, v10 LightGBM} are picked on the first half of the validation day's first
     events and confirmed on the second half (as in v14).

Validation = the last UTC day of train.csv; the networks used for the submission are refitted on all days.
Every feature of an event uses only information from before the event (tables: before its day; user statistics:
strictly earlier events; exposures: strictly earlier candidate lists).
"""
import argparse
import itertools
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F_
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    import huawei_v10 as v
except ImportError as exc:
    raise SystemExit('huawei_v10.py must be in the same folder as this script.') from exc

NCF = 14   # candidate side-features
NEF = 16   # event side-features


def _logit(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


# =========================================================================== causal side information
class UserStats:
    """Previous labelled training events of a user, strictly before a timestamp (exact, no frozen blocks)."""

    def __init__(self, Dtr):
        u = Dtr['user'].astype(np.int64)
        t = Dtr['ts'].astype(np.int64)
        o = np.lexsort((t, u))
        self.key = u[o] * (1 << 32) + t[o]
        clk = (Dtr['Y'].max(1) > 0)[o].astype(np.int64)
        self.csum = np.r_[0, np.cumsum(clk)]
        self.t = t[o]
        self.clk = clk

    def query(self, users, ts):
        base = users.astype(np.int64) * (1 << 32)
        end = np.searchsorted(self.key, base + ts, 'left')
        st = np.searchsorted(self.key, base, 'left')
        n = end - st
        nclk = self.csum[end] - self.csum[st]
        last_t = np.where(n > 0, self.t[np.maximum(end - 1, 0)], 0)
        last_clk = np.where(n > 0, self.clk[np.maximum(end - 1, 0)], 0)
        n24 = end - np.searchsorted(self.key, base + np.maximum(ts - 86400, 0), 'left')
        n24 = np.minimum(n24, n)
        return n, nclk, last_t, last_clk, n24


def item_block_stats(Dtr, bid, nb, NI):
    """Impressions / clicks per item from the labelled events of all blocks BEFORE block b (b = 0..nb)."""
    imp = np.zeros((nb + 1, NI), np.float32)
    clk = np.zeros((nb + 1, NI), np.float32)
    ci, cc = np.zeros(NI), np.zeros(NI)
    for b in range(nb + 1):
        imp[b], clk[b] = ci, cc
        if b < nb:
            m = bid == b
            C = Dtr['C'][m].reshape(-1)
            ci = ci + np.bincount(C, minlength=NI)
            cc = cc + np.bincount(C, weights=Dtr['Y'][m].reshape(-1).astype(np.float64), minlength=NI)
    return imp, clk


def make_events(D, log, L, NI, blk, tabs_pop, imp, clk, us, EI):
    E = len(D['ts'])
    XI = np.empty((E, L), np.int32)
    DL = np.empty((E, L), np.float16)
    CF = np.zeros((E, 10, NCF), np.float32)
    EF = np.zeros((E, NEF), np.float32)
    g_ctr = 0.063
    for a in range(0, E, 20_000):
        b = min(a + 20_000, E)
        u = D['user'][a:b].astype(np.int64)
        ts = D['ts'][a:b].astype(np.int64)
        C = D['C'][a:b].astype(np.int64)
        bk = blk[a:b]
        xi, xt = log.ext(u, ts, L)
        valid = xi >= 0
        hrs = np.where(valid, np.maximum(ts[:, None] - xt, 0) / 3600.0, 0.0)
        XI[a:b] = np.where(valid, xi, NI)
        DL[a:b] = np.where(valid, np.log1p(hrs) / 6.0, 0.0)
        xlen = valid.sum(1)
        # ---- candidate side features
        match = (C[:, :, None] == xi[:, None, :]) & valid[:, None, :]
        cnt = match.sum(2)
        since = np.where(cnt > 0, np.where(match, hrs[:, None, :], 1e9).min(2), 0.0)
        decay = (match * np.exp(-hrs / 24.0)[:, None, :]).sum(2)
        xn, xgap = EI.expo(u, C, ts)
        ii, cc = imp[bk[:, None], C], clk[bk[:, None], C]
        ctr = (cc + 30 * g_ctr) / (ii + 30)
        pop, pop3 = tabs_pop
        f = [np.log1p(cnt), (cnt > 0), np.log1p(since) / 6.0, decay,
             np.log1p(xn), np.log1p(np.maximum(xn - cnt, 0)), np.where(xn > 0, np.log1p(np.nan_to_num(xgap, nan=0.0)) / 6.0, 0.0),
             (xn > 0), _logit(ctr), np.log1p(ii) / 5.0, pop[bk[:, None], C] / 5.0, pop3[bk[:, None], C] / 5.0,
             np.where(xlen[:, None] > 0, cnt / np.maximum(xlen, 1)[:, None], 0.0), (pop[bk[:, None], C] == 0)]
        CF[a:b] = np.stack([np.asarray(x, np.float32) for x in f], 2)
        # ---- event side features (user propensity etc.)
        n, nclk, last_t, last_clk, n24 = us.query(u, ts)
        en, esince, e24 = EI.events(u, ts)
        hr = (ts % 86400) / 3600.0
        last_click_h = np.where(xlen > 0, hrs[:, -1], 0.0)
        c24 = ((hrs <= 24) & valid).sum(1)
        g = [np.log1p(n), (nclk + 0.63 * 3) / (n + 3), np.log1p(n - nclk), np.log1p(nclk),
             np.where(n > 0, np.log1p((ts - last_t) / 3600.0) / 6.0, 0.0), last_clk, (n == 0),
             np.log1p(en), np.where(en > 0, np.log1p(np.nan_to_num(esince, nan=0.0)) / 6.0, 0.0), np.log1p(e24),
             np.log1p(xlen) / 4.0, np.where(xlen > 0, np.log1p(last_click_h) / 6.0, 0.0), np.log1p(c24),
             np.sin(2 * np.pi * hr / 24), np.cos(2 * np.pi * hr / 24), D['dt'][a:b]]
        EF[a:b] = np.stack([np.asarray(x, np.float32) for x in g], 1)
    ctx = np.zeros((E, 4), np.float32)
    ctx[np.arange(E), D['tb'].astype(np.int64)] = 1.0
    out = dict(C=D['C'].astype(np.int32), XI=XI, DL=DL, CF=CF, EF=np.concatenate([EF, ctx], 1))
    if 'Y' in D:
        Y = D['Y']
        out['tgt'] = np.where(Y.sum(1) > 0, Y.argmax(1), 10).astype(np.int64)
    return out


class Data:
    def __init__(self, ev, blk):
        self.ev, self.blk = ev, blk.astype(np.int64)

    def batch(self, idx):
        e = self.ev
        t = lambda a, dt=None: torch.from_numpy(a[idx] if dt is None else a[idx].astype(dt))
        return (t(e['C'], np.int64), t(e['XI'], np.int64), t(e['DL'], np.float32), torch.from_numpy(self.blk[idx]),
                t(e['CF']), t(e['EF']))


# =========================================================================== model
class Net(nn.Module):
    def __init__(self, tab, NI, d, H, drop, emb_drop, recent, cmu, csd, emu, esd):
        super().__init__()
        self.NI, self.d, self.H, self.emb_drop, self.recent = NI, d, H, emb_drop, recent
        self.register_buffer('tab', tab)
        for n_, x in (('cmu', cmu), ('csd', csd), ('emu', emu), ('esd', esd)):
            self.register_buffer(n_, torch.from_numpy(x))
        self.P = nn.Linear(tab.shape[2], d, bias=False)
        self.R = nn.Embedding(NI + 1, d, padding_idx=NI)
        nn.init.normal_(self.R.weight, 0.0, 0.01)
        with torch.no_grad():
            self.R.weight[NI].zero_()
        self.item_bias = nn.Embedding(NI + 1, 1, padding_idx=NI)
        nn.init.zeros_(self.item_bias.weight)
        self.tl = nn.Linear(1, d)
        self.q, self.k, self.vv, self.u = (nn.Linear(d, d) for _ in range(4))
        self.null_k = nn.Parameter(torch.zeros(1, 1, d))
        self.null_v = nn.Parameter(torch.zeros(1, 1, d))
        if recent:
            self.rq, self.rk, self.rv = (nn.Linear(d, d) for _ in range(3))
        self.set_proj = nn.Linear(d, d)
        # frozen-table taste path = the conditional-logit model of v10 inside the network
        Dt = tab.shape[2]
        self.cl_lin = nn.Linear(Dt, 1)
        self.cl_proj = nn.Linear(Dt, d)
        ne = emu.shape[0]
        nin = (6 if recent else 5) * d + d + 4 + 4 + NCF + ne
        self.mlp = nn.Sequential(nn.Linear(nin, 256), nn.ReLU(), nn.Dropout(drop),
                                 nn.Linear(256, 128), nn.ReLU(), nn.Dropout(drop), nn.Linear(128, 1))
        self.lin = nn.Linear(NCF, 1)                     # direct linear path for the side features
        self.nullmlp = nn.Sequential(nn.Linear(d + ne + 3, 128), nn.ReLU(), nn.Dropout(drop / 2),
                                     nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))

    def vec(self, items, blk):
        r = self.R(items)
        if self.training and self.emb_drop > 0:
            r = r * (torch.rand(items.shape + (1,)) > self.emb_drop).float() / (1.0 - self.emb_drop)
        return self.P(self.tab[blk.view(-1, *([1] * (items.dim() - 1))), items]) + r

    def forward(self, C, X, DL, blk, CF, EF):
        B, d, H = C.shape[0], self.d, self.H
        CF = (CF - self.cmu) / self.csd
        EF = (EF - self.emu) / self.esd
        vc, vh = self.vec(C, blk), self.vec(X, blk)
        mask = X != self.NI
        mf = mask.unsqueeze(-1).float()
        um = (vh * mf).sum(1) / mf.sum(1).clamp(min=1.0)
        # candidate-aware attention over the click log (with a 'nothing relevant' slot)
        k = torch.cat([self.null_k.expand(B, 1, -1), self.k(vh) + self.tl(DL.unsqueeze(-1))], 1)
        vv = torch.cat([self.null_v.expand(B, 1, -1), self.vv(vh)], 1)
        m = torch.cat([torch.ones(B, 1, dtype=torch.bool), mask], 1)
        q = self.q(vc)
        dh = d // H
        att = torch.einsum('bchd,blhd->bhcl', q.view(B, 10, H, dh), k.view(B, -1, H, dh)) * dh ** -0.5
        att = att.masked_fill(~m[:, None, None, :], -1e9).softmax(-1)
        pooled = torch.einsum('bhcl,blhd->bchd', att, vv.view(B, -1, H, dh)).reshape(B, 10, d)
        uu = self.u(um)
        other = (vc.sum(1, keepdim=True) - vc) / 9.0
        cos = F_.cosine_similarity(vc, um[:, None, :], dim=-1).unsqueeze(-1)
        csim = F_.cosine_similarity(vc, other, dim=-1).unsqueeze(-1)
        nv = F_.normalize(vc, dim=-1)
        cc = nv @ nv.transpose(1, 2)
        eye = torch.eye(10, dtype=torch.bool)[None]
        ccmax = cc.masked_fill(eye, -1.0).amax(2, keepdim=True)
        scal = torch.cat([cos, csim, ccmax, (cos - cos.mean(1, keepdim=True))], -1)
        parts = [q, pooled, q * pooled, uu[:, None, :] * q, self.set_proj(other)]
        if self.recent:
            rs = torch.einsum('bcd,bld->bcl', self.rq(vc), self.rk(vh)) * d ** -0.5 - 2.5 * DL[:, None, :]
            rs = rs.masked_fill(~mask[:, None, :], -1e4)
            rw = torch.softmax(rs, -1) * mask[:, None, :].float()
            rw = rw / rw.sum(-1, keepdim=True).clamp_min(1e-6)
            parts.append(torch.bmm(rw, self.rv(vh)))
        # ---- frozen-table taste (no learned item vectors involved): candidate x pooled history, leave-self-out
        bv = blk.view(-1, 1)
        fc = self.tab[bv, C] / 8.0                                        # unit vectors (B,10,64)
        fh = self.tab[bv, X] / 8.0                                        # (B,L,64), padding rows are 0
        known = mask & (fh.abs().sum(-1) > 0)
        kf = known.unsqueeze(-1).float()
        match = (C[:, :, None] == X[:, None, :]) & known[:, None, :]
        pool = (fh * kf).sum(1, keepdim=True) - match.float().sum(2, keepdim=True) * fc
        pool = F_.normalize(pool, dim=-1)
        prods = fc * pool                                                 # (B,10,64)
        sims = torch.einsum('bcd,bld->bcl', fc, fh)
        sm = sims.masked_fill(~(known[:, None, :] & ~match), -2.0)
        top = sm.topk(min(3, sm.shape[2]), dim=2).values
        okt = (top > -2).float()
        t3 = (top * okt).sum(2) / okt.sum(2).clamp(min=1)
        mx = sm.amax(2)
        fcos = prods.sum(-1)
        fsc = torch.stack([fcos, fcos - fcos.mean(1, keepdim=True), torch.where(mx > -2, mx, torch.zeros_like(mx)), t3], -1)
        cl = self.cl_lin(prods).squeeze(-1)
        feat = torch.cat(parts + [self.cl_proj(prods), fsc, scal, CF, EF[:, None, :].expand(-1, 10, -1)], -1)
        logit = self.mlp(feat).squeeze(-1) + cl + self.lin(CF).squeeze(-1) + self.item_bias(C).squeeze(-1)
        # 'no click' slot: user taste + user propensity + how attractive the candidate set is
        lse = torch.logsumexp(logit.detach(), 1, keepdim=True)
        mx = logit.detach().amax(1, keepdim=True)
        s0 = self.nullmlp(torch.cat([uu, EF, lse, mx, cos.squeeze(-1).amax(1, keepdim=True)], -1))
        return torch.cat([logit, s0], 1)


def predict(model, data, idx, bs=2048):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(idx), bs):
            out.append(F_.softmax(model(*data.batch(idx[i:i + bs])), -1)[:, :10].numpy())
    return np.concatenate(out).reshape(-1)


def fit(data, tab, NI, tr_idx, args, seed, norms, val_idx=None, dev=None, y_val=None, epochs=None):
    epochs = epochs or args.epochs
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Net(tab, NI, args.dim, 4, args.drop, args.emb_drop, args.recent, *norms)
    emb = [model.R.weight, model.item_bias.weight]
    rest = [p for n_, p in model.named_parameters() if n_ not in ('R.weight', 'item_bias.weight')]
    opt = torch.optim.Adam([dict(params=rest, weight_decay=1e-6), dict(params=emb, weight_decay=args.emb_wd)], lr=args.lr)
    nsteps = (len(tr_idx) + args.batch - 1) // args.batch
    total = nsteps * epochs
    sv, sd = [], []
    dev_idx = np.arange(dev.ev['C'].shape[0]) if dev is not None else None
    step = 0
    for ep in range(epochs):
        perm = rng.permutation(tr_idx)
        t0, tot = time.perf_counter(), 0.0
        model.train()
        for i in range(0, len(perm), args.batch):
            lr = args.lr * 0.5 * (1 + np.cos(np.pi * min(step / total, 1.0)))     # cosine decay
            for g in opt.param_groups:
                g['lr'] = lr
            idx = np.sort(perm[i:i + args.batch])
            C, X, DL, bk, CF, EF = data.batch(idx)
            if args.hist_drop > 0:
                X = torch.where(torch.rand(X.shape) < args.hist_drop, torch.full_like(X, NI), X)
            logits = model(C, X, DL, bk, CF, EF)
            target = torch.from_numpy(data.ev['tgt'][idx])
            loss = F_.cross_entropy(logits, target)
            if args.aux_bce > 0:
                yp = (torch.arange(10)[None, :] == target[:, None]).float()
                prob = logits.softmax(1)[:, :10].clamp(1e-6, 1 - 1e-6)
                loss = loss + args.aux_bce * F_.binary_cross_entropy(prob, yp)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
            step += 1
            model.train()
        msg = f'  epoch {ep + 1}/{epochs} loss {tot / len(perm):.5f}'
        if val_idx is not None:
            pv = predict(model, data, val_idx)
            sv.append(_logit(pv).astype(np.float32))
            msg += f' | valid AUC {roc_auc_score(y_val, pv):.6f}'
        if dev is not None:
            sd.append(_logit(predict(model, dev, dev_idx)).astype(np.float32))
        print(msg + f' ({time.perf_counter() - t0:.0f}s)', flush=True)
        if val_idx is not None and args.patience and len(sv) > args.patience:
            aucs = [roc_auc_score(y_val, x) for x in sv]
            if int(np.argmax(aucs)) < len(aucs) - args.patience:
                print('  early stop', flush=True)
                break
    return sv, sd


# =========================================================================== blend
def blend(args, rowid, y_val, val_first, variants):
    for name, (vv, ee) in list(variants.items()):
        if len(vv) != len(y_val) or len(ee) != len(rowid) or not (np.isfinite(vv).all() and np.isfinite(ee).all()):
            print(f'NOTE: {name} cache does not match this data (length / values): excluded')
            del variants[name]
    first = np.asarray(val_first).reshape(-1, 10)
    cut = len(first) // 2
    fit_idx, hold_idx = first[:cut].reshape(-1), first[cut:].reshape(-1)
    names = list(variants)
    for nm in names:
        vv = variants[nm][0]
        print(f'  {nm:5s} first-event AUC: selection half {roc_auc_score(y_val[fit_idx], vv[fit_idx]):.6f} '
              f'| confirmation half {roc_auc_score(y_val[hold_idx], vv[hold_idx]):.6f}')
    # rank-normalise each model inside the validation / evaluation set (robust to calibration differences)
    from scipy.stats import rankdata
    R = {nm: (rankdata(variants[nm][0]) / len(y_val), rankdata(variants[nm][1]) / len(rowid)) for nm in names}
    n = len(names)
    wsets = [np.array((*t, 10 - sum(t)), float) / 10 for t in itertools.product(range(11), repeat=n - 1) if sum(t) <= 10]
    mix = lambda w, ix, side: sum(float(wj) * R[nm][side][ix] for wj, nm in zip(w, names))
    best = max(wsets, key=lambda w: roc_auc_score(y_val[fit_idx], mix(w, fit_idx, 0)))
    conf = roc_auc_score(y_val[hold_idx], mix(best, hold_idx, 0))
    singles = [(roc_auc_score(y_val[hold_idx], R[nm][0][hold_idx]), j) for j, nm in enumerate(names)]
    sb, sj = max(singles)
    if conf < sb + args.min_blend_gain:
        print(f'  blend {conf:.6f} does not beat the best single model ({names[sj]} {sb:.6f}): using it alone')
        best = np.eye(n)[sj]
    print('  blend weights:', dict(zip(names, np.round(best, 2))), f'confirmation AUC {max(conf, sb):.6f}')
    pred = np.clip(mix(best, np.arange(len(rowid)), 1), 0, 1)
    sub = pd.DataFrame({'rowid': rowid, 'predicted_probability': pred})
    assert not sub['rowid'].duplicated().any() and np.isfinite(pred).all()
    sub.to_csv(args.out, index=False, float_format='%.9g')
    print(f'SAVED {args.out} ({len(sub):,} rows)')


# =========================================================================== main
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--train', default='train.csv')
    p.add_argument('--evaluation', default='evaluation.csv')
    p.add_argument('--cache-dir', default='huawei_cache_v15')
    p.add_argument('--out', default='submission_nn_v15.csv')
    p.add_argument('--lgb-cache', default='huawei_cache_v10', help='v10 LightGBM val_logit.npy / eval_logit.npy')
    p.add_argument('--v14-cache', default='huawei_cache_v14', help='v14 nn_val_logit.npy / nn_eval_logit.npy')
    p.add_argument('--min-blend-gain', type=float, default=0.0001)
    p.add_argument('--epochs', type=int, default=6, help='maximum epochs of the validation run')
    p.add_argument('--patience', type=int, default=2, help='stop the validation run after N epochs without gain')
    p.add_argument('--avg-epochs', type=int, default=2, help='average the snapshots of the best N consecutive epochs')
    p.add_argument('--batch', type=int, default=1024)
    p.add_argument('--dim', type=int, default=64)
    p.add_argument('--lr', type=float, default=2e-3)
    p.add_argument('--emb-wd', type=float, default=1e-5)
    p.add_argument('--aux-bce', type=float, default=0.15)
    p.add_argument('--drop', type=float, default=0.2)
    p.add_argument('--emb-drop', type=float, default=0.25)
    p.add_argument('--hist-drop', type=float, default=0.10)
    p.add_argument('--recent', type=int, default=0, help='1 = add v14 recency-penalised attention channel')
    p.add_argument('--threads', type=int, default=min(8, os.cpu_count() or 8))
    p.add_argument('--ext', type=int, default=100)
    p.add_argument('--window', type=int, default=20)
    p.add_argument('--min-count', type=int, default=2)
    p.add_argument('--block-hours', type=int, default=24)
    p.add_argument('--seeds', type=int, default=3)
    p.add_argument('--no-refit', action='store_true', help='submission from the validation-run networks (faster)')
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    cache = Path(args.cache_dir)
    cache.mkdir(parents=True, exist_ok=True)

    uc, ic = v.Coder(), v.Coder()
    print('Parsing CSVs ...', flush=True)
    Dtr = v.parse_csv(args.train, True, uc, ic, 200_000)
    Dev = v.parse_csv(args.evaluation, False, uc, ic, 200_000)
    NI, NU = len(ic.d), len(uc.d)
    blk = args.block_hours * 3600
    t0 = int(Dtr['ts'].min()) // blk * blk
    bid = ((Dtr['ts'] - t0) // blk).astype(np.int64)
    nb = int(bid.max()) + 1
    val_b = nb - 1
    bstart = np.searchsorted(bid, np.arange(nb + 1))
    v0, v1 = int(bstart[val_b]), int(bstart[val_b + 1])
    y_val = Dtr['Y'][v0:v1].reshape(-1).astype(np.float32)
    _, first = np.unique(Dtr['user'][v0:v1], return_index=True)
    val_first = (np.sort(first)[:, None] * 10 + np.arange(10)).reshape(-1)
    rowid = Dev['rowid'].reshape(-1).astype(str)
    print(f'Events: train {len(bid):,} | eval {len(Dev["ts"]):,} | blocks {nb} | validation block {val_b}', flush=True)

    print('Click log, causal axis-aligned item tables ...', flush=True)
    log = v.ClickLog([Dtr, Dev], NU, NI)
    ref = v.build_tables(log, NI, t0 + nb * blk, args.window, args.min_count, seed=nb)
    tabs = np.zeros((nb + 1, NI + 1, 64), np.float32)
    pop = np.zeros((nb + 1, NI + 1), np.float32)
    pop3 = np.zeros((nb + 1, NI + 1), np.float32)
    tabs[nb, :NI] = ref['E'][64] * 8.0
    pop[nb, :NI], pop3[nb, :NI] = ref['pop'], ref['pop3']
    for b in range(nb):
        T = v.build_tables(log, NI, t0 + b * blk, args.window, args.min_count, seed=b)
        v.align_tables(T, ref)
        tabs[b, :NI] = T['E'][64] * 8.0
        pop[b, :NI], pop3[b, :NI] = T['pop'], T['pop3']
        print(f'  table {b} ({time.strftime("%H:%M:%S")})', flush=True)
    tab = torch.from_numpy(tabs)
    del tabs
    imp, clk = item_block_stats(Dtr, bid, nb, NI)
    imp = np.concatenate([imp, np.zeros((nb + 1, 1), np.float32)], 1)
    clk = np.concatenate([clk, np.zeros((nb + 1, 1), np.float32)], 1)

    print('Building event arrays (causal side features) ...', flush=True)
    us = UserStats(Dtr)
    EI = v.EventIndex([Dtr, Dev], NI)
    ev_blk = np.full(len(Dev['ts']), nb)
    dtr = Data(make_events(Dtr, log, args.ext, NI, bid, (pop, pop3), imp, clk, us, EI), bid)
    dev = Data(make_events(Dev, log, args.ext, NI, ev_blk, (pop, pop3), imp, clk, us, EI), ev_blk)
    cf = dtr.ev['CF'][:v0].reshape(-1, NCF)
    ef = dtr.ev['EF'][:v0]
    norms = (cf.mean(0), cf.std(0) + 1e-3, ef.mean(0), ef.std(0) + 1e-3)
    norms = tuple(x.astype(np.float32) for x in norms)
    tr_idx, val_idx = np.arange(0, v0), np.arange(v0, v1)
    print(f'Training on {len(tr_idx):,} events (blocks 0..{val_b - 1}), validating on {len(val_idx):,} ...', flush=True)

    nv, ne = [], []
    for sd in range(args.seeds):
        print(f'--- network {sd + 1}/{args.seeds}: validation run ---', flush=True)
        sv, sdv = fit(dtr, tab, NI, tr_idx, args, sd, norms, val_idx, dev, y_val)
        aucs = [roc_auc_score(y_val[val_first], x[val_first]) for x in sv]
        b = int(np.argmax(aucs))                                   # best epoch (0-based) on the first events
        a = max(0, b - args.avg_epochs + 1)
        print(f'  best epoch {b + 1} -> averaging snapshots of epochs {a + 1}..{b + 1}', flush=True)
        nv.append(np.mean(sv[a:b + 1], 0))
        parts = [np.mean(sdv[a:b + 1], 0)]
        if not args.no_refit:
            print(f'--- network {sd + 1}/{args.seeds}: refit on all {v1:,} events for {b + 1} epochs ---', flush=True)
            _, sd2 = fit(dtr, tab, NI, np.arange(0, v1), args, 100 + sd, norms, None, dev, epochs=b + 1)
            parts = [np.mean(sd2[a:b + 1], 0)]
        ne.append(np.mean(parts, 0))
        cur = np.mean(nv, 0)
        print(f'  ensemble of {sd + 1}: validation AUC {roc_auc_score(y_val, cur):.6f} '
              f'(first event/user {roc_auc_score(y_val[val_first], cur[val_first]):.6f})', flush=True)
        np.save(cache / 'nn_val_logit.npy', cur)
        np.save(cache / 'nn_eval_logit.npy', np.mean(ne, 0))

    variants = {'v15': (np.mean(nv, 0), np.mean(ne, 0))}
    for name, d_, vn, en in [('v14', args.v14_cache, 'nn_val_logit.npy', 'nn_eval_logit.npy'),
                             ('lgb', args.lgb_cache, 'val_logit.npy', 'eval_logit.npy')]:
        d_ = Path(d_)
        if (d_ / vn).exists() and (d_ / en).exists():
            variants[name] = (np.load(d_ / vn).reshape(-1), np.load(d_ / en).reshape(-1))
        else:
            print(f'NOTE: no {name} cache in {d_}: not blended')
    blend(args, rowid, y_val, val_first, variants)


if __name__ == '__main__':
    main()
