#!/usr/bin/env python3
"""Huawei Tech Arena 2026 - CTR model v10: ONE LightGBM model, strictly causal features.

  pip install numpy pandas scipy lightgbm scikit-learn
  python huawei_v10.py --train train.csv --evaluation evaluation.csv --out submission_v10.csv

NEW IN v10 (v8 and v9 both validated at 0.8238: exposure counts added nothing, so the plateau is in the TASTE model):
  1. ALIGNED EMBEDDING SPACES.  Every UTC-day block builds its own SVD embedding table.  SVD axes of different runs are
     arbitrary rotations of each other, but the taste models learn ONE weight per embedding dimension and use it for all
     blocks and for the evaluation table - so those weights were averaged over inconsistent axes.  v10 rotates every
     block's table onto the final (evaluation) table with an orthogonal Procrustes fit (causality is untouched: only
     the orientation of the axes is borrowed, no clicks).
  2. FULL BILINEAR TASTE TERMS.  A learned per-dimension weighting lifted the taste signal from AUC 0.734 (cosine) to
     0.796.  Per-dimension weights only capture the diagonal of the true similarity matrix; v10 also gives the
     conditional-logit model the cross products candidate[i] x taste[j] of the leading --cross-k dimensions
     (default 12 -> 144 extra terms), i.e. a learned 12x12 similarity matrix.  This is only meaningful because of (1).

NEW IN v9 (v8 validated at 0.8238 vs v7 0.8228: the taste model is saturated, so v9 adds NEW information):
  EXACT EXPOSURE HISTORY.  Until now every per-user label statistic (ui_n, user_ev_n, since_last_event_h, ...) was
  frozen at the start of the UTC day, so for a training event at 20:00 the user's own events from 09:00 were invisible,
  while the evaluation events (right after the cutoff) see everything up to the cutoff - a train/test mismatch on
  some of the top features.  v9 adds label-free, exactly causal features computed from the event stream itself:
    * how often THIS item was already shown to THIS user before the event, and how long ago (expo_n, expo_last_h),
    * shown-but-never-clicked count (expo_noclick), and those counts as a fraction of the user's previous events,
    * the user's number of previous events, time since the previous event, events in the last 24h.
  The same exposure counts are also fed to the conditional-logit taste model.

NEW IN v8 (v7 scored 0.80 on the leaderboard; its top feature by far was 'lr64_minus_lse', i.e. the taste score
normalised inside the event - so v8 improves exactly that part):
  A. CONDITIONAL-LOGIT TASTE MODEL.  The data are generated as "at most one click among 10 candidates or no click",
     so the taste weights are now learned with a softmax over the 10 candidates + a 'no click' slot (L-BFGS, a few
     hundred parameters) instead of independent pointwise logistic regression.  Its inputs: candidate x taste products
     (32 and 64 dims), the candidate vector, repeat/recency of the candidate in the user's log, item popularity.
     It outputs a click probability (cl_p), a logit (cl_s), the no-click probability, rank / gap-to-best features.
  B. CANDIDATE-SET FEATURES.  Similarity of each candidate to the other 9 candidates (cc_mean32 / cc_max32) and the
     user's taste concentration (pool_conc32).
  C. MORE CAPACITY.  127 leaves, learning rate 0.04, 60% of negatives kept, 2 seeds averaged in the final fit.

What changed in v7 compared with v3 / v6 (and why) - all findings were measured on the real sample files:
  1. TASTE IS STATIC.  Pooling a user's clicks with equal weight beats recency weighting, and the
     taste-match AUC keeps rising with every extra click pooled (5 -> 10 -> 15 -> 20 clicks:
     0.644 -> 0.673 -> 0.688 -> 0.697).  So v7 rebuilds each user's FULL click log (up to 64 clicks)
     from the union of all histories, instead of using only the 20 clicks in the current event.
  2. LEARNED SIMILARITY.  Plain cosine between item embeddings treats all embedding dimensions equally.
     A logistic regression over (candidate x user-taste) products learns which dimensions matter:
     single-feature AUC 0.644 -> 0.691 on the real sample.  v7 trains it and feeds its score to LightGBM
     (the user-taste vector is the cosine-normalised mean of the log's item vectors, candidate itself excluded).
  3. STRICT CAUSALITY.  v3/v6 built item tables / popularity / time lifts from clicks that happened AFTER
     the event they scored (held out only by user).  That inflates local validation and does not exist at
     scoring time.  v7 works in UTC-day blocks: every feature of an event in block b uses only information
     from before block b starts (embedding tables, popularity, label statistics) plus the user's own log
     before the event.  Evaluation events (first event at/after the cutoff) are treated as block "after
     the last training day", exactly like the validation day.  Local validation should now track the
     leaderboard much more closely.
  4. LEAN.  One SVD per block gives the 16/32/64-dim embeddings; no folds, no clusters, no ranker, no NN.
     Negatives are down-sampled row-wise (AUC is rank based; probabilities are corrected afterwards).

Validation: fit on UTC days 1..N-2, validate on the last training day (day N-1), reporting AUC on all
events and on the first event of each user (this mimics the official evaluation set).
"""
import argparse
import gc
import json
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

try:
    import lightgbm as lgb
except ImportError as exc:
    raise SystemExit('pip install numpy pandas scipy lightgbm scikit-learn') from exc

warnings.filterwarnings('ignore', category=RuntimeWarning)
HL = 20
NAN = np.nan
DIMS = (16, 32, 64)


# --------------------------------------------------------------------------- parsing
class Coder:
    def __init__(self):
        self.d = {}

    def encode(self, values):
        s = pd.Series(values)
        codes = s.map(self.d)
        miss = codes.isna()
        if miss.any():
            new = pd.unique(s[miss])
            base = len(self.d)
            self.d.update(zip(new.tolist(), range(base, base + len(new))))
            codes = s.map(self.d)
        return codes.to_numpy(dtype=np.int64).astype(np.int32)


def parse_csv(path, labelled, ucoder, icoder, chunk_rows):
    import itertools
    usecols = ['rowid', 'event_id', 'user_id', 'item_id', 'timestamp', 'time_bucket',
               'day_type', 'history_item_ids', 'history_timestamps']
    if labelled:
        usecols.append('clicked')
    dtypes = {c: str for c in ('rowid', 'event_id', 'user_id', 'item_id',
                               'history_item_ids', 'history_timestamps')}
    chunk_rows -= chunk_rows % 10
    parts = {k: [] for k in ('C', 'Y', 'user', 'ts', 'tb', 'dt', 'Hi', 'Ht', 'rowid')}
    t0, seen = time.perf_counter(), 0
    for df in pd.read_csv(path, usecols=usecols, dtype=dtypes, chunksize=chunk_rows):
        n = len(df)
        if n % 10:
            raise ValueError('Row count is not a multiple of 10: events must have 10 contiguous rows.')
        E = n // 10
        eid = df['event_id'].to_numpy().reshape(E, 10)
        if not (eid == eid[:, :1]).all():
            raise ValueError('Each event must consist of 10 contiguous rows.')
        parts['C'].append(icoder.encode(df['item_id'].to_numpy()).reshape(E, 10))
        if labelled:
            parts['Y'].append(df['clicked'].to_numpy(np.uint8).reshape(E, 10))
        else:
            parts['rowid'].append(df['rowid'].to_numpy().reshape(E, 10))
        parts['user'].append(ucoder.encode(df['user_id'].to_numpy()[::10]))
        parts['ts'].append(df['timestamp'].to_numpy(np.int64)[::10])
        parts['tb'].append(df['time_bucket'].to_numpy()[::10].astype(np.int8))
        parts['dt'].append(df['day_type'].to_numpy()[::10].astype(np.int8))
        Hl = [json.loads(x) for x in df['history_item_ids'].to_numpy()[::10]]
        Tl = [json.loads(x) for x in df['history_timestamps'].to_numpy()[::10]]
        lens = np.fromiter((len(h) for h in Hl), np.int64, count=E)
        tot = int(lens.sum())
        Hi = np.full((E, HL), -1, np.int32)
        Ht = np.zeros((E, HL), np.int64)
        if tot:
            flat_items = icoder.encode(np.array([str(x) for h in Hl for x in h], dtype=object))
            flat_ts = np.fromiter(itertools.chain.from_iterable(Tl), np.int64, count=tot)
            rows = np.repeat(np.arange(E), lens)
            starts = np.cumsum(lens) - lens
            pos = np.arange(tot) - np.repeat(starts, lens)
            cols = HL - np.repeat(lens, lens) + pos          # right-aligned, newest click in column 19
            ok = cols >= 0
            Hi[rows[ok], cols[ok]] = flat_items[ok]
            Ht[rows[ok], cols[ok]] = flat_ts[ok]
        parts['Hi'].append(Hi)
        parts['Ht'].append(Ht)
        seen += n
        print(f'  parsed {seen:,} rows from {Path(path).name} ({time.perf_counter()-t0:.0f}s)', flush=True)
    D = {k: np.concatenate(v) for k, v in parts.items() if v}
    order = np.argsort(D['ts'], kind='stable')
    for k in D:
        D[k] = D[k][order]
    return D


# --------------------------------------------------------------------------- click log
class ClickLog:
    """All clicks ever seen in any history, de-duplicated, sorted by (user, time)."""

    def __init__(self, Ds, NU, NI):
        us, ts, its = [], [], []
        for D in Ds:
            valid = D['Hi'] >= 0
            us.append(np.broadcast_to(D['user'][:, None], D['Hi'].shape)[valid].astype(np.uint64))
            ts.append(D['Ht'][valid].astype(np.uint64))
            its.append(D['Hi'][valid].astype(np.uint64))
        u, t, it = np.concatenate(us), np.concatenate(ts), np.concatenate(its)
        bu, bi = max(int(NU).bit_length(), 1), max(int(NI).bit_length(), 1)
        bt = 64 - bu - bi
        assert bt >= 26, 'too many users/items for the packed key'
        tm = t // np.uint64(60)                                 # timestamps are whole minutes
        key = (u << np.uint64(bi + bt)) | (it << np.uint64(bt)) | tm
        key = np.unique(key)
        u = (key >> np.uint64(bi + bt)).astype(np.int64)
        it = ((key >> np.uint64(bt)) & np.uint64((1 << bi) - 1)).astype(np.int64)
        tm = (key & np.uint64((1 << bt) - 1)).astype(np.int64) * 60
        order = np.lexsort((tm, u))
        self.u, self.t, self.i = u[order], tm[order], it[order].astype(np.int32)
        self.key = self.u * (1 << 32) + self.t
        print(f'  click log: {len(self.u):,} unique clicks, {len(np.unique(self.u)):,} users', flush=True)

    def ext(self, users, ts, L):
        """Up to L most recent clicks of each user strictly before ts (right-aligned, -1 padded)."""
        base = users.astype(np.int64) * (1 << 32)
        end = np.searchsorted(self.key, base + ts, 'left')
        ustart = np.searchsorted(self.key, base, 'left')
        idx = end[:, None] - L + np.arange(L)[None, :]
        valid = idx >= ustart[:, None]
        idc = np.where(valid, idx, 0)
        items = np.where(valid, self.i[idc], -1).astype(np.int32)
        times = np.where(valid, self.t[idc], 0).astype(np.int64)
        return items, times


# --------------------------------------------------------------------------- exact causal event-stream index
class EventIndex:
    """Label-free, exactly causal features from the stream of events (train + evaluation candidate lists)."""
    SH = 24

    def __init__(self, Ds, NI):
        self.NI = NI
        us = np.concatenate([D['user'] for D in Ds]).astype(np.int64)
        ts = np.concatenate([D['ts'] for D in Ds]).astype(np.int64)
        C = np.concatenate([D['C'] for D in Ds]).astype(np.int64)
        self.t0 = int(ts.min())
        rel = ts - self.t0
        assert rel.max() < (1 << self.SH), 'time span too long for the packed key'
        self.mask = (1 << self.SH) - 1
        self.ek = np.sort((us << self.SH) | rel)
        k = ((us[:, None] * NI + C) << self.SH) | rel[:, None]
        self.xk = np.sort(k.reshape(-1))
        del k
        print(f'  event index: {len(self.ek):,} events, {len(self.xk):,} exposures', flush=True)

    def events(self, users, ts):
        rel = ts.astype(np.int64) - self.t0
        base = users.astype(np.int64) << self.SH
        end = np.searchsorted(self.ek, base | rel, 'left')
        start = np.searchsorted(self.ek, base, 'left')
        n = end - start
        lastrel = self.ek[np.maximum(end - 1, 0)] & self.mask
        since = np.where(n > 0, (rel - lastrel) / 3600.0, np.nan)
        n24 = end - np.searchsorted(self.ek, base | np.maximum(rel - 86400, 0), 'left')
        return n.astype(np.float64), since, n24.astype(np.float64)

    def expo(self, users, C, ts):
        E = len(users)
        rel = ts.astype(np.int64) - self.t0
        base = ((users[:, None].astype(np.int64) * self.NI + C) << self.SH).reshape(-1)
        q = base | np.repeat(rel, 10)
        end = np.searchsorted(self.xk, q, 'left')
        start = np.searchsorted(self.xk, base, 'left')
        n = end - start
        lastrel = self.xk[np.maximum(end - 1, 0)] & self.mask
        gap = np.where(n > 0, (np.repeat(rel, 10) - lastrel) / 3600.0, np.nan)
        return n.reshape(E, 10).astype(np.float64), gap.reshape(E, 10)


# --------------------------------------------------------------------------- embedding tables (per block)
def build_tables(log, NI, t_start, window, min_count, seed):
    """Item tables from clicks that happened strictly before t_start (no information from the future)."""
    m = log.t < t_start
    uu, ii, tt = log.u[m], log.i[m], log.t[m]
    cnt = np.bincount(ii, minlength=NI)
    keep = cnt >= min_count
    M = None
    n = len(ii)
    for lag in range(1, window + 1):
        if n <= lag:
            break
        ok = (uu[lag:] == uu[:-lag]) & keep[ii[lag:]] & keep[ii[:-lag]] & (ii[lag:] != ii[:-lag])
        a, b = ii[:-lag][ok], ii[lag:][ok]
        if len(a) == 0:
            continue
        Ml = sp.csr_matrix((np.ones(2 * len(a), np.float32), (np.r_[a, b], np.r_[b, a])), shape=(NI, NI))
        M = Ml if M is None else M + Ml
    T = {'known': np.zeros(NI, bool), 'pop': np.log1p(cnt).astype(np.float32),
         'pop3': np.log1p(np.bincount(ii[tt >= t_start - 3 * 86400], minlength=NI)).astype(np.float32),
         'E': {d: np.zeros((NI, d), np.float32) for d in DIMS}, 'n_clicks': n}
    if M is None or keep.sum() < 8:
        return T
    rs = np.asarray(M.sum(1)).ravel().astype(np.float64)
    cs = np.asarray(M.sum(0)).ravel().astype(np.float64) ** 0.75
    Mc = M.tocoo()
    pmi = np.log(Mc.data.astype(np.float64) * cs.sum() / (rs[Mc.row] * cs[Mc.col]))
    pos = pmi > 0
    P = sp.csr_matrix((pmi[pos].astype(np.float32), (Mc.row[pos], Mc.col[pos])), shape=(NI, NI))
    del M, Mc, pmi
    kdim = min(max(DIMS), max(2, int(keep.sum()) - 1))
    svd = TruncatedSVD(n_components=kdim, n_iter=5, random_state=seed)
    Z = svd.fit_transform(P) / np.sqrt(np.maximum(svd.singular_values_, 1e-6))   # U * sqrt(S)
    nrm = np.linalg.norm(Z, axis=1)
    T['known'] = (nrm > 1e-6) & keep
    for d in DIMS:
        dd = min(d, kdim)
        Zd = Z[:, :dd]
        Ed = Zd / (np.linalg.norm(Zd, axis=1, keepdims=True) + 1e-9)
        Ed[~T['known']] = 0.0
        T['E'][d][:, :dd] = Ed
    return T


def align_tables(T, R):
    """Rotate T's embedding axes onto the reference table R (orthogonal Procrustes, per dimension set)."""
    both = T['known'] & R['known']
    if both.sum() < 200:
        return
    for d in DIMS:
        A, B = T['E'][d][both].astype(np.float64), R['E'][d][both].astype(np.float64)
        U, _, Vt = np.linalg.svd(A.T @ B)
        T['E'][d] = (T['E'][d].astype(np.float64) @ (U @ Vt)).astype(np.float32)


CROSS_K = 12


def cross_feats(ce, pn, ok, k):
    """Cross products candidate[i] x taste[j] of the leading k dimensions -> (E,10,k*k)."""
    return (ce[:, :, :k, None] * pn[:, :, None, :k] * ok[:, :, None, None]).reshape(ce.shape[0], ce.shape[1], k * k)


# --------------------------------------------------------------------------- causal label state (frozen per block)
class State:
    def __init__(self, NI, NU):
        self.NI, self.NU = NI, NU
        z = np.zeros
        self.item_n, self.item_y = z(NI), z(NI)
        self.item_nr, self.item_yr = z(NI), z(NI)
        self.item_tb_n, self.item_tb_y = z((NI, 4)), z((NI, 4))
        self.user_n, self.user_y = z(NU), z(NU)
        self.user_ev, self.user_evy = z(NU), z(NU)
        self.user_tb_n, self.user_tb_y = z((NU, 4)), z((NU, 4))
        self.user_last = np.full(NU, -1, np.int64)
        self.ui = {}
        self.gn = self.gy = self.gev = self.gevy = 0.0


def update_state(S, D, a, b, decay_applied):
    C = D['C'][a:b].astype(np.int64)
    Y = D['Y'][a:b]
    u = D['user'][a:b].astype(np.int64)
    tb = D['tb'][a:b].astype(np.int64)
    NI, NU = S.NI, S.NU
    cf = C.reshape(-1)
    yf = Y.reshape(-1).astype(np.float64)
    bn = np.bincount(cf, minlength=NI)
    by = np.bincount(cf, weights=yf, minlength=NI)
    S.item_n += bn; S.item_y += by; S.item_nr += bn; S.item_yr += by
    tbr = np.repeat(tb, 10)
    idx = cf * 4 + tbr
    S.item_tb_n += np.bincount(idx, minlength=NI * 4).reshape(NI, 4)
    S.item_tb_y += np.bincount(idx, weights=yf, minlength=NI * 4).reshape(NI, 4)
    ur = np.repeat(u, 10)
    S.user_n += np.bincount(ur, minlength=NU)
    S.user_y += np.bincount(ur, weights=yf, minlength=NU)
    evy = (Y.sum(1) > 0).astype(np.float64)
    S.user_ev += np.bincount(u, minlength=NU)
    S.user_evy += np.bincount(u, weights=evy, minlength=NU)
    uidx = ur * 4 + tbr
    S.user_tb_n += np.bincount(uidx, minlength=NU * 4).reshape(NU, 4)
    S.user_tb_y += np.bincount(uidx, weights=yf, minlength=NU * 4).reshape(NU, 4)
    S.user_last[u] = D['ts'][a:b]
    S.gn += cf.size; S.gy += yf.sum(); S.gev += len(u); S.gevy += evy.sum()
    keys = (ur * NI + cf).tolist()
    ui = S.ui
    for k_, yv in zip(keys, Y.reshape(-1).tolist()):
        ui[k_] = ui.get(k_, 0) + 1 + (1000 if yv else 0)


# --------------------------------------------------------------------------- taste helpers
def taste_core(T, d, C, XIz, um, matchX):
    """User-taste vector = mean of the log's item vectors (candidate's own copies removed), per candidate."""
    Ed = T['E'][d]
    known = T['known']
    he = Ed[XIz]                                                    # (E,L,d)
    S_pool = np.einsum('el,eld->ed', um.astype(np.float32), he)     # (E,d)
    ce = Ed[C]                                                      # (E,10,d)
    kc = known[C]
    cntk = (matchX & um[:, None, :]).sum(2)
    pool_j = S_pool[:, None, :] - cntk[:, :, None].astype(np.float32) * ce
    npool = np.sqrt((pool_j ** 2).sum(2))
    nused = um.sum(1)[:, None] - cntk
    ok = kc & (nused > 0) & (npool > 1e-6)
    return ce, pool_j, npool, nused, ok, he


def ext_for(log, D, a, b, L):
    u = D['user'][a:b].astype(np.int64)
    ts = D['ts'][a:b]
    XI, XT = log.ext(u, ts, L)
    xvalid = XI >= 0
    return XI, XT, xvalid


def collect_lr_rows(D, idx, T, log, L, rng, neg_keep):
    """Product features for the logistic-regression taste model (candidate x taste vector), sampled rows."""
    C = D['C'][idx].astype(np.int64)
    Y = D['Y'][idx]
    XI, XT = log.ext(D['user'][idx].astype(np.int64), D['ts'][idx], L)
    xvalid = XI >= 0
    XIz = np.where(xvalid, XI, 0)
    matchX = (C[:, :, None] == XI[:, None, :]) & xvalid[:, None, :]
    um = xvalid & T['known'][XIz]
    outs = []
    sel = None
    for d in (32, 64):
        ce, pool_j, npool, nused, ok, _ = taste_core(T, d, C, XIz, um, matchX)
        if sel is None:
            cand = ok & ~matchX.any(2)
            sel = cand & ((Y == 1) | (rng.random(Y.shape) < neg_keep))
        pn = pool_j / (npool[:, :, None] + 1e-9)
        outs.append((ce * pn)[sel])
    return outs[0], outs[1], Y[sel]


def fit_lr(P, y, name):
    mu, sd = P.mean(0), P.std(0) + 1e-9
    lr = LogisticRegression(C=1.0, max_iter=300)
    lr.fit((P - mu) / sd, y)
    w = lr.coef_[0] / sd
    b = lr.intercept_[0] - float((lr.coef_[0] * mu / sd).sum())
    sc = P @ w + b
    print(f'  taste-LR {name}: rows {len(y):,}, positives {int(y.sum()):,}, in-sample AUC {roc_auc_score(y, sc):.4f}',
          flush=True)
    return w.astype(np.float32), np.float32(b)


# --------------------------------------------------------------------------- conditional-logit taste model
def cl_assemble(prods, ce32, ok32, cntx, rep_decay, pop_c, xlen, nknown, expo_n):
    """Per-candidate design matrix (E,10,F) and per-event 'no click' covariates (E,2)."""
    ex = np.stack([(~ok32).astype(np.float32), (cntx > 0).astype(np.float32),
                   np.log1p(cntx).astype(np.float32), rep_decay.astype(np.float32),
                   pop_c.astype(np.float32), np.log1p(expo_n).astype(np.float32),
                   np.log1p(np.maximum(expo_n - cntx, 0)).astype(np.float32)], axis=2)
    X = np.concatenate([p.astype(np.float32) for p in prods] + [ce32.astype(np.float32), ex], axis=2)
    z = np.stack([np.log1p(xlen), np.log1p(nknown)], axis=1).astype(np.float32)
    return X, z


def collect_cl(D, idx, T, log, L, EI):
    C = D['C'][idx].astype(np.int64)
    Y = D['Y'][idx]
    ts = D['ts'][idx]
    XI, XT = log.ext(D['user'][idx].astype(np.int64), ts, L)
    xvalid = XI >= 0
    XIz = np.where(xvalid, XI, 0)
    matchX = (C[:, :, None] == XI[:, None, :]) & xvalid[:, None, :]
    um = xvalid & T['known'][XIz]
    prods, ce32, ok32 = [], None, None
    for d in (32, 64):
        ce, pool_j, npool, nused, ok, _ = taste_core(T, d, C, XIz, um, matchX)
        pn = pool_j / (npool[:, :, None] + 1e-9)
        prods.append(ce * pn * ok[:, :, None])
        if d == 32:
            ce32, ok32 = ce, ok
            prods.append(cross_feats(ce, pn, ok, CROSS_K))
    cntx = matchX.sum(2)
    xdth = np.where(xvalid, np.maximum(ts[:, None] - XT, 0), 0) / 3600.0
    rep_decay = (matchX * np.exp(-xdth / 24.0)[:, None, :]).sum(2)
    xn, _ = EI.expo(D['user'][idx].astype(np.int64), C, ts)
    X, z = cl_assemble(prods, ce32, ok32, cntx, rep_decay, T['pop'][C], xvalid.sum(1), um.sum(1), xn)
    tgt = np.where(Y.sum(1) > 0, Y.argmax(1), 10).astype(np.int64)
    return X, z, tgt


def fit_cl(X, z, tgt, lam=1e-4, maxiter=120):
    """Softmax over the 10 candidates + a 'no click' slot. X is standardised IN PLACE."""
    from scipy.optimize import minimize
    E, J, F = X.shape
    Xm = X.reshape(-1, F)
    s1, s2 = np.zeros(F), np.zeros(F)
    for i in range(0, len(Xm), 200_000):
        c = Xm[i:i + 200_000].astype(np.float64)
        s1 += c.sum(0); s2 += (c * c).sum(0)
    mu = s1 / len(Xm)
    sd = np.sqrt(np.maximum(s2 / len(Xm) - mu ** 2, 0.0)) + 1e-6
    X -= mu.astype(np.float32)
    X /= sd.astype(np.float32)
    zmu, zsd = z.mean(0).astype(np.float64), z.std(0).astype(np.float64) + 1e-6
    zs = ((z - zmu) / zsd).astype(np.float64)
    rows = np.arange(E)
    is0 = tgt == 10
    tc = np.minimum(tgt, J - 1)
    nz = ~is0

    def fg(th):
        w = th[:F].astype(np.float32)
        a, n0 = th[F:F + 2], th[F + 2]
        s = (Xm @ w).reshape(E, J).astype(np.float64)
        s0 = zs @ a + n0
        m = np.maximum(s.max(1), s0)
        es = np.exp(s - m[:, None])
        e0 = np.exp(s0 - m)
        den = es.sum(1) + e0
        pick = np.where(is0, s0, s[rows, tc])
        loss = -(pick - m - np.log(den)).mean() + 0.5 * lam * float(th[:F] @ th[:F])
        g = es / den[:, None]
        g[rows[nz], tc[nz]] -= 1.0
        g0 = e0 / den - is0
        g32 = g.astype(np.float32).reshape(-1)
        dw = np.zeros(F)
        for i in range(0, len(Xm), 500_000):
            dw += (g32[i:i + 500_000] @ Xm[i:i + 500_000]).astype(np.float64)
        dw = dw / E + lam * th[:F]
        return loss, np.concatenate([dw, zs.T @ g0 / E, [g0.mean()]])

    th0 = np.zeros(F + 3)
    th0[F + 2] = np.log(max(is0.mean(), 1e-3) / max(1 - is0.mean(), 1e-3))
    res = minimize(fg, th0, jac=True, method='L-BFGS-B', options=dict(maxiter=maxiter))
    th = res.x
    w = th[:F].astype(np.float32)
    s = (Xm @ w).reshape(E, J).astype(np.float64)
    s0 = zs @ th[F:F + 2] + th[F + 2]
    m = np.maximum(s.max(1), s0)
    lse = m + np.log(np.exp(s - m[:, None]).sum(1) + np.exp(s0 - m))
    p = np.exp(s - lse[:, None])
    yy = np.zeros((E, J), np.uint8)
    yy[rows[nz], tc[nz]] = 1
    print(f'  conditional-logit taste model: events {E:,}, {F} weights, iterations {res.nit}, '
          f'NLL {res.fun:.4f}, in-sample AUC of click probability {roc_auc_score(yy.reshape(-1), p.reshape(-1)):.4f}',
          flush=True)
    return dict(mu=mu.astype(np.float32), sd=sd.astype(np.float32), zmu=zmu, zsd=zsd, w=w,
                a=th[F:F + 2].astype(np.float64), n0=float(th[F + 2]))


def apply_cl(CLW, X, z):
    E, J, F = X.shape
    Xs = (X - CLW['mu']) / CLW['sd']
    s = (Xs.reshape(-1, F) @ CLW['w']).reshape(E, J).astype(np.float64)
    s0 = ((z - CLW['zmu']) / CLW['zsd']) @ CLW['a'] + CLW['n0']
    m = np.maximum(s.max(1), s0)
    lse = m + np.log(np.exp(s - m[:, None]).sum(1) + np.exp(s0 - m))
    return s, s0, np.exp(s - lse[:, None]), lse


# --------------------------------------------------------------------------- features
def add_relative(f, dm_names, rk_names):
    for n in dm_names:
        a = f[n].astype(np.float64)
        f[n + '_dm'] = a - np.nanmean(a, axis=1, keepdims=True)
    for n in rk_names:
        a = f[n].astype(np.float64)
        a0 = np.where(np.isnan(a), -1e18, a)
        rk = (-a0).argsort(1, kind='stable').argsort(1) + 1.0
        f[n + '_rk'] = np.where(np.isnan(a).all(1, keepdims=True), NAN, rk)


def build_chunk(D, a, b, S, T, log, L, LRW):
    C = D['C'][a:b].astype(np.int64)
    u = D['user'][a:b].astype(np.int64)
    ts = D['ts'][a:b]
    tb = D['tb'][a:b].astype(np.int64)
    dtp = D['dt'][a:b].astype(np.int64)
    Hi, Ht = D['Hi'][a:b], D['Ht'][a:b]
    E, NI = b - a, S.NI
    valid = Hi >= 0
    hlen = valid.sum(1)
    has = hlen > 0
    dts = np.where(valid, np.maximum(ts[:, None] - Ht, 0), 0).astype(np.float64)
    dth = dts / 3600.0
    f = {}

    def ev(x):
        return np.broadcast_to(np.asarray(x, dtype=np.float64)[:, None], (E, 10))

    # ---- context ---------------------------------------------------------------
    hrs = (ts % 86400) / 3600.0
    ang = 2 * np.pi * hrs / 24
    f['hour'] = ev(hrs); f['time_bucket'] = ev(tb); f['day_type'] = ev(dtp)

    # ---- own recent history (<=20 clicks) ---------------------------------------
    Hs = np.sort(np.where(valid, Hi, -1), axis=1)
    nun = ((Hs[:, 1:] != Hs[:, :-1]) & (Hs[:, 1:] >= 0)).sum(1) + (Hs[:, 0] >= 0)
    last_h = np.where(has, dth[:, -1], NAN)
    first_h = np.where(has, np.where(valid, dth, -1).max(1), NAN)
    mean_gap = np.where(hlen > 1, (first_h - last_h) / np.maximum(hlen - 1, 1), NAN)
    f['hist_len'] = ev(hlen); f['hist_unique'] = ev(nun)
    f['hist_unique_ratio'] = ev(np.where(has, nun / np.maximum(hlen, 1), NAN))
    f['since_last_click_h'] = ev(last_h); f['since_first_click_h'] = ev(first_h)
    f['hist_span_h'] = ev(first_h - last_h)
    for w in (1, 6, 24, 72):
        f[f'clicks_{w}h'] = ev(((dth <= w) & valid).sum(1))
    f['mean_gap_h'] = ev(mean_gap)
    f['overdue_ratio'] = ev(last_h / (mean_gap + 0.05))
    f['last_gap_h'] = ev(np.where(hlen > 1, (Ht[:, -1] - Ht[:, -2]) / 3600.0, NAN))
    f['click_rate'] = ev(np.where(has, hlen / (first_h + 1.0), NAN))
    hang = 2 * np.pi * ((Ht % 86400) / 86400.0)
    cx = (np.cos(hang) * valid).sum(1) / np.maximum(hlen, 1)
    sy = (np.sin(hang) * valid).sum(1) / np.maximum(hlen, 1)
    f['hist_hour_align'] = ev(np.where(has, cx * np.cos(ang) + sy * np.sin(ang), NAN))
    f['hist_hour_conc'] = ev(np.where(has, np.hypot(cx, sy), NAN))
    htb = (Ht % 86400) // 21600
    f['hist_same_tb_frac'] = ev(np.where(has, ((htb == tb[:, None]) & valid).sum(1) / np.maximum(hlen, 1), NAN))
    hwk = (((Ht // 86400) + 3) % 7) >= 5
    f['hist_same_dt_frac'] = ev(np.where(has, ((hwk == (dtp[:, None] == 1)) & valid).sum(1)
                                         / np.maximum(hlen, 1), NAN))

    # ---- candidate vs. own recent history (repeat clicks) --------------------------
    match = (C[:, :, None] == Hi[:, None, :]) & valid[:, None, :]
    cnt = match.sum(2)
    inh = cnt > 0
    rank_arr = np.arange(HL - 1, -1, -1)[None, None, :]
    dts3 = dts[:, None, :]
    f['cand_in_hist'] = inh.astype(np.float64)
    f['cand_cnt'] = cnt.astype(np.float64)
    f['cand_frac_hist'] = np.where(has[:, None], cnt / np.maximum(hlen, 1)[:, None], NAN)
    f['cand_last_rank'] = np.where(inh, np.where(match, rank_arr, 99).min(2), NAN)
    f['cand_first_rank'] = np.where(inh, np.where(match, rank_arr, -1).max(2), NAN)
    since_last = np.where(inh, np.where(match, dts3, np.inf).min(2) / 3600.0, NAN)
    f['cand_since_last_h'] = since_last
    f['cand_since_first_h'] = np.where(inh, np.where(match, dts3, -np.inf).max(2) / 3600.0, NAN)
    f['cand_overdue'] = since_last / (mean_gap[:, None] + 0.05)
    f['decay6'] = (match * np.exp(-dth / 6.0)[:, None, :]).sum(2)
    f['decay48'] = (match * np.exp(-dth / 48.0)[:, None, :]).sum(2)
    f['cand_in_last3'] = (match & (rank_arr < 3)).any(2).astype(np.float64)

    # ---- the user's full click log (up to L clicks) ----------------------------------
    XI, XT, xvalid = ext_for(log, D, a, b, L)
    XIz = np.where(xvalid, XI, 0)
    xlen = xvalid.sum(1)
    matchX = (C[:, :, None] == XI[:, None, :]) & xvalid[:, None, :]
    cntx = matchX.sum(2)
    f['ext_len'] = ev(xlen)
    f['ext_extra'] = ev(xlen - hlen)
    f['cand_ext_cnt'] = cntx.astype(np.float64)
    xdth = np.where(xvalid, np.maximum(ts[:, None] - XT, 0), 0) / 3600.0
    f['cand_ext_since_last_h'] = np.where(cntx > 0, np.where(matchX, xdth[:, None, :], np.inf).min(2), NAN)
    f['ext_span_h'] = ev(np.where(xlen > 0, np.where(xvalid, xdth, 0).max(1), NAN))

    # ---- item label statistics (frozen at block start) -------------------------------
    g = (S.gy + 1.0) / (S.gn + 16.0)
    gev = (S.gevy + 1.0) / (S.gev + 2.0)
    inn, iy = S.item_n[C], S.item_y[C]
    item_ctr = (iy + 30 * g) / (inn + 30)
    rn, ry = S.item_nr[C], S.item_yr[C]
    tn, ty = S.item_tb_n[C, tb[:, None]], S.item_tb_y[C, tb[:, None]]
    f['item_log_n'] = np.log1p(inn)
    f['item_ctr'] = item_ctr
    f['item_recent_n'] = rn
    f['item_ctr_r'] = (ry + 20 * item_ctr) / (rn + 20)
    f['item_tb_ctr'] = (ty + 20 * item_ctr) / (tn + 20)
    f['item_pop'] = T['pop'][C]
    f['item_pop3'] = T['pop3'][C]

    # ---- user label statistics (frozen at block start) ---------------------------------
    un, uy = S.user_n[u], S.user_y[u]
    user_ctr = (uy + 30 * g) / (un + 30)
    uev, uevy = S.user_ev[u], S.user_evy[u]
    utn, uty = S.user_tb_n[u, tb], S.user_tb_y[u, tb]
    last = S.user_last[u]
    f['user_log_n'] = ev(np.log1p(un)); f['user_ctr'] = ev(user_ctr)
    f['user_ev_n'] = ev(uev); f['user_ev_ctr'] = ev((uevy + 10 * gev) / (uev + 10))
    f['user_tb_ctr'] = ev((uty + 10 * user_ctr) / (utn + 10))
    EI = LRW['ei']
    en, esince, e24 = EI.events(u, ts)
    f['ev_n_prev'] = ev(en); f['ev_since_prev_h'] = ev(esince); f['ev_n_24h'] = ev(e24)
    f['since_last_event_h'] = ev(esince)
    xn, xlast = EI.expo(u, C, ts)
    f['expo_n'] = xn
    f['expo_last_h'] = xlast
    f['expo_frac'] = np.where(en[:, None] > 0, xn / np.maximum(en, 1)[:, None], NAN)
    f['expo_noclick'] = np.maximum(xn - cntx, 0)
    f['expo_noclick_frac'] = np.where(en[:, None] > 0, f['expo_noclick'] / np.maximum(en, 1)[:, None], NAN)
    f['ev_expo_any'] = ev((xn > 0).sum(1))
    kl = (u[:, None] * NI + C).reshape(-1).tolist()
    get = S.ui.get
    vals = np.fromiter((get(k_, 0) for k_ in kl), np.int64, count=len(kl))
    ui_n = (vals % 1000).reshape(E, 10).astype(np.float64)
    ui_y = (vals // 1000).reshape(E, 10).astype(np.float64)
    f['ui_n'] = ui_n; f['ui_y'] = ui_y
    f['ui_ctr'] = (ui_y + 2 * user_ctr[:, None]) / (ui_n + 2)

    # ---- taste: candidate vs the user's pooled click-log vector -----------------------------
    known = T['known']
    um = xvalid & known[XIz]
    f['n_known_log'] = ev(um.sum(1))
    kc = known[C]
    f['cand_emb_known'] = kc.astype(np.float64)
    lrs, prods = {}, {}
    ce32 = ok32 = None
    for d in DIMS:
        ce, pool_j, npool, nused, ok, he = taste_core(T, d, C, XIz, um, matchX)
        cosp = np.where(ok, (ce * pool_j).sum(2) / (npool + 1e-9), NAN)
        f[f'cosp{d}'] = cosp
        if d in (32, 64):
            w, b0 = LRW[d]
            lrs[d] = np.where(ok, (ce * pool_j * w[None, None, :]).sum(2) / (npool + 1e-9) + b0, NAN)
            f[f'lr{d}'] = lrs[d]
            pn_ = pool_j / (npool[:, :, None] + 1e-9)
            prods[d] = ce * pn_ * ok[:, :, None]
        if d == 32:
            ce32, ok32 = ce, ok
            prods['x'] = cross_feats(ce, pn_, ok, CROSS_K)
            f['n_pool32'] = np.where(ok, nused, NAN).astype(np.float64)
            f['pool_conc32'] = np.where(ok, npool / np.maximum(nused, 1), NAN)
            cc = np.einsum('ecd,efd->ecf', ce, ce)
            kk = kc[:, :, None] & kc[:, None, :] & ~np.eye(10, dtype=bool)[None]
            kn = kk.sum(2)
            f['cc_mean32'] = np.where(kn > 0, np.where(kk, cc, 0.0).sum(2) / np.maximum(kn, 1), NAN)
            f['cc_max32'] = np.where(kn > 0, np.where(kk, cc, -2.0).max(2), NAN)
        sims = np.einsum('ecd,eld->ecl', ce, he)
        mm = um[:, None, :] & ~matchX & kc[:, :, None]
        mc = mm.sum(2)
        anym = mc > 0
        s0 = np.where(mm, sims, 0.0)
        f[f'mcos{d}'] = np.where(anym, s0.sum(2) / np.maximum(mc, 1), NAN)
        f[f'xcos{d}'] = np.where(anym, np.where(mm, sims, -2.0).max(2), NAN)
        if d == 32:
            tv = np.sort(np.where(mm, sims, -2.0), axis=2)[:, :, -3:]
            tm = tv > -2.0
            f['t3cos32'] = np.where(tm.any(2), (tv * tm).sum(2) / np.maximum(tm.sum(2), 1), NAN)
            m5 = mm.copy(); m5[:, :, :-5] = False
            c5 = m5.sum(2)
            f['l5cos32'] = np.where(c5 > 0, (np.where(m5, sims, 0.0)).sum(2) / np.maximum(c5, 1), NAN)

    # ---- conditional-logit taste model: click probability inside the event (softmax with 'no click') --------------
    rep_decay = (matchX * np.exp(-xdth / 24.0)[:, None, :]).sum(2)
    Xcl, zcl = cl_assemble([prods[32], prods['x'], prods[64]], ce32, ok32, cntx, rep_decay, T['pop'][C], xlen, um.sum(1), xn)
    s_cl, s0_cl, p_cl, lse_cl = apply_cl(LRW['cl'], Xcl, zcl)
    f['cl_s'] = s_cl
    f['cl_p'] = p_cl
    f['cl_logp'] = s_cl - lse_cl[:, None]
    f['cl_gap_max'] = s_cl - s_cl.max(1, keepdims=True)
    f['ev_cl_p0'] = ev(np.exp(s0_cl - lse_cl))
    f['ev_cc_mean32'] = ev(np.nanmean(f['cc_mean32'], axis=1))

    # ---- event-relative features -------------------------------------------------------------
    lse = np.log1p(np.nansum(np.exp(np.clip(np.nan_to_num(lrs[64], nan=-30.0), -30, 30)), axis=1))
    f['lr64_minus_lse'] = lrs[64] - lse[:, None]
    f['ev_lse_lr64'] = ev(lse)
    add_relative(f,
                 ['item_ctr', 'item_ctr_r', 'item_tb_ctr', 'cand_cnt', 'decay6', 'ui_ctr', 'item_pop',
                  'cosp32', 'cosp64', 'mcos32', 'lr32', 'lr64', 'xcos32', 't3cos32', 'cl_s', 'cc_mean32',
                  'expo_n', 'expo_noclick'],
                 ['cand_cnt', 'cosp32', 'cosp64', 'mcos32', 'lr32', 'lr64', 'cl_s', 'cl_p'])
    f['ev_n_repeat'] = ev((inh | (cntx > 0)).sum(1))
    f['ev_max_lr64'] = ev(np.nanmax(np.where(np.isnan(lrs[64]), -30.0, lrs[64]), axis=1))
    f['ev_max_cosp32'] = ev(np.nanmax(np.where(np.isnan(f['cosp32']), -2.0, f['cosp32']), axis=1))
    f['ev_mean_item_ctr'] = ev(item_ctr.mean(1))
    f['ev_max_item_ctr'] = ev(item_ctr.max(1))

    names = list(f.keys())
    X = np.empty((E * 10, len(names)), np.float32)
    for j, nm in enumerate(names):
        X[:, j] = np.asarray(f[nm], dtype=np.float32).reshape(-1)
    return X, names


# --------------------------------------------------------------------------- pipeline
def run_features(args, cache):
    ucoder, icoder = Coder(), Coder()
    print('Parsing train.csv ...', flush=True)
    Dtr = parse_csv(args.train, True, ucoder, icoder, args.parse_rows)
    print('Parsing evaluation.csv ...', flush=True)
    Dev = parse_csv(args.evaluation, False, ucoder, icoder, args.parse_rows)
    NI, NU = len(icoder.d), len(ucoder.d)
    Etr, Eev = len(Dtr['ts']), len(Dev['ts'])
    print(f'Events: train {Etr:,} | eval {Eev:,} | users {NU:,} | items {NI:,}', flush=True)

    blk = args.block_hours * 3600
    t0 = int(Dtr['ts'].min()) // blk * blk
    bid = ((Dtr['ts'] - t0) // blk).astype(np.int64)
    nb = int(bid.max()) + 1
    cutoff = t0 + nb * blk
    if (Dev['ts'] < cutoff).any():
        print(f'  note: {(Dev["ts"] < cutoff).mean():.1%} of evaluation events are before the inferred cutoff', flush=True)
    bstart = np.searchsorted(bid, np.arange(nb + 1))                 # event index range of every block
    print(f'Blocks: {nb} x {args.block_hours}h from {pd.to_datetime(t0, unit="s")} | cutoff {pd.to_datetime(cutoff, unit="s")}',
          flush=True)
    if nb < 3:
        raise SystemExit('Need at least 3 time blocks (use --block-hours smaller for tiny samples).')
    val_b = nb - 1
    fit_bs = list(range(1, nb - 1))
    # user-balance weight: the official evaluation has ONE event per user, so heavy users are down-weighted
    ukey = Dtr['user'].astype(np.int64) * (nb + 1) + bid
    _, inv, cnts = np.unique(ukey, return_inverse=True, return_counts=True)
    ev_weight = (1.0 / cnts[inv]).astype(np.float32)
    print(f'Fit blocks {fit_bs[0]}..{fit_bs[-1]} | validation block {val_b}', flush=True)

    print('Building click log ...', flush=True)
    log = ClickLog([Dtr, Dev], NU, NI)

    print('Building item tables per block (causal) ...', flush=True)
    tables = [None] * (nb + 1)
    ref = build_tables(log, NI, t0 + nb * blk, args.window, args.min_count, seed=nb)     # evaluation table = reference axes
    tables[nb] = ref
    print(f'  block {nb} (evaluation, reference axes): {ref["n_clicks"]:,} clicks, {int(ref["known"].sum()):,} items embedded',
          flush=True)
    for b in range(nb):
        t_start = t0 + b * blk
        tt = time.perf_counter()
        T = build_tables(log, NI, t_start, args.window, args.min_count, seed=b)
        if not args.no_align:
            align_tables(T, ref)
        tables[b] = T
        print(f'  block {b}: {T["n_clicks"]:,} clicks before start, '
              f'{int(T["known"].sum()):,} items embedded, {time.perf_counter()-tt:.0f}s', flush=True)

    # ---- taste logistic regression, trained on fit blocks only ---------------------------------
    print('Training the taste model (candidate x user-taste products) ...', flush=True)
    rng = np.random.default_rng(1)
    P32, P64, Yl = [], [], []
    for b in fit_bs:
        s_, e_ = int(bstart[b]), int(bstart[b + 1])
        pick = np.flatnonzero(rng.random(e_ - s_) < args.lr_events) + s_
        for i in range(0, len(pick), args.event_chunk):
            p32, p64, yl = collect_lr_rows(Dtr, pick[i:i + args.event_chunk], tables[b], log, args.ext, rng, 0.25)
            P32.append(p32); P64.append(p64); Yl.append(yl)
    P32, P64, Yl = np.concatenate(P32), np.concatenate(P64), np.concatenate(Yl)
    LRW = {32: fit_lr(P32, Yl, 'd32'), 64: fit_lr(P64, Yl, 'd64')}
    del P32, P64, Yl
    gc.collect()
    LRW[16] = None

    print('Building the exact event-stream index ...', flush=True)
    LRW['ei'] = EventIndex([Dtr, Dev], NI)

    print('Training the conditional-logit taste model (softmax over candidates + no-click) ...', flush=True)
    picks = []
    for b in fit_bs:
        s_, e_ = int(bstart[b]), int(bstart[b + 1])
        picks.append((b, np.flatnonzero(rng.random(e_ - s_) < args.cl_events) + s_))
    ntot = sum(len(pk_) for _, pk_ in picks)
    X_cl = z_cl = t_cl = None
    fill = 0
    for b, pk_ in picks:
        for i in range(0, len(pk_), args.event_chunk):
            X_, z_, t_ = collect_cl(Dtr, pk_[i:i + args.event_chunk], tables[b], log, args.ext, LRW['ei'])
            if X_cl is None:
                X_cl = np.empty((ntot,) + X_.shape[1:], np.float32)
                z_cl = np.empty((ntot, z_.shape[1]), np.float32)
                t_cl = np.empty(ntot, np.int64)
            n_ = len(X_)
            X_cl[fill:fill + n_], z_cl[fill:fill + n_], t_cl[fill:fill + n_] = X_, z_, t_
            fill += n_
    LRW['cl'] = fit_cl(X_cl, z_cl, t_cl, args.cl_l2, args.cl_iter)
    del X_cl, z_cl, t_cl
    gc.collect()

    # ---- main pass ---------------------------------------------------------------------------------
    S = State(NI, NU)
    # MEMORY-LEAN: the (large) feature matrices are written straight into disk-backed .npy files chunk by chunk,
    # so there is never a second in-memory copy (v10 ran out of memory in np.concatenate).
    names = None
    f0, f1 = int(bstart[1]), int(bstart[val_b])
    v0, v1 = int(bstart[val_b]), int(bstart[val_b + 1])
    rngn = np.random.default_rng(0)
    Yfit_all = Dtr['Y'][f0:f1].reshape(-1)
    keepf = (Yfit_all == 1) | (rngn.random(len(Yfit_all)) < args.neg_frac)
    n_fit, n_val = int(keepf.sum()), (v1 - v0) * 10
    yfit, yval = Yfit_all[keepf].astype(np.uint8), Dtr['Y'][v0:v1].reshape(-1).astype(np.uint8)
    wfit = np.repeat(ev_weight[f0:f1], 10)[keepf].astype(np.float32)
    wval = np.repeat(ev_weight[v0:v1], 10).astype(np.float32)
    del Yfit_all
    Xfit = Xval = None
    fpos = 0
    tstart = time.perf_counter()
    for b in range(nb):
        s_, e_ = int(bstart[b]), int(bstart[b + 1])
        if b >= 1:
            for a in range(s_, e_, args.event_chunk):
                bb = min(a + args.event_chunk, e_)
                Xc, names = build_chunk(Dtr, a, bb, S, tables[b], log, args.ext, LRW)
                if Xfit is None:
                    Xfit = np.lib.format.open_memmap(cache / 'Xfit.npy', mode='w+', dtype=np.float32,
                                                     shape=(n_fit, len(names)))
                    Xval = np.lib.format.open_memmap(cache / 'Xval.npy', mode='w+', dtype=np.float32,
                                                     shape=(n_val, len(names)))
                if b == val_b:
                    Xval[(a - v0) * 10:(bb - v0) * 10] = Xc
                else:
                    kc_ = keepf[(a - f0) * 10:(bb - f0) * 10]
                    k_ = int(kc_.sum())
                    Xfit[fpos:fpos + k_] = Xc[kc_]
                    fpos += k_
                del Xc
            print(f'  block {b}: {e_-s_:,} events featurised ({time.perf_counter()-tstart:.0f}s)', flush=True)
        # advance the label state AFTER the block (frozen during the block)
        S.item_nr *= args.block_decay; S.item_yr *= args.block_decay
        for a in range(s_, e_, 20000):
            update_state(S, Dtr, a, min(a + 20000, e_), None)
    assert fpos == n_fit, 'fit-row bookkeeping error'
    Xfit.flush(); Xval.flush()
    gc.collect()
    Xev = np.empty((Eev * 10, len(names)), np.float32)
    for a in range(0, Eev, args.event_chunk):
        bb = min(a + args.event_chunk, Eev)
        Xev[a * 10:bb * 10], _ = build_chunk(Dev, a, bb, S, tables[nb], log, args.ext, LRW)
    val_users = Dtr['user'][int(bstart[val_b]):int(bstart[val_b + 1])]
    return dict(Xfit=Xfit, yfit=yfit, wfit=wfit, Xval=Xval, yval=yval, wval=wval, val_users=val_users,
                Xev=Xev, rowid=Dev['rowid'].reshape(-1).astype(str)), names


def save_cache(cache, pack, names):
    for k, v in pack.items():
        if isinstance(v, np.memmap):                  # already written to its .npy file
            v.flush()
            continue
        np.save(cache / f'{k}.npy', v)
    (cache / 'names.json').write_text(json.dumps(names))


def load_cache(cache):
    keys = ('Xfit', 'yfit', 'wfit', 'Xval', 'yval', 'wval', 'val_users', 'Xev', 'rowid')
    big = ('Xfit', 'Xval')                            # memory-mapped (copy-on-write): not loaded into RAM
    return ({k: np.load(cache / f'{k}.npy', mmap_mode='c' if k in big else None) for k in keys},
            json.loads((cache / 'names.json').read_text()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--train', default='train.csv')
    p.add_argument('--evaluation', default='evaluation.csv')
    p.add_argument('--out', default='submission_v10.csv')
    p.add_argument('--cache-dir', default='huawei_cache_v10')
    p.add_argument('--no-align', action='store_true', help='disable the Procrustes alignment of block embeddings')
    p.add_argument('--cross-k', type=int, default=12, help='leading dims used for the bilinear cross terms (0 = off)')
    p.add_argument('--cl-events', type=float, default=0.25, help='share of events used for the conditional-logit taste model')
    p.add_argument('--cl-l2', type=float, default=1e-4)
    p.add_argument('--cl-iter', type=int, default=120)
    p.add_argument('--use-cache', action='store_true', help='reuse saved features (skip the feature build)')
    p.add_argument('--threads', type=int, default=os.cpu_count() or 8)
    p.add_argument('--lr', type=float, default=0.04)
    p.add_argument('--leaves', type=int, default=127)
    p.add_argument('--max-bin', type=int, default=127)
    p.add_argument('--max-trees', type=int, default=3000)
    p.add_argument('--rounds', type=int, default=0, help='skip validation and fit this many rounds')
    p.add_argument('--seeds', type=int, default=2)
    p.add_argument('--refit-scale', type=float, default=1.1)
    p.add_argument('--neg-frac', type=float, default=0.6, help='fraction of negative training rows kept')
    p.add_argument('--event-chunk', type=int, default=2000)
    p.add_argument('--parse-rows', type=int, default=200_000)
    p.add_argument('--block-hours', type=int, default=24)
    p.add_argument('--ext', type=int, default=64, help='max clicks per user log')
    p.add_argument('--window', type=int, default=20, help='co-click window for item embeddings')
    p.add_argument('--min-count', type=int, default=2)
    p.add_argument('--lr-events', type=float, default=0.4, help='share of events used for the taste model')
    p.add_argument('--block-decay', type=float, default=0.6)
    p.add_argument('--weights', action='store_true', help='enable user-balance sample weights (off: no gain in tests)')
    args, _ = p.parse_known_args()
    global CROSS_K
    CROSS_K = args.cross_k

    cache = Path(args.cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    keys = ('Xfit', 'yfit', 'wfit', 'Xval', 'yval', 'wval', 'val_users', 'Xev', 'rowid')
    if args.use_cache and all((cache / f'{k}.npy').exists() for k in keys) and (cache / 'names.json').exists():
        print('Loading cached features ...', flush=True)
        pk, names = load_cache(cache)
    else:
        pk, names = run_features(args, cache)
        save_cache(cache, pk, names)
    Xfit, yfit, Xval, yval = pk['Xfit'], pk['yfit'], pk['Xval'], pk['yval']
    wfit, wval = pk['wfit'], pk['wval']
    if not args.weights:
        wfit, wval = np.ones_like(wfit), np.ones_like(wval)
    wfit = wfit / wfit.mean(); wval = wval / wval.mean()
    print(f'Features: {len(names)} | fit rows {len(yfit):,} (click rate {yfit.mean():.4f}) | '
          f'validation rows {len(yval):,} (click rate {yval.mean():.4f})', flush=True)

    params = dict(objective='binary', metric='auc', learning_rate=args.lr, num_leaves=args.leaves,
                  min_data_in_leaf=200, feature_fraction=0.6, bagging_fraction=0.8, bagging_freq=1,
                  lambda_l2=20.0, max_bin=args.max_bin, num_threads=args.threads, verbosity=-1,
                  seed=7, force_row_wise=True)
    best = args.rounds
    if not best:
        dtr = lgb.Dataset(Xfit, label=yfit.astype(np.float32), weight=wfit, feature_name=names, free_raw_data=False)
        dva = lgb.Dataset(Xval, label=yval.astype(np.float32), weight=wval, reference=dtr, free_raw_data=False)
        print('Fitting validation model ...', flush=True)
        booster = lgb.train(params, dtr, num_boost_round=args.max_trees, valid_sets=[dva], valid_names=['valid'],
                            callbacks=[lgb.early_stopping(60), lgb.log_evaluation(50)])
        best = booster.best_iteration or args.max_trees
        pv = booster.predict(Xval, num_iteration=best)
        _q = np.clip(pv, 1e-7, 1 - 1e-7)
        np.save(cache / 'val_logit.npy', np.log(_q / (1 - _q)))          # used by the neural blend (huawei_nn_v10.py)
        print(f'VALIDATION ROC AUC (last training day, all events)  = {roc_auc_score(yval, pv):.6f}')
        print(f'VALIDATION ROC AUC (user-balanced, weighted)        = {roc_auc_score(yval, pv, sample_weight=wval):.6f}')
        vu = pk['val_users']
        _, first = np.unique(vu, return_index=True)
        rows = (first[:, None] * 10 + np.arange(10)).reshape(-1)
        print(f'VALIDATION ROC AUC (first event per user)           = {roc_auc_score(yval[rows], pv[rows]):.6f}')
        rep = (Xval[:, names.index('cand_in_hist')] > 0) | (Xval[:, names.index('cand_ext_cnt')] > 0)
        if 0 < rep.sum() < len(rep):
            print(f'   repeat rows {roc_auc_score(yval[rep], pv[rep]):.4f} | non-repeat rows '
                  f'{roc_auc_score(yval[~rep], pv[~rep]):.4f}')
        print(f'   conditional-logit probability alone, all validation rows: '
              f'AUC {roc_auc_score(yval, Xval[:, names.index("cl_p")]):.4f}')
        for nm in ('cl_s', 'lr64', 'lr32', 'cosp32'):
            j = names.index(nm)
            m = ~np.isnan(Xval[:, j]) & ~rep
            print(f'   single-feature AUC on non-repeat validation rows: {nm} {roc_auc_score(yval[m], Xval[m, j]):.4f}')
        gain = booster.feature_importance('gain', iteration=best)
        print('Top features by gain:')
        for ix in np.argsort(gain)[::-1][:25]:
            print(f'  {names[ix]:26s} {gain[ix]:14.1f}')
        del dtr, dva, booster
        gc.collect()

    rngf = np.random.default_rng(5)
    kv = (yval == 1) | (rngf.random(len(yval)) < args.neg_frac)
    n0, nk, nf = len(yfit), int(kv.sum()), len(names)
    yall = np.concatenate([yfit, yval[kv]]).astype(np.float32)
    wall = np.concatenate([wfit, wval[kv]]).astype(np.float32)
    # MEMORY-LEAN REFIT (v10 crashed here with "access violation" = out of memory on Windows):
    # drop the in-memory feature copies, then stream the rows back from the cache files into ONE array.
    pk['Xfit'] = pk['Xval'] = None
    del Xfit, Xval
    gc.collect()
    Xall = np.empty((n0 + nk, nf), np.float32)
    mm = np.load(cache / 'Xfit.npy', mmap_mode='r')
    for i in range(0, n0, 500_000):
        j = min(i + 500_000, n0)
        Xall[i:j] = mm[i:j]
    del mm
    mm = np.load(cache / 'Xval.npy', mmap_mode='r')
    kvi = np.flatnonzero(kv)
    for i in range(0, nk, 200_000):
        Xall[n0 + i:n0 + i + 200_000] = mm[kvi[i:i + 200_000]]
    del mm
    gc.collect()
    rounds = max(50, int(best * args.refit_scale))
    print(f'Refitting on fit + validation rows: {rounds} rounds x {args.seeds} seed(s) ...', flush=True)
    dall = lgb.Dataset(Xall, label=yall, weight=wall, feature_name=names, params=dict(params))
    dall.construct()                                  # bin once; the raw float matrix is released afterwards
    del Xall
    gc.collect()
    Xev = pk['Xev']
    logit = np.zeros(len(Xev))

    def write_submission(avg_logit):
        z = avg_logit + np.log(args.neg_frac)         # undo the negative down-sampling (ranking unchanged)
        np.save(cache / 'eval_logit.npy', z)          # used by the neural blend (huawei_nn_v10.py)
        pred = np.clip(1.0 / (1.0 + np.exp(-z)), 0.0, 1.0)
        sub = pd.DataFrame({'rowid': pk['rowid'], 'predicted_probability': pred})
        if sub['rowid'].duplicated().any() or not np.isfinite(pred).all():
            raise ValueError('Submission sanity check failed.')
        sub.to_csv(args.out, index=False, float_format='%.8f')
        print(f'Wrote {len(sub):,} predictions to {Path(args.out).resolve()}', flush=True)

    for s in range(args.seeds):
        m = lgb.train(dict(params, bagging_seed=7 + s, feature_fraction_seed=11 + s), dall, num_boost_round=rounds)
        q = np.clip(m.predict(Xev), 1e-7, 1 - 1e-7)
        logit += np.log(q / (1 - q))
        if s == 0:
            m.save_model(str(cache / 'lightgbm_v10.txt'))
        write_submission(logit / (s + 1))             # a valid file exists after every seed


if __name__ == '__main__':
    main()
