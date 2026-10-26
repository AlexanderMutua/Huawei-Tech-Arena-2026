#!/usr/bin/env python3
"""Huawei TechArena 2026 - V19 Fast Update 1: fast, validation-gated V19 successor.

This is a standalone rewrite of the uploaded V19 model. It retains causal fold/day tables,
conditional logit, supervised matrix factorization and LightGBM; adds supervised-safe
click-transition likelihood features and event-aware AUC postprocessing. It replaces the
per-click Python context loop with a vectorized version and reduces redundant training.
The five-point AUC improvement is an experimental TARGET, NOT an established result.

Usage (uncompressed CSV input):
    python V19_fast_update1.py --train train.csv --evaluation evaluation.csv --out submission_V19_fast_update1.csv --mode both --threads 8
    python V19_fast_update1.py --mode validate --threads 8
    python V19_fast_update1.py --mode submit --threads 8

Use --quality 1 for longer, higher-capacity training, or --mf 0 for fast ablation.

ORIGINAL V19 DOCUMENTATION (retained for attribution/context; its reported AUC was not
measured on this updated script):

    pip install numpy pandas scipy scikit-learn lightgbm torch
    python huawei_v16.py --train train.csv --evaluation evaluation.csv --out submission_v16.csv
    (compressed inputs such as train.csv.zst / evaluation.csv.gz are read directly)

FULL-DATA VALIDATION (fit days 0-5, hold-out = day 6; "first event" = each user's first day-6 event, like
evaluation.csv; v10's comparable local number was 0.8238 on all day-6 events):
    v11 (hybrid tables + conditional-logit + LightGBM)       first event 0.8227 | all events 0.8339
    v16 (v11 + 4-seed supervised MF, day-causal)            first event 0.8279 | all events 0.8390
  Peak RAM 5.3 GB; about 42 min for the validation pass on 2 cores, similar for the submission pass.

PIPELINE
  1. Click log (every click in any history + labelled clicks) and event stream (all events of a user).
  2. Tables per (user fold x day): co-click PPMI-SVD (64 dims) + bag co-click embedding, item statistics and the
     impression residual direction.  A training row sees other users' data before the split + its own user's data
     before its day; hold-out / evaluation rows see all data before the split.
  3. Conditional-logit taste model (softmax over the 10 candidates + "no click").
  4. Supervised history-set MF (ATU recipe: one shared vector per item, user = mean over up to 100 known clicks,
     BCE on impressions + click-log loss with other-click contexts), 4 seeds averaged, trained day-causally:
     the MF that scores day d only sees data before day d (the last --mf-days fit days and the targets).
  5. LightGBM (binary, AUC) on ~136 features incl. event-relative versions, early stopping on the day-6 first
     events, refit on all 7 days, seeds averaged.  The written file is checked against the submission rules.

LEAKAGE RULES: clicks strictly before the event only; a training row's tables / MF never contain its own
user's data at or after its day; evaluation.csv contributes label-free information only.  Two tested leaks
(tables containing the row's own future clicks; warm-starting fold SVDs from the full table) are excluded.
"""
import argparse
import gc
import itertools
import json
import os
import pickle
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import minimize
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import roc_auc_score

try:
    import lightgbm as lgb
except ImportError as exc:
    raise SystemExit('pip install numpy pandas scipy scikit-learn lightgbm') from exc

warnings.filterwarnings('ignore', category=RuntimeWarning)
HL = 20
NAN = np.nan
T0_WEEK = 1737331200          # 2025-01-20 00:00 UTC (start of the training period)


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


# =========================================================================================== parsing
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
    usecols = ['rowid', 'event_id', 'user_id', 'item_id', 'timestamp', 'time_bucket',
               'day_type', 'history_item_ids', 'history_timestamps']
    if labelled:
        usecols.append('clicked')
    dtypes = {c: str for c in ('rowid', 'event_id', 'user_id', 'item_id', 'history_item_ids', 'history_timestamps')}
    chunk_rows -= chunk_rows % 10
    parts = {k: [] for k in ('C', 'Y', 'user', 'ts', 'tb', 'dt', 'Hi', 'Ht', 'rowid')}
    t0, seen = time.perf_counter(), 0
    for df in pd.read_csv(path, usecols=usecols, dtype=dtypes, chunksize=chunk_rows):
        eid = df['event_id'].to_numpy()
        n = len(df)
        if n == 0:
            continue
        if n % 10:
            raise ValueError('Every event must consist of 10 contiguous rows.')
        E = n // 10
        e2 = eid.reshape(E, 10)
        if not (e2 == e2[:, :1]).all():
            raise ValueError('Every event must consist of 10 contiguous rows.')
        parts['C'].append(icoder.encode(df['item_id'].to_numpy()).reshape(E, 10))
        if labelled:
            parts['Y'].append(df['clicked'].to_numpy(np.uint8).reshape(E, 10))
        else:
            parts['rowid'].append(df['rowid'].to_numpy().astype(object).reshape(E, 10))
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
            cols = HL - np.repeat(lens, lens) + pos           # right-aligned: newest click in column 19
            ok = cols >= 0
            Hi[rows[ok], cols[ok]] = flat_items[ok]
            Ht[rows[ok], cols[ok]] = flat_ts[ok]
        parts['Hi'].append(Hi)
        parts['Ht'].append(Ht)
        seen += n
        log(f'  parsed {seen:,} rows from {Path(path).name} ({time.perf_counter() - t0:.0f}s)')
    D = {k: np.concatenate(v) for k, v in parts.items() if v}
    order = np.argsort(D['ts'], kind='stable')
    for k in D:
        D[k] = D[k][order]
    return D


# =========================================================================================== click log
class ClickLog:
    """Every click known from any history (train + evaluation) plus the labelled clicks of the training events.
    De-duplicated on (user, item, minute) and sorted by (user, time)."""

    def __init__(self, Dtr, Dev, NU, NI):
        us, ts, its = [], [], []
        for D in (Dtr, Dev):
            valid = D['Hi'] >= 0
            us.append(np.broadcast_to(D['user'][:, None], D['Hi'].shape)[valid].astype(np.uint64))
            ts.append(D['Ht'][valid].astype(np.uint64))
            its.append(D['Hi'][valid].astype(np.uint64))
        Y = Dtr['Y']
        ev = np.flatnonzero(Y.max(1) > 0)
        us.append(Dtr['user'][ev].astype(np.uint64))
        ts.append(Dtr['ts'][ev].astype(np.uint64))
        its.append(Dtr['C'][ev, Y[ev].argmax(1)].astype(np.uint64))
        u, t, it = np.concatenate(us), np.concatenate(ts), np.concatenate(its)
        bu, bi = max(int(NU).bit_length(), 1), max(int(NI).bit_length(), 1)
        bt = 64 - bu - bi
        assert bt >= 26, 'too many users/items for the packed key'
        tm = t // np.uint64(60)
        key = np.unique((u << np.uint64(bi + bt)) | (it << np.uint64(bt)) | tm)
        u = (key >> np.uint64(bi + bt)).astype(np.int64)
        it = ((key >> np.uint64(bt)) & np.uint64((1 << bi) - 1)).astype(np.int64)
        tm = (key & np.uint64((1 << bt) - 1)).astype(np.int64) * 60
        order = np.lexsort((tm, u))
        self.u, self.t, self.i = u[order], tm[order], it[order].astype(np.int32)
        self.key = self.u * (1 << 32) + self.t
        self.NU, self.NI = NU, NI
        log(f'  click log: {len(self.u):,} unique clicks, {len(np.unique(self.u)):,} users')

    def ext(self, users, ts, L):
        """Up to L most recent clicks of each user strictly before ts (right-aligned, -1 padded)."""
        base = users.astype(np.int64) * (1 << 32)
        end = np.searchsorted(self.key, base + ts, 'left')
        ustart = np.searchsorted(self.key, base, 'left')
        idx = end[:, None] - L + np.arange(L)[None, :]
        valid = idx >= ustart[:, None]
        idc = np.where(valid, idx, 0)
        return np.where(valid, self.i[idc], -1).astype(np.int32), np.where(valid, self.t[idc], 0).astype(np.int64)


# =========================================================================================== event stream
class EventStream:
    """All events (train + evaluation) sorted by (user, time).  Gives, for an event, the user's previous events
    (indices, so that their candidates and - for training events - their labels can be used causally)."""

    def __init__(self, Dtr, Dev, M):
        Etr, Eev = len(Dtr['ts']), len(Dev['ts'])
        self.Etr = Etr
        self.u = np.r_[Dtr['user'], Dev['user']].astype(np.int64)
        self.t = np.r_[Dtr['ts'], Dev['ts']].astype(np.int64)
        self.C = np.r_[Dtr['C'], Dev['C']]
        self.Y = np.r_[Dtr['Y'], np.zeros_like(Dev['C'], dtype=np.uint8)]
        self.lab = np.r_[np.ones(Etr, bool), np.zeros(Eev, bool)]
        self.order = np.lexsort((self.t, self.u))
        self.pos = np.empty_like(self.order)
        self.pos[self.order] = np.arange(len(self.order))
        self.su = self.u[self.order]
        self.st = self.t[self.order]
        self.ustart = np.searchsorted(self.su, self.su, 'left')
        self.skey = self.su * (1 << 32) + self.st
        cf = ((self.Y.max(1) > 0) & self.lab)[self.order].astype(np.int64)
        self.csum_clk = np.r_[0, np.cumsum(cf)]
        self.csum_lab = np.r_[0, np.cumsum(self.lab[self.order].astype(np.int64))]
        self.M = M

    def prev(self, gidx):
        """Global event indices -> (E,M) indices of the M previous events of the same user (-1 padded), oldest first.
        'Previous' = strictly earlier timestamp."""
        p = self.pos[gidx]
        u = self.su[p]
        t = self.st[p]
        first_same_t = np.searchsorted(self.skey, u * (1 << 32) + t, 'left')
        start = self.ustart[p]
        idx = first_same_t[:, None] - self.M + np.arange(self.M)[None, :]
        ok = idx >= start[:, None]
        self.last_counts = (self.csum_clk[first_same_t] - self.csum_clk[start],
                            self.csum_lab[first_same_t] - self.csum_lab[start])
        return np.where(ok, self.order[np.where(ok, idx, 0)], -1), (first_same_t - start)


# =========================================================================================== tables
def _ppmi_svd_from_counts(M, keep, NI, dim, seed, cds, n_iter, V0=None, warm_iter=2, return_V=False):
    Z = np.zeros((NI, dim), np.float32)
    known = np.zeros(NI, bool)
    if M is None or M.nnz == 0 or keep.sum() < dim + 2:
        return (Z, known, np.zeros((NI, dim), np.float32)) if return_V else (Z, known)
    rs = np.asarray(M.sum(1)).ravel().astype(np.float64)
    cs = np.asarray(M.sum(0)).ravel().astype(np.float64) ** cds
    Mc = M.tocoo()
    pmi = np.log(Mc.data.astype(np.float64) * cs.sum() / (rs[Mc.row] * cs[Mc.col]))
    pos = pmi > 0
    P = sp.csr_matrix((pmi[pos].astype(np.float32), (Mc.row[pos], Mc.col[pos])), shape=(NI, NI))
    del Mc, pmi
    if V0 is None:
        svd = TruncatedSVD(n_components=dim, n_iter=n_iter, random_state=seed)
        Zs = svd.fit_transform(P) / np.sqrt(np.maximum(svd.singular_values_, 1e-6))
        V = svd.components_.T.astype(np.float32)
    else:
        # warm start: a few subspace iterations from the reference table's singular vectors (the fold / block
        # tables differ from the reference by a small share of the clicks, so this converges in 2 steps)
        Q = np.linalg.qr(P @ V0)[0].astype(np.float32)
        for _ in range(warm_iter):
            Q = np.linalg.qr(P @ np.linalg.qr(P.T @ Q)[0].astype(np.float32))[0].astype(np.float32)
        Bm = (P.T @ Q).T                                    # (dim, NI) = Q^T P
        Ub, s, Vt = np.linalg.svd(Bm.astype(np.float64), full_matrices=False)
        Zs = (Q @ Ub.astype(np.float32)) * np.sqrt(np.maximum(s, 1e-6)).astype(np.float32)[None, :]
        V = Vt.T.astype(np.float32)
    known = (np.linalg.norm(Zs, axis=1) > 1e-6) & keep
    Z[known] = Zs[known]
    return (Z, known, V) if return_V else (Z, known)


def ppmi_svd(u, i, NI, window, min_count, dim, seed, cds=1.0, n_iter=7, **kw):
    """Co-click PPMI (pairs of clicks of the same user at most `window` positions apart) -> truncated SVD.
    u, i must be sorted by (user, time).  All lags are collected first and summed in ONE sparse build."""
    cnt = np.bincount(i, minlength=NI)
    keep = cnt >= min_count
    A, B = [], []
    n = len(i)
    for lag in range(1, window + 1):
        if n <= lag:
            break
        ok = (u[lag:] == u[:-lag]) & keep[i[lag:]] & keep[i[:-lag]] & (i[lag:] != i[:-lag])
        A.append(i[:-lag][ok].astype(np.int32))
        B.append(i[lag:][ok].astype(np.int32))
    if not A or sum(len(x) for x in A) == 0:
        return _ppmi_svd_from_counts(None, keep, NI, dim, seed, cds, n_iter, **kw)
    A = np.concatenate(A)
    B = np.concatenate(B)
    M = sp.csr_matrix((np.ones(len(A), np.float32), (A, B)), shape=(NI, NI))
    del A, B
    M = (M + M.T).tocsr()
    return _ppmi_svd_from_counts(M, keep, NI, dim, seed, cds, n_iter, **kw)


def ppmi_svd_bag(u, i, NU, NI, min_count, dim, seed, cds=1.0, n_iter=7, user_pow=0.5, **kw):
    """Co-click PPMI over ALL pairs of clicks of a user (order-free 'bag' context, as the simulator treats a
    history as a set), each user's pairs down-weighted by n_user^-user_pow -> truncated SVD."""
    cnt = np.bincount(i, minlength=NI)
    keep = cnt >= min_count
    X = sp.csr_matrix((np.ones(len(u), np.float32), (u, i)), shape=(NU, NI))
    X.data[:] = 1.0
    X = sp.diags(keep.astype(np.float32)) @ X.T          # items x users
    nu = np.asarray((X > 0).sum(0)).ravel()
    X = (X @ sp.diags((np.maximum(nu, 1) ** -user_pow).astype(np.float32))).tocsr()
    M = (X @ X.T).tocsr()
    M.setdiag(0)
    M.eliminate_zeros()
    return _ppmi_svd_from_counts(M, keep, NI, dim, seed, cds, n_iter, **kw)


def nested_normalise(Z, dims):
    out = {}
    for d in dims:
        Zd = Z[:, :d]
        out[d] = (Zd / (np.linalg.norm(Zd, axis=1, keepdims=True) + 1e-9)).astype(np.float32)
    return out


def procrustes(Z, R, mask):
    if mask.sum() < 200:
        return Z
    U, _, Vt = np.linalg.svd(Z[mask].astype(np.float64).T @ R[mask].astype(np.float64))
    return (Z.astype(np.float64) @ (U @ Vt)).astype(np.float32)


class TableSet:
    """Everything that is computed from OTHER users' data: embeddings + item statistics.
    One TableSet per fold (training rows of that fold) and one 'full' TableSet (hold-out / evaluation rows)."""


def build_tables(args, log_, Dtr, cmask, emask, t_split, NI, ref=None, seed=0):
    """cmask: which click-log entries may be used; emask: which labelled training events may be used."""
    T = TableSet()
    uu, ii, tt = log_.u[cmask], log_.i[cmask], log_.t[cmask]
    T.n_clicks = int(cmask.sum())
    T.clk = np.bincount(ii, minlength=NI).astype(np.float32)
    hr = (tt % 86400) // 21600
    T.clk_tb = np.bincount(ii * 4 + hr, minlength=NI * 4).reshape(NI, 4).astype(np.float32)
    # embeddings
    # NOTE: every table is computed from scratch.  Warm-starting the SVD of a fold/block table from the full
    # table's singular vectors was tested and LEAKS (the full table contains the row's own future clicks):
    # in-sample NLL 1.844 -> 1.786 while the hold-out AUC fell 0.760 -> 0.740.
    kw = dict(return_V=True)
    Z, known, T.V = ppmi_svd(uu, ii, NI, args.window, args.min_count, args.dim, seed, cds=args.cds, n_iter=args.svd_iters, **kw)
    if ref is not None:
        Z = procrustes(Z, ref.Z, known & ref.known)
    T.Z, T.known = Z, known
    T.E = nested_normalise(Z, (16, 32, 64) if args.dim >= 64 else (args.dim,))
    for d in T.E:
        T.E[d][~known] = 0.0
    if args.bag_emb:
        kw2 = dict(return_V=True)
        Z2, known2, T.V2 = ppmi_svd_bag(uu, ii, log_.NU, NI, args.min_count, 32, seed + 101, cds=args.cds, n_iter=args.svd_iters, **kw2)
        if ref is not None:
            Z2 = procrustes(Z2, ref.Z2, known2 & ref.known2)
        T.Z2, T.known2 = Z2, known2
        T.E2 = nested_normalise(Z2, (32,))[32]
        T.E2[~known2] = 0.0
    # Click-transition pairs from split-safe history. We use up to 3 earlier clicks
    # to predict the next clicked item, weighted by temporal proximity in sequence.
    # This captures local structure that an order-free bag/SVD cannot express.
    if args.transitions:
        pairkeys, weights = [], []
        for lag, wt in ((1, 1.0), (2, 0.55), (3, 0.30)):
            if len(ii) <= lag:
                continue
            ok = uu[lag:] == uu[:-lag]
            if not np.any(ok):
                continue
            pairkeys.append(ii[:-lag][ok].astype(np.int64) * NI + ii[lag:][ok].astype(np.int64))
            weights.append(np.full(int(ok.sum()), wt, dtype=np.float32))
        if pairkeys:
            key = np.concatenate(pairkeys)
            wt = np.concatenate(weights)
            T.transition_key, inv = np.unique(key, return_inverse=True)
            T.transition_cnt = np.bincount(inv, weights=wt).astype(np.float32)
            T.transition_source = np.bincount((T.transition_key // NI).astype(np.int32),
                weights=T.transition_cnt, minlength=NI).astype(np.float32)
            del key, wt, inv
        else:
            T.transition_key = np.empty(0, np.int64)
            T.transition_cnt = np.empty(0, np.float32)
            T.transition_source = np.zeros(NI, np.float32)
    # impression statistics of labelled training events
    em = emask
    Cs = Dtr['C'][em].astype(np.int64).reshape(-1)
    Ys = Dtr['Y'][em].reshape(-1).astype(np.float64)
    tbs = np.repeat(Dtr['tb'][em].astype(np.int64), 10)
    age = np.repeat((t_split - Dtr['ts'][em]) / 86400.0, 10)
    w = np.exp(-age / args.ctr_tau)
    T.imp = np.bincount(Cs, minlength=NI).astype(np.float32)
    T.iclk = np.bincount(Cs, weights=Ys, minlength=NI).astype(np.float32)
    T.imp_w = np.bincount(Cs, weights=w, minlength=NI).astype(np.float32)
    T.iclk_w = np.bincount(Cs, weights=w * Ys, minlength=NI).astype(np.float32)
    T.imp_tb = np.bincount(Cs * 4 + tbs, minlength=NI * 4).reshape(NI, 4).astype(np.float32)
    T.iclk_tb = np.bincount(Cs * 4 + tbs, weights=Ys, minlength=NI * 4).reshape(NI, 4).astype(np.float32)
    T.g_ctr = float((Ys.sum() + 1.0) / (len(Ys) + 16.0)) if len(Ys) else 0.063
    # "who clicks this item, compared with whom it is shown to": sum over the item's impressions of
    # (clicked - item click rate) x (normalised taste vector of the user at that time) -> a per-item direction
    # (a one-step, closed-form version of a supervised matrix-factorisation update; uses the impressions'
    # non-clicks, which the co-click embedding never sees)
    d0 = 32 if 32 in T.E else max(T.E)
    Hs = Dtr['Hi'][em]
    hv = (Hs >= 0) & T.known[np.where(Hs >= 0, Hs, 0)]
    Ah = sp.csr_matrix((np.ones(int(hv.sum()), np.float32), (np.repeat(np.arange(len(Hs)), hv.sum(1)), Hs[hv])),
                       shape=(len(Hs), NI))
    Uv = Ah @ T.E[d0]
    Uv /= (np.linalg.norm(Uv, axis=1, keepdims=True) + 1e-9)
    ctr_i = (T.iclk + 1.0 * T.g_ctr) / (T.imp + 1.0)
    rr = np.repeat(np.arange(len(Hs)), 10)
    R = sp.csr_matrix(((Ys - ctr_i[Cs]).astype(np.float32), (Cs, rr)), shape=(NI, len(Hs)))
    if args.resid_mode == 'ridge':
        # per-item ridge regression of (click - item rate) on the shown users' taste vectors: whitens the
        # recommender's selection bias (candidates are mildly personalised)
        dr = min(args.resid_dim, Uv.shape[1])
        Ur = Uv[:, :dr]
        Bv = (R @ Ur).astype(np.float64)
        Sc = np.zeros((NI, dr * dr))
        R1 = sp.csr_matrix((np.ones(len(Cs), np.float32), (Cs, rr)), shape=(NI, len(Hs)))
        for i0 in range(0, len(Hs), 40_000):
            Ub = Ur[i0:i0 + 40_000]
            Sc += R1[:, i0:i0 + 40_000] @ (Ub[:, :, None] * Ub[:, None, :]).reshape(len(Ub), dr * dr)
        Sc = Sc.reshape(NI, dr, dr) + args.resid_lam * np.eye(dr)[None] / dr
        Q = np.linalg.solve(Sc, Bv[:, :, None])[:, :, 0]
        T.G = np.zeros((NI, Uv.shape[1]), np.float32)
        T.G[:, :dr] = (Q / 10.0).astype(np.float32)
        del R1, Sc, Bv, Q
    else:
        T.G = ((R @ Uv) / (T.imp[:, None] + args.resid_lam)).astype(np.float32)
    del Ah, Uv, R, Hs, hv
    T.g_ctr_w = float((T.iclk_w.sum() + 1.0) / (T.imp_w.sum() + 16.0)) if len(Ys) else 0.063
    T.n_imp = int(len(Cs))
    if ref is not None:
        T.Z = T.Z2 = T.V = T.V2 = None        # only the normalised (aligned) tables are needed from here on
        # a fold table sees (K-1)/K of the users: rescale its counts so that they match the full table in expectation
        sc = ref.n_clicks / max(T.n_clicks, 1)
        T.clk *= sc
        T.clk_tb *= sc
        si = ref.n_imp / max(T.n_imp, 1)
        for nm in ('imp', 'iclk', 'imp_w', 'iclk_w', 'imp_tb', 'iclk_tb'):
            setattr(T, nm, getattr(T, nm) * si)
    return T


# =========================================================================================== taste model (conditional logit)
CROSS_K = 10


def transition_count(Tb, source, dest, n_items):
    """Vectorized exact sparse transition lookup; zero for unseen pairs."""
    keys = getattr(Tb, 'transition_key', None)
    if keys is None or len(keys) == 0:
        return np.zeros(dest.shape, np.float32)
    valid = source >= 0
    q = np.maximum(source.astype(np.int64), 0) * n_items + dest.astype(np.int64)
    idx = np.searchsorted(keys, q)
    idx0 = np.minimum(idx, len(keys)-1)
    return np.where(valid & (idx < len(keys)) & (keys[idx0] == q),
                    Tb.transition_cnt[idx0], 0.0).astype(np.float32)


def event_adjust(p, n_events, exponent):
    """Adjust cross-event AUC while retaining within-event candidate ordering."""
    a = np.clip(np.asarray(p).reshape(n_events, 10), 1e-8, 1-1e-8)
    if exponent == 0.0:
        return a.reshape(-1).copy()
    denom = (0.15 + a.sum(axis=1, keepdims=True)) ** exponent
    return np.clip(a / denom, 1e-9, 1.0).reshape(-1)


def cl_design(Tb, C, resid, ok32, pn32, pn64, ce32, ce64, cntx, rep_decay, xn, negsim, z_hlen, z_known):
    prods = [ce32 * pn32 * ok32[:, :, None], ce64 * pn64 * ok32[:, :, None]]
    if CROSS_K:
        k = CROSS_K
        prods.append((ce32[:, :, :k, None] * pn32[:, :, None, :k] * ok32[:, :, None, None]).reshape(C.shape[0], 10, k * k))
    ex = np.stack([(~ok32).astype(np.float32), (cntx > 0).astype(np.float32), np.log1p(cntx).astype(np.float32),
                   rep_decay.astype(np.float32), np.log1p(Tb.clk[C]).astype(np.float32),
                   np.log1p(xn).astype(np.float32), np.log1p(np.maximum(xn - cntx, 0)).astype(np.float32),
                   np.nan_to_num(negsim, nan=0.0).astype(np.float32), np.isnan(negsim).astype(np.float32),
                   np.nan_to_num(resid, nan=0.0).astype(np.float32)], axis=2)
    X = np.concatenate([p.astype(np.float32) for p in prods] + [ce32.astype(np.float32), ex], axis=2)
    z = np.stack([z_hlen, z_known], axis=1).astype(np.float32)
    return X, z


def fit_cl(X, z, tgt, lam, maxiter):
    E, J, F = X.shape
    Xm = X.reshape(-1, F)
    s1, s2 = np.zeros(F), np.zeros(F)
    for i in range(0, len(Xm), 500_000):
        c = Xm[i:i + 500_000].astype(np.float64)
        s1 += c.sum(0)
        s2 += (c * c).sum(0)
    mu = s1 / len(Xm)
    sd = np.sqrt(np.maximum(s2 / len(Xm) - mu ** 2, 0.0)) + 1e-6
    for i in range(0, len(Xm), 500_000):
        Xm[i:i + 500_000] -= mu.astype(np.float32)
        Xm[i:i + 500_000] /= sd.astype(np.float32)
    zmu, zsd = z.mean(0).astype(np.float64), z.std(0).astype(np.float64) + 1e-6
    zs = ((z - zmu) / zsd).astype(np.float64)
    Z = zs.shape[1]
    rows = np.arange(E)
    is0 = tgt == J
    tc = np.minimum(tgt, J - 1)
    nz = ~is0

    def fg(th):
        w = th[:F].astype(np.float32)
        a, n0 = th[F:F + Z], th[F + Z]
        s = np.empty(E * J)
        for i in range(0, len(Xm), 1_000_000):
            s[i:i + 1_000_000] = Xm[i:i + 1_000_000] @ w
        s = s.reshape(E, J)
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
        for i in range(0, len(Xm), 1_000_000):
            dw += (g32[i:i + 1_000_000] @ Xm[i:i + 1_000_000]).astype(np.float64)
        dw = dw / E + lam * th[:F]
        return loss, np.concatenate([dw, zs.T @ g0 / E, [g0.mean()]])

    th0 = np.zeros(F + Z + 1)
    th0[-1] = np.log(max(is0.mean(), 1e-3) / max(1 - is0.mean(), 1e-3))
    res = minimize(fg, th0, jac=True, method='L-BFGS-B', options=dict(maxiter=maxiter, ftol=1e-10, gtol=1e-7))
    log(f'  conditional-logit taste model: {E:,} events, {F} weights, {res.nit} iterations, NLL {res.fun:.4f}')
    return dict(mu=mu.astype(np.float32), sd=sd.astype(np.float32), zmu=zmu, zsd=zsd,
                w=res.x[:F].astype(np.float32), a=res.x[F:F + Z], n0=float(res.x[F + Z]))


def apply_cl(W, X, z):
    E, J, F = X.shape
    s = (((X.reshape(-1, F) - W['mu']) / W['sd']) @ W['w']).reshape(E, J).astype(np.float64)
    s0 = ((z - W['zmu']) / W['zsd']) @ W['a'] + W['n0']
    m = np.maximum(s.max(1), s0)
    lse = m + np.log(np.exp(s - m[:, None]).sum(1) + np.exp(s0 - m))
    return s, s0, lse


# =========================================================================================== features
def add_relative(f, dm_names, rk_names, sh_names):
    for n in dm_names:
        a = f[n].astype(np.float64)
        f[n + '_dm'] = a - np.nanmean(a, axis=1, keepdims=True)
        f[n + '_gap'] = a - np.nanmax(a, axis=1, keepdims=True)
    for n in rk_names:
        a = f[n].astype(np.float64)
        a0 = np.where(np.isnan(a), -1e18, a)
        rk = (-a0).argsort(1, kind='stable').argsort(1) + 1.0
        f[n + '_rk'] = np.where(np.isnan(a).all(1, keepdims=True), NAN, rk)
    for n in sh_names:
        a = np.nan_to_num(f[n].astype(np.float64), nan=-30.0)
        e = np.exp(a - a.max(1, keepdims=True))
        f[n + '_sh'] = e / e.sum(1, keepdims=True)


class Ctx:
    """Shared, read-only objects used by the feature builder."""
    pass


def chunk_core(cx, D, idx, gidx, Tb, need_cl_design=False):
    """Everything that is needed by both the conditional-logit design matrix and the LightGBM features."""
    C = D['C'][idx].astype(np.int64)
    u = D['user'][idx].astype(np.int64)
    ts = D['ts'][idx].astype(np.int64)
    E = len(idx)
    k = Ctx()
    k.C, k.u, k.ts, k.E = C, u, ts, E
    # full click log of the user (strictly before the event)
    XI, XT = cx.log.ext(u, ts, cx.L)
    xvalid = XI >= 0
    XIz = np.where(xvalid, XI, 0)
    k.XI, k.XT, k.xvalid, k.XIz = XI, XT, xvalid, XIz
    k.xlen = xvalid.sum(1)
    matchX = (C[:, :, None] == XI[:, None, :]) & xvalid[:, None, :]
    k.matchX = matchX
    k.cntx = matchX.sum(2)
    xdth = np.where(xvalid, np.maximum(ts[:, None] - XT, 0), 0) / 3600.0
    k.xdth = xdth
    k.rep_decay = (matchX * np.exp(-xdth / 24.0)[:, None, :]).sum(2)
    # previous events of the user (label-aware for training events)
    P, nprev = cx.stream.prev(gidx)
    k.nprev = nprev.astype(np.float64)
    k.n_clk_all, k.n_lab_all = (x.astype(np.float64) for x in cx.stream.last_counts)
    pv = P >= 0
    Pz = np.where(pv, P, 0)
    PC = np.where(pv[:, :, None], cx.stream.C[Pz], -1)            # (E,M,10)
    PY = np.where(pv[:, :, None], cx.stream.Y[Pz], 0)
    PL = np.where(pv, cx.stream.lab[Pz], False)
    PT = np.where(pv, cx.stream.t[Pz], 0)
    k.P, k.pv, k.PC, k.PY, k.PL, k.PT = P, pv, PC, PY, PL, PT
    shown = (C[:, :, None, None] == PC[:, None, :, :])               # (E,10,M,10)
    shown_ev = shown.any(3)                                           # (E,10,M)
    clicked_ev = (shown & (PY[:, None, :, :] == 1)).any(3)
    k.xn = shown_ev.sum(2).astype(np.float64)                        # times this item was shown before (event stream)
    k.ui_clk = clicked_ev.sum(2).astype(np.float64)                  # times clicked in those events (labels)
    k.ui_lab = (shown_ev & PL[:, None, :]).sum(2).astype(np.float64)  # shown in labelled events
    lastshown = np.where(shown_ev, PT[:, None, :], -1).max(2)
    k.expo_last_h = np.where(lastshown > 0, (ts[:, None] - lastshown) / 3600.0, NAN)
    # taste vectors (table Tb)
    known = Tb.known
    um = xvalid & known[XIz]
    k.um = um
    k.nknown = um.sum(1)
    kc = known[C]
    k.kc = kc
    cntk = (matchX & um[:, None, :]).sum(2)
    nused = um.sum(1)[:, None] - cntk
    k.nused = nused
    k.pool, k.ce, k.npool = {}, {}, {}
    A = sp.csr_matrix((np.ones(int(um.sum()), np.float32), (np.repeat(np.arange(E), um.sum(1)), XI[um])),
                      shape=(E, cx.NI))
    for d, Ed in Tb.E.items():
        S_pool = A @ Ed                                               # (E,d)
        ce = Ed[C]
        pool = S_pool[:, None, :] - cntk[:, :, None].astype(np.float32) * ce
        npool = np.sqrt((pool ** 2).sum(2))
        k.pool[d], k.ce[d], k.npool[d] = pool, ce, npool
    k.ok = kc & (nused > 0) & (k.npool[32 if 32 in Tb.E else max(Tb.E)] > 1e-6)
    # negative taste: items shown in previous labelled events and not clicked
    neg = (PY == 0) & (PC >= 0) & PL[:, :, None]
    nm = neg.reshape(E, -1)
    pcf = PC.reshape(E, -1)
    rr = np.repeat(np.arange(E), nm.sum(1))
    cc = pcf[nm]
    okn = known[cc]
    An = sp.csr_matrix((np.ones(okn.sum(), np.float32), (rr[okn], cc[okn])), shape=(E, cx.NI))
    d0 = 32 if 32 in Tb.E else max(Tb.E)
    Sn = An @ Tb.E[d0]
    nn = np.asarray(An.sum(1)).ravel()
    k.nneg = nn
    negv = Sn / (np.linalg.norm(Sn, axis=1, keepdims=True) + 1e-9)
    k.negsim = np.where((nn[:, None] > 0) & kc, np.einsum('ecd,ed->ec', k.ce[d0], negv), NAN)
    pn = k.pool[d0] / (k.npool[d0][:, :, None] + 1e-9)
    k.resid = np.where(k.ok, (Tb.G[C] * pn).sum(2) * 10.0, NAN)
    if need_cl_design:
        d1, d2 = (32, 64) if 64 in Tb.E else (d0, d0)
        pn32 = k.pool[d1] / (k.npool[d1][:, :, None] + 1e-9)
        pn64 = k.pool[d2] / (k.npool[d2][:, :, None] + 1e-9)
        k.Xcl, k.zcl = cl_design(Tb, C, k.resid, k.ok, pn32, pn64, k.ce[d1], k.ce[d2], k.cntx, k.rep_decay, k.xn,
                                 k.negsim, np.log1p(k.xlen), np.log1p(k.nknown))
    return k


def build_chunk(cx, D, idx, gidx, Tb, CLW, fit_rows=False):
    k = chunk_core(cx, D, idx, gidx, Tb, need_cl_design=True)
    C, u, ts, E = k.C, k.u, k.ts, k.E
    tb = D['tb'][idx].astype(np.int64)
    dtp = D['dt'][idx].astype(np.int64)
    Hi, Ht = D['Hi'][idx], D['Ht'][idx]
    valid = Hi >= 0
    hlen = valid.sum(1)
    has = hlen > 0
    dth = np.where(valid, np.maximum(ts[:, None] - Ht, 0), 0).astype(np.float64) / 3600.0
    f = {}

    def ev(x):
        return np.broadcast_to(np.asarray(x, dtype=np.float64)[:, None], (E, 10))

    # ---- context
    hrs = (ts % 86400) / 3600.0
    ang = 2 * np.pi * hrs / 24
    f['hour'] = ev(hrs)
    f['time_bucket'] = ev(tb)
    f['day_type'] = ev(dtp)
    # ---- own 20-click history
    Hs = np.sort(np.where(valid, Hi, -1), axis=1)
    nun = ((Hs[:, 1:] != Hs[:, :-1]) & (Hs[:, 1:] >= 0)).sum(1) + (Hs[:, 0] >= 0)
    last_h = np.where(has, dth[:, -1], NAN)
    first_h = np.where(has, np.where(valid, dth, -1).max(1), NAN)
    mean_gap = np.where(hlen > 1, (first_h - last_h) / np.maximum(hlen - 1, 1), NAN)
    f['hist_len'] = ev(hlen)
    f['hist_unique_ratio'] = ev(np.where(has, nun / np.maximum(hlen, 1), NAN))
    f['since_last_click_h'] = ev(last_h)
    f['hist_span_h'] = ev(first_h - last_h)
    for w in (1, 6, 24, 72):
        f[f'clicks_{w}h'] = ev(((dth <= w) & valid).sum(1))
    f['mean_gap_h'] = ev(mean_gap)
    f['overdue_ratio'] = ev(last_h / (mean_gap + 0.05))
    f['last_gap_h'] = ev(np.where(hlen > 1, (Ht[:, -1] - Ht[:, -2]) / 3600.0, NAN))
    hang = 2 * np.pi * ((Ht % 86400) / 86400.0)
    cxh = (np.cos(hang) * valid).sum(1) / np.maximum(hlen, 1)
    syh = (np.sin(hang) * valid).sum(1) / np.maximum(hlen, 1)
    f['hist_hour_align'] = ev(np.where(has, cxh * np.cos(ang) + syh * np.sin(ang), NAN))
    f['hist_hour_conc'] = ev(np.where(has, np.hypot(cxh, syh), NAN))
    # ---- candidate vs own history (repeat clicks)
    match = (C[:, :, None] == Hi[:, None, :]) & valid[:, None, :]
    cnt = match.sum(2)
    inh = cnt > 0
    rank_arr = np.arange(HL - 1, -1, -1)[None, None, :]
    f['cand_cnt'] = cnt.astype(np.float64)
    f['cand_last_rank'] = np.where(inh, np.where(match, rank_arr, 99).min(2), NAN)
    since_last = np.where(inh, np.where(match, dth[:, None, :], np.inf).min(2), NAN)
    f['cand_since_last_h'] = since_last
    f['cand_since_first_h'] = np.where(inh, np.where(match, dth[:, None, :], -np.inf).max(2), NAN)
    f['cand_overdue'] = since_last / (mean_gap[:, None] + 0.05)
    f['decay6'] = (match * np.exp(-dth / 6.0)[:, None, :]).sum(2)
    f['decay48'] = (match * np.exp(-dth / 48.0)[:, None, :]).sum(2)
    # ---- full click log of the user
    f['ext_len'] = ev(k.xlen)
    f['ext_extra'] = ev(k.xlen - hlen)
    f['cand_ext_cnt'] = k.cntx.astype(np.float64)
    f['cand_ext_frac'] = np.where(k.xlen[:, None] > 0, k.cntx / np.maximum(k.xlen, 1)[:, None], NAN)
    f['cand_ext_since_last_h'] = np.where(k.cntx > 0, np.where(k.matchX, k.xdth[:, None, :], np.inf).min(2), NAN)
    f['rep_decay24'] = k.rep_decay
    f['ext_span_h'] = ev(np.where(k.xlen > 0, np.where(k.xvalid, k.xdth, 0).max(1), NAN))
    # ---- previous events of the user (causal, exact)
    pv, PY, PL, PT = k.pv, k.PY, k.PL, k.PT
    nprev = k.nprev
    lab_ev = pv & PL
    n_lab = lab_ev.sum(1)
    n_clk_ev = ((PY.max(2) > 0) & lab_ev).sum(1)
    f['user_prev_events'] = ev(nprev)
    f['user_prev_lab_events'] = ev(n_lab)
    f['user_ev_ctr'] = ev((n_clk_ev + 0.63 * 3) / (n_lab + 3))
    f['user_lab_events_all'] = ev(k.n_lab_all)
    f['user_clk_events_all'] = ev(k.n_clk_all)
    f['user_ev_ctr_all'] = ev((k.n_clk_all + 0.63 * 4) / (k.n_lab_all + 4))
    f['user_ev_noclk_all'] = ev(k.n_lab_all - k.n_clk_all)
    clk_ev = (PY.max(2) > 0) & lab_ev
    r = clk_ev[:, ::-1]
    f['user_noclick_streak'] = ev(np.where(r.any(1), r.argmax(1), n_lab).astype(np.float64))
    lastev = np.where(pv, PT, -1).max(1)
    f['since_prev_event_h'] = ev(np.where(lastev > 0, (ts - lastev) / 3600.0, NAN))
    f['events_24h'] = ev((pv & (PT >= (ts - 86400)[:, None])).sum(1))
    f['expo_n'] = k.xn
    f['expo_last_h'] = k.expo_last_h
    f['expo_noclick'] = np.maximum(k.xn - k.ui_clk, 0)
    f['expo_frac'] = np.where(nprev[:, None] > 0, k.xn / np.maximum(np.minimum(nprev, cx.stream.M), 1)[:, None], NAN)
    f['ui_clk'] = k.ui_clk
    f['ui_ctr'] = (k.ui_clk + 0.3) / (k.ui_lab + 2.0)
    f['ev_expo_any'] = ev((k.xn > 0).sum(1))
    f['nneg'] = ev(k.nneg)
    f['negsim32'] = k.negsim
    f['imp_resid'] = k.resid
    f['imp_resid_norm'] = np.linalg.norm(Tb.G[C], axis=2)
    # ---- item statistics from other users (out-of-fold / before the split)
    g, gw = Tb.g_ctr, Tb.g_ctr_w
    imp, icl = Tb.imp[C], Tb.iclk[C]
    item_ctr = (icl + 30 * g) / (imp + 30)
    f['item_log_imp'] = np.log1p(imp)
    f['item_ctr'] = item_ctr
    f['item_ctr_w'] = (Tb.iclk_w[C] + 20 * gw) / (Tb.imp_w[C] + 20)
    f['item_tb_ctr'] = (Tb.iclk_tb[C, tb[:, None]] + 20 * item_ctr) / (Tb.imp_tb[C, tb[:, None]] + 20)
    f['item_log_clk'] = np.log1p(Tb.clk[C])
    tend = np.minimum(ts, cx.t_split)
    for wh in (6, 24, 72):
        f[f'item_pop{wh}h'] = np.log1p(cx.pop_window(C, tend, wh * 3600))
    f['item_pop_trend'] = f['item_pop24h'] - np.log1p(cx.pop_window(C, tend - 86400, 2 * 86400) / 2.0)
    f['item_tb_share'] = (Tb.clk_tb[C, tb[:, None]] + 1) / (Tb.clk[C] + 4)
    f['item_click_per_imp'] = np.log1p(Tb.clk[C]) - np.log1p(imp)
    f['item_glob_expo'] = np.log1p(cx.item_expo[C])
    # ---- taste
    ok = k.ok
    f['n_known_log'] = ev(k.nknown)
    f['cand_emb_known'] = k.kc.astype(np.float64)
    for d in sorted(Tb.E):
        pool, ce, npool = k.pool[d], k.ce[d], k.npool[d]
        f[f'cosp{d}'] = np.where(ok, (ce * pool).sum(2) / (npool + 1e-9), NAN)
    d0 = 32 if 32 in Tb.E else max(Tb.E)
    ce = k.ce[d0]
    f['pool_conc'] = np.where(ok, k.npool[d0] / np.maximum(k.nused, 1), NAN)
    he = Tb.E[d0][k.XIz]
    sims = np.einsum('ecd,eld->ecl', ce, he)
    mm = k.um[:, None, :] & ~k.matchX & k.kc[:, :, None]
    mc = mm.sum(2)
    anym = mc > 0
    f['xcos'] = np.where(anym, np.where(mm, sims, -2.0).max(2), NAN)
    tv = np.sort(np.where(mm, sims, -2.0), axis=2)[:, :, -3:]
    tm = tv > -2.0
    f['t3cos'] = np.where(tm.any(2), (tv * tm).sum(2) / np.maximum(tm.sum(2), 1), NAN)
    m5 = mm.copy()
    m5[:, :, :-5] = False
    c5 = m5.sum(2)
    f['l5cos'] = np.where(c5 > 0, np.where(m5, sims, 0.0).sum(2) / np.maximum(c5, 1), NAN)
    f['frac_sim_gt03'] = np.where(anym, (mm & (sims > 0.3)).sum(2) / np.maximum(mc, 1), NAN)
    cc = np.einsum('ecd,efd->ecf', ce, ce)
    kk = k.kc[:, :, None] & k.kc[:, None, :] & ~np.eye(10, dtype=bool)[None]
    kn = kk.sum(2)
    f['cc_mean'] = np.where(kn > 0, np.where(kk, cc, 0.0).sum(2) / np.maximum(kn, 1), NAN)
    f['cc_max'] = np.where(kn > 0, np.where(kk, cc, -2.0).max(2), NAN)
    if hasattr(Tb, 'E2'):
        E2 = Tb.E2
        k2 = Tb.known2
        um2 = k.xvalid & k2[k.XIz]
        cnt2 = (k.matchX & um2[:, None, :]).sum(2)
        A2 = sp.csr_matrix((np.ones(um2.sum(), np.float32), (np.repeat(np.arange(E), um2.sum(1)), k.XI[um2])),
                           shape=(E, cx.NI))
        S2 = A2 @ E2
        ce2 = E2[C]
        pool2 = S2[:, None, :] - cnt2[:, :, None] * ce2
        np2 = np.sqrt((pool2 ** 2).sum(2))
        ok2 = k2[C] & (um2.sum(1)[:, None] - cnt2 > 0) & (np2 > 1e-6)
        f['cosp_w2'] = np.where(ok2, (ce2 * pool2).sum(2) / (np2 + 1e-9), NAN)
    # ---- v18: causal temporal preference and candidate competition features
    # Distinguish recent interests from long-term interests, without future clicks.
    for hours in (6.0, 24.0, 168.0):
        weights = np.exp(-k.xdth / hours) * k.um
        recent_pool = np.einsum('el,eld->ed', weights, he)
        norm = np.linalg.norm(recent_pool, axis=1)
        recent_sim = np.einsum('ecd,ed->ec', ce, recent_pool) / (norm[:, None] + 1e-8)
        f[f'taste_decay_{int(hours)}h'] = np.where(k.kc & (norm[:, None] > 1e-7), recent_sim, NAN)
        f[f'taste_decay_{int(hours)}h_conc'] = ev(norm / (weights.sum(1) + 1e-8))
    f['taste_recent_minus_long'] = f['taste_decay_24h'] - f[f'cosp{d0}']
    # Repeated items are not necessarily attractive: quantify historical non-clicks.
    f['repeat_exposure_fatigue'] = np.log1p(k.xn) - np.log1p(k.ui_clk)
    f['repeat_click_fraction'] = (k.ui_clk + 0.5) / (k.ui_lab + 2.0)
    f['repeat_recency_x_count'] = np.log1p(k.cntx) / (1.0 + np.nan_to_num(f['cand_ext_since_last_h'], nan=1e5))
    # Candidate-set competition: similarity to the most attractive alternatives.
    f['candidate_similarity_to_best_ctr'] = cc[np.arange(E), :, np.argmax(item_ctr, axis=1)]
    f['candidate_similarity_to_best_taste'] = cc[np.arange(E), :, np.nanargmax(np.nan_to_num(f[f'cosp{d0}'], nan=-2), axis=1)]
    f['candidate_set_ctr_spread'] = ev(item_ctr.max(1) - item_ctr.min(1))
    f['candidate_set_taste_spread'] = ev(np.nanmax(np.nan_to_num(f[f'cosp{d0}'], nan=-2), axis=1) - np.nanmin(np.nan_to_num(f[f'cosp{d0}'], nan=-2), axis=1))
    # The existing global popularity feature is transductive. These are split-time-safe table statistics.
    f['item_click_to_impression_ratio'] = (Tb.clk[C] + 1.0) / (imp + 10.0)
    f['item_ctr_vs_global'] = np.log((item_ctr + 1e-5) / (g + 1e-5))
    # ---- split-safe first/second/third order item transition signals
    # Sparse co-click transitions are only counted from the table's allowed clicks.
    # Zero features are returned when --transitions 0, preserving the matrix shape.
    for offset in (1, 2, 3):
        prev = k.XI[:, -offset]
        trans = transition_count(Tb, prev[:, None], C, cx.NI)
        src = getattr(Tb, 'transition_source', np.zeros(cx.NI, np.float32))
        denom = src[np.maximum(prev, 0)][:, None]
        f[f'transition_{offset}_count'] = np.log1p(trans)
        f[f'transition_{offset}_conditional'] = np.where(prev[:, None] >= 0,
                                                         trans / (denom + 5.0), NAN)
        if offset == 1:
            # Adjust for global item frequency, which otherwise dominates big items.
            base = (Tb.clk[C] + 1.0) / (max(Tb.n_clicks, 1) + cx.NI)
            f['transition_1_lift'] = np.log1p(trans / (2.0 + denom * base))
    f['transition_recent_sum'] = (f['transition_1_count'] + .6*f['transition_2_count']
                                  + .3*f['transition_3_count'])
    # ---- conditional-logit taste model
    if fit_rows and 0 in CLW:
        h = cx.half_of_user[u]
        s_cl, s0_cl, lse_cl = apply_cl(CLW[0], k.Xcl, k.zcl)
        s1, s01, lse1 = apply_cl(CLW[1], k.Xcl, k.zcl)
        s_cl = np.where(h[:, None] == 1, s1, s_cl)
        s0_cl = np.where(h == 1, s01, s0_cl)
        lse_cl = np.where(h == 1, lse1, lse_cl)
    else:
        s_cl, s0_cl, lse_cl = apply_cl(CLW['all'], k.Xcl, k.zcl)
    f['cl_s'] = s_cl
    f['cl_logp'] = s_cl - lse_cl[:, None]
    f['cl_p'] = np.exp(f['cl_logp'])
    f['ev_cl_p0'] = ev(np.exp(s0_cl - lse_cl))
    f['ev_cl_lse'] = ev(lse_cl)
    f['ev_cl_max'] = ev(s_cl.max(1))
    if getattr(cx, 'mf_all', None) is not None:
        f['mf_s'] = cx.mf_all[gidx].astype(np.float64)
    # ---- event-level aggregates
    f['ev_n_repeat'] = ev((inh | (k.cntx > 0)).sum(1))
    f['ev_mean_item_ctr'] = ev(item_ctr.mean(1))
    f['ev_max_item_ctr'] = ev(item_ctr.max(1))
    f['ev_max_cosp32'] = ev(np.nanmax(np.where(np.isnan(f[f'cosp{d0}']), -2.0, f[f'cosp{d0}']), axis=1))
    f['ev_cc_mean'] = ev(np.nanmean(f['cc_mean'], axis=1))
    add_relative(f,
                 ['item_ctr', 'item_ctr_w', 'item_tb_ctr', 'item_log_clk', 'item_pop24h', 'item_pop_trend', 'cand_ext_cnt', 'decay6',
                  f'cosp{d0}', 'cosp64' if 64 in Tb.E else f'cosp{d0}', 'xcos', 't3cos', 'cl_s', 'cc_mean', 'expo_n',
                  'negsim32', 'item_glob_expo', 'imp_resid', 'taste_decay_6h', 'taste_decay_24h', 'taste_decay_168h', 'taste_recent_minus_long', 'repeat_exposure_fatigue', 'repeat_click_fraction', 'candidate_similarity_to_best_taste', 'item_ctr_vs_global', 'transition_recent_sum', 'transition_1_lift'] + (['cosp_w2'] if hasattr(Tb, 'E2') else [])
                 + (['mf_s'] if 'mf_s' in f else []),
                 ['cand_ext_cnt', f'cosp{d0}', 'xcos', 'cl_s', 'item_ctr', 'negsim32'] + (['mf_s'] if 'mf_s' in f else []),
                 ['cosp16' if 16 in Tb.E else f'cosp{d0}'])
    names = list(f.keys())
    X = np.empty((E * 10, len(names)), np.float32)
    for j, nm in enumerate(names):
        X[:, j] = np.asarray(f[nm], dtype=np.float32).reshape(-1)
    return X, names


# =========================================================================================== optional supervised MF
def _other_ctx_dense(u, i, NI, k):
    """Vectorized nearby-click contexts, no per-click Python loops.

    k=50 builds 25 earlier and 25 later positions. Unlike the original loop,
    this is O(k) NumPy slice operations rather than O(number of clicks) Python
    allocations. Only clicks from the SAME user are accepted.
    """
    n = len(u)
    ctx = np.full((n, k), NI, dtype=np.int32)
    if n < 2:
        return ctx[:0], np.empty(0, np.int64)
    for col in range(k):
        lag = col // 2 + 1
        if lag >= n:
            break
        if col % 2 == 0:  # older clicks
            mask = u[lag:] == u[:-lag]
            ctx[lag:, col][mask] = i[:-lag][mask]
        else:             # newer clicks
            mask = u[:-lag] == u[lag:]
            ctx[:-lag, col][mask] = i[lag:][mask]
    valid = (ctx != NI).any(axis=1)
    return ctx[valid], i[valid].astype(np.int64)


def mf_train_and_score(args, log_, Dtr, cx, t_end, score_sets, seed0, log=None):
    """Supervised history-set MF (torch): logit = g + b_user + b_item + mean(v_h over known clicks) . v_item, one
    shared vector per item; BCE on the impressions + sampled-softmax click-log loss with other-click contexts.
    Trained on everything strictly before t_end; several seeds averaged.  Returns list of (E,10) mean logits."""
    import torch
    import torch.nn.functional as F_
    torch.set_num_threads(args.threads)
    NI, NU = cx.NI, cx.NU
    ev = np.flatnonzero(Dtr['ts'] < t_end)
    Xf = torch.from_numpy(np.where(cx.mf_hist[ev] >= 0, cx.mf_hist[ev], NI).astype(np.int64))
    Cf = torch.from_numpy(Dtr['C'][ev].astype(np.int64))
    Yf = torch.from_numpy(Dtr['Y'][ev].astype(np.float32))
    Uf = torch.from_numpy(Dtr['user'][ev].astype(np.int64))
    m = log_.t < t_end
    ctx, tgt = _other_ctx_dense(log_.u[m], log_.i[m].astype(np.int64), NI, args.mf_ctx)
    ctx, tgt = torch.from_numpy(ctx), torch.from_numpy(tgt)
    p = np.bincount(Dtr['C'][ev].ravel(), minlength=NI + 1).astype(np.float64) + 0.5
    p[NI] = 0
    negp = torch.from_numpy(p / p.sum())
    outs = [np.zeros(S[1].shape, np.float64) for S in score_sets]
    B, l2, aux = args.mf_batch, args.mf_l2, args.mf_aux
    for sd in range(args.mf_seeds):
        torch.manual_seed(seed0 + sd)
        V = torch.nn.Embedding(NI + 1, args.mf_dim, padding_idx=NI)
        torch.nn.init.normal_(V.weight, 0, args.mf_init)
        with torch.no_grad():
            V.weight[NI].zero_()
        bi = torch.nn.Embedding(NI + 1, 1); torch.nn.init.zeros_(bi.weight)
        bu = torch.nn.Embedding(NU, 1); torch.nn.init.zeros_(bu.weight)
        g = torch.nn.Parameter(torch.tensor(-2.7))
        opt = torch.optim.Adam(list(V.parameters()) + list(bi.parameters()) + list(bu.parameters()) + [g], lr=args.mf_lr)

        def user(Xb):
            mk = (Xb != NI).float().unsqueeze(-1)
            return (V(Xb) * mk).sum(1) / mk.sum(1).clamp(min=1)
        t0 = time.perf_counter()
        for st in range(args.mf_steps):
            ix = torch.randint(0, len(Cf), (B,))
            pu, q = user(Xf[ix]), V(Cf[ix])
            out = g + bu(Uf[ix]) + bi(Cf[ix]).squeeze(-1) + (pu[:, None, :] * q).sum(-1)
            loss = F_.binary_cross_entropy_with_logits(out, Yf[ix])
            loss = loss + l2 * ((q ** 2).sum() / q.shape[1] + (pu ** 2).sum()) / out.numel()
            if aux and len(tgt):
                k = torch.randint(0, len(tgt), (B,))
                neg = torch.multinomial(negp, B * 9, replacement=True).view(B, 9)
                cand = torch.cat([tgt[k, None], neg], 1)
                pc, qc = user(ctx[k]), V(cand)
                s2 = bi(cand).squeeze(-1) + (pc[:, None, :] * qc).sum(-1)
                s2 = s2.masked_fill(torch.cat([torch.zeros(B, 1, dtype=torch.bool), neg == tgt[k, None]], 1), -1e9)
                loss = loss + aux * (F_.cross_entropy(s2, torch.zeros(B, dtype=torch.long))
                                     + l2 * ((qc ** 2).sum() / qc.shape[1] + (pc ** 2).sum()) / s2.numel())
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            for o, (Xs, Cs, Us) in zip(outs, score_sets):
                for a0 in range(0, len(Cs), 8192):
                    xs = torch.from_numpy(np.where(Xs[a0:a0 + 8192] >= 0, Xs[a0:a0 + 8192], NI).astype(np.int64))
                    cs = torch.from_numpy(Cs[a0:a0 + 8192].astype(np.int64))
                    us = torch.from_numpy(Us[a0:a0 + 8192].astype(np.int64))
                    pu = user(xs)
                    o[a0:a0 + 8192] += ((g + bu(us) + bi(cs).squeeze(-1) + (pu[:, None, :] * V(cs)).sum(-1)).numpy()
                                        / args.mf_seeds)
        if log is not None:
            log(f'      MF seed {sd + 1}/{args.mf_seeds} ({time.perf_counter() - t0:.0f}s)')
    return outs


# =========================================================================================== one split
def run_split(args, cx, Dtr, Dev, t_split, target, cache, tag):
    """target: ('holdout', event indices of Dtr) or ('eval', None).
    Returns dict with fit features (disk-backed), target features, labels."""
    NI = cx.NI
    fold_of_user = cx.fold_of_user
    fit_ev = np.flatnonzero(Dtr['ts'] < t_split)
    cx.t_split = t_split
    log(f'[{tag}] split at {pd.to_datetime(t_split, unit="s")} | fit events {len(fit_ev):,}')
    # ---------------- tables: one 'full' table for the target rows, one per (user fold, time block) for fit rows
    tt = time.perf_counter()
    lg = cx.log
    full = build_tables(args, lg, Dtr, lg.t < t_split, Dtr['ts'] < t_split, t_split, NI, ref=None, seed=0)
    log(f'[{tag}] full table: {full.n_clicks:,} clicks, {int(full.known.sum()):,} items embedded '
        f'({time.perf_counter() - tt:.0f}s)')
    bh = args.block_hours * 3600
    tb0 = int(Dtr['ts'].min()) // bh * bh
    blk = ((Dtr['ts'][fit_ev] - tb0) // bh).astype(np.int64)
    fu = fold_of_user[Dtr['user'][fit_ev]]
    if args.table_mode == 'causal':
        fu = np.zeros_like(fu)
    elif args.table_mode == 'oof':
        blk = np.zeros_like(blk)
    NB = int(blk.max()) + 1
    grp = fu * NB + blk
    o = np.lexsort((Dtr['ts'][fit_ev], grp))
    fit_ev, grp = fit_ev[o], grp[o]
    groups = np.unique(grp)
    gb = {g: (int(np.searchsorted(grp, g, 'left')), int(np.searchsorted(grp, g, 'right'))) for g in groups}
    rng = np.random.default_rng(11)
    ncl = min(len(fit_ev), args.cl_events)
    pick = np.zeros(len(fit_ev), bool)
    pick[rng.choice(len(fit_ev), ncl, replace=False)] = True
    Xcl = zcl = tcl = ucl = None                      # pre-allocated on the first chunk (no list + concatenate copy)
    fill = 0
    for g in groups:
        f, bb = int(g) // NB, int(g) % NB
        bstart = tb0 + bb * bh
        infold_c = fold_of_user[lg.u] == f
        infold_e = fold_of_user[Dtr['user']] == f
        if args.table_mode == 'hybrid':        # other users: everything before the split; own fold: only before the block
            cm = (lg.t < t_split) & (~infold_c | (lg.t < bstart))
            em = (Dtr['ts'] < t_split) & (~infold_e | (Dtr['ts'] < bstart))
        elif args.table_mode == 'causal':      # everybody: only before the block (v10 style)
            cm, em = lg.t < bstart, Dtr['ts'] < bstart
        else:                                  # out-of-fold: other users only, everything before the split
            cm, em = (lg.t < t_split) & ~infold_c, (Dtr['ts'] < t_split) & ~infold_e
        tt = time.perf_counter()
        T = build_tables(args, lg, Dtr, cm, em, t_split, NI, ref=full, seed=int(g) + 1)
        with open(cache / f'{tag}_table_{g}.pkl', 'wb') as fh:
            pickle.dump(T, fh, protocol=4)
        a_, b_ = gb[g]
        sel = np.flatnonzero(pick[a_:b_]) + a_
        for i in range(0, len(sel), args.event_chunk):
            ii = fit_ev[sel[i:i + args.event_chunk]]
            kk = chunk_core(cx, Dtr, ii, ii, T, need_cl_design=True)
            if Xcl is None:
                Xcl = np.empty((ncl,) + kk.Xcl.shape[1:], np.float32)
                zcl = np.empty((ncl, kk.zcl.shape[1]), np.float32)
                tcl = np.empty(ncl, np.int64)
                ucl = np.empty(ncl, np.int64)
            n_ = len(ii)
            Xcl[fill:fill + n_] = kk.Xcl
            zcl[fill:fill + n_] = kk.zcl
            Y = Dtr['Y'][ii]
            tcl[fill:fill + n_] = np.where(Y.max(1) > 0, Y.argmax(1), 10)
            ucl[fill:fill + n_] = Dtr['user'][ii]
            fill += n_
            del kk
        log(f'[{tag}] table fold {f} block {bb}: {T.n_clicks:,} clicks, {int(T.known.sum()):,} items, '
            f'{b_ - a_:,} fit events ({time.perf_counter() - tt:.0f}s)')
        del T
        gc.collect()
    # ---------------- optional supervised MF (day-causal): scores for the last --mf-days blocks and the target rows
    cx.mf_all = None
    if args.mf:
        cx.mf_all = np.full((cx.stream.Etr + len(Dev['ts']), 10), np.nan, np.float32)
        ev_blk = ((Dtr['ts'] - tb0) // bh).astype(np.int64)
        last_b = int(ev_blk[Dtr['ts'] < t_split].max())
        for bb in range(max(1, last_b - args.mf_days + 1), last_b + 1):
            bstart = tb0 + bb * bh
            mf_sel = np.flatnonzero((ev_blk == bb) & (Dtr['ts'] < t_split))
            tt = time.perf_counter()
            log(f'[{tag}] MF for block {bb}: trained on everything before {pd.to_datetime(bstart, unit="s")}, '
                f'scores {len(mf_sel):,} fit events')
            (mf_sc,) = mf_train_and_score(args, cx.log, Dtr, cx, bstart,
                                          [(cx.mf_hist[mf_sel], Dtr['C'][mf_sel], Dtr['user'][mf_sel])], 100 * bb, log)
            cx.mf_all[mf_sel] = mf_sc
            log(f'[{tag}]    done ({time.perf_counter() - tt:.0f}s)')
        if target[0] == 'holdout':
            tsel = target[1]
            mf_h, mf_c, mf_u, mf_g = cx.mf_hist[tsel], Dtr['C'][tsel], Dtr['user'][tsel], tsel
        else:
            tsel = np.arange(len(Dev['ts']))
            mf_h = cx.log.ext(Dev['user'].astype(np.int64), Dev['ts'], args.mf_hist_len)[0]
            mf_c, mf_u, mf_g = Dev['C'], Dev['user'], tsel + cx.stream.Etr
        tt = time.perf_counter()
        log(f'[{tag}] MF for the target rows: trained on everything before the split')
        (mf_sc,) = mf_train_and_score(args, cx.log, Dtr, cx, t_split, [(mf_h, mf_c, mf_u)], 7777, log)
        cx.mf_all[mf_g] = mf_sc
        log(f'[{tag}]    done ({time.perf_counter() - tt:.0f}s)')
    # ---------------- conditional-logit taste model on a sample of fit events
    assert fill == ncl
    hcl = cx.half_of_user[ucl]
    CLW = {}
    if args.cl_crossfit:
        # cross-fitting: the training rows of one half of the users are scored by the model fitted on the other half,
        # so LightGBM never sees in-sample taste-model outputs
        for h in (0, 1):
            m = hcl != h
            CLW[h] = fit_cl(Xcl[m], zcl[m], tcl[m], args.cl_l2, args.cl_iter)
    CLW['all'] = fit_cl(Xcl, zcl, tcl, args.cl_l2, args.cl_iter)
    del Xcl
    gc.collect()
    # ---------------- feature pass: fit rows (out-of-fold tables), negatives down-sampled
    Yfit = Dtr['Y'][fit_ev].reshape(-1)
    rngn = np.random.default_rng(0)
    keep = (Yfit == 1) | (rngn.random(len(Yfit)) < args.neg_frac)
    n_fit = int(keep.sum())
    names = None
    Xfit = None
    pos = 0
    tt = time.perf_counter()
    for g in groups:
        with open(cache / f'{tag}_table_{g}.pkl', 'rb') as fh:
            T = pickle.load(fh)
        a_, b_ = gb[g]
        for a in range(a_, b_, args.event_chunk):
            b = min(a + args.event_chunk, b_)
            ii = fit_ev[a:b]
            Xc, names = build_chunk(cx, Dtr, ii, ii, T, CLW, fit_rows=True)
            if Xfit is None:
                Xfit = np.lib.format.open_memmap(cache / f'{tag}_Xfit.npy', mode='w+', dtype=np.float32,
                                                 shape=(n_fit, len(names)))
            kc = keep[a * 10:b * 10]
            nk = int(kc.sum())
            Xfit[pos:pos + nk] = Xc[kc]
            pos += nk
        del T
        os.remove(cache / f'{tag}_table_{g}.pkl')
    log(f'[{tag}] fit features done ({time.perf_counter() - tt:.0f}s)')
    assert pos == n_fit
    Xfit.flush()
    yfit = Yfit[keep].astype(np.float32)
    fit_users = np.repeat(Dtr['user'][fit_ev], 10)[keep]
    fit_ts = np.repeat(Dtr['ts'][fit_ev], 10)[keep]
    gc.collect()
    # ---------------- target rows (full table)
    if target[0] == 'holdout':
        tev = target[1]
        Dt, gt = Dtr, tev
    else:
        tev = np.arange(len(Dev['ts']))
        Dt, gt = Dev, tev + cx.stream.Etr
    Xt = np.empty((len(tev) * 10, len(names)), np.float32)
    for a in range(0, len(tev), args.event_chunk):
        b = min(a + args.event_chunk, len(tev))
        Xt[a * 10:b * 10], _ = build_chunk(cx, Dt, tev[a:b], gt[a:b], full, CLW)
    log(f'[{tag}] target features: {len(tev):,} events')
    out = dict(Xfit=Xfit, yfit=yfit, fit_users=fit_users, fit_ts=fit_ts, Xt=Xt, names=names, tev=tev)
    if target[0] == 'holdout':
        out['yt'] = Dtr['Y'][tev].reshape(-1).astype(np.float32)
    return out


# =========================================================================================== main
def lgb_params(args, seed=0):
    return dict(objective='binary', metric='auc', learning_rate=args.lr, num_leaves=args.leaves,
                min_data_in_leaf=args.min_leaf, feature_fraction=args.ff, bagging_fraction=0.8, bagging_freq=1,
                lambda_l2=args.l2, max_bin=args.max_bin, num_threads=args.threads, verbosity=-1, seed=7 + seed,
                bagging_seed=7 + seed, feature_fraction_seed=11 + seed, force_row_wise=True, min_sum_hessian_in_leaf=1e-3)


def feature_view(R, spec):
    """Select a feature subset without changing row order or target eligibility."""
    names = R['names']
    if spec.startswith('baseline'):
        # EXACT feature columns from the v16 feature builder; excludes v18 extras and their derivatives.
        extra_prefix = ('taste_decay_', 'taste_recent_minus_long', 'repeat_exposure_fatigue',
                        'repeat_click_fraction', 'repeat_recency_x_count', 'candidate_similarity_to_best_',
                        'candidate_set_', 'item_click_to_impression_ratio', 'item_ctr_vs_global', 'transition_')
        ix = [i for i, name in enumerate(names) if not name.startswith(extra_prefix)]
    else:
        ix = list(range(len(names)))
    return ix, [names[i] for i in ix]


def experiment_params(args, spec, seed=0):
    p = lgb_params(args, seed)
    if spec.endswith('_shallow'):
        # Smaller leaves and stronger regularisation to limit memorisation of item-history noise.
        p.update(num_leaves=63, min_data_in_leaf=max(args.min_leaf, 550),
                 lambda_l2=max(args.l2, 35.0), feature_fraction=0.65,
                 learning_rate=0.035)
    return p


def candidate_specs(args):
    if args.experiment == 'baseline':
        return ['baseline']
    if args.experiment == 'expanded':
        return ['baseline', 'expanded']
    return ['baseline', 'baseline_shallow', 'expanded', 'expanded_shallow']


def config_signature(args):
    # Features and fitted model must use identical settings in validate and submit.
    keys = ('folds', 'table_mode', 'block_hours', 'dim', 'window', 'bag_emb', 'svd_iters',
            'min_count', 'cds', 'resid_lam', 'resid_mode', 'resid_dim', 'ext', 'prev_events',
            'ctr_tau', 'transitions', 'cl_events', 'cl_l2', 'cl_iter', 'cross_k',
            'cl_crossfit', 'mf', 'mf_days', 'mf_seeds', 'mf_steps', 'mf_batch',
            'mf_dim', 'mf_lr', 'mf_l2', 'mf_aux', 'mf_init', 'mf_ctx', 'mf_hist_len',
            'neg_frac', 'lr', 'leaves', 'min_leaf', 'ff', 'l2', 'max_bin',
            'max_trees', 'experiment', 'event_postprocess')
    return {k: getattr(args, k) for k in keys}


def fit_and_evaluate(R, args, cache, first_rows):
    yt = R['yt']
    records, predictions = [], {}
    baseline_iter = None
    for spec in candidate_specs(args):
        ix, nms = feature_view(R, spec)
        log(f'EXPERIMENT {spec}: {len(ix)} features, fit rows {len(R["yfit"]):,}')
        # Restrict to a subset in the original order; do not use privileged target labels as features.
        xfit = np.asarray(R['Xfit'][:, ix], dtype=np.float32)
        xt = np.asarray(R['Xt'][:, ix], dtype=np.float32)
        train = lgb.Dataset(xfit, label=R['yfit'], feature_name=nms, free_raw_data=False)
        valid = lgb.Dataset(xt[first_rows], label=yt[first_rows], reference=train)
        model = lgb.train(experiment_params(args, spec), train, num_boost_round=args.max_trees,
                          valid_sets=[valid], valid_names=['first_event'],
                          callbacks=[lgb.early_stopping(120, verbose=False), lgb.log_evaluation(200)])
        best = model.best_iteration or args.max_trees
        p = np.clip(model.predict(xt, num_iteration=best), 1e-8, 1-1e-8)
        # Train negatives are sampled; restore the click/no-click odds before
        # evaluating *non-monotonic* event normalization and mixing experiments.
        p = args.neg_frac * p / (1.0 - p + args.neg_frac * p)
        auc = float(roc_auc_score(yt[first_rows], p[first_rows]))
        auc_all = float(roc_auc_score(yt, p))
        records.append(dict(spec=spec, auc=auc, auc_all=auc_all, rounds=best, features=len(ix)))
        predictions[spec] = p
        np.save(cache / f'val_pred_{spec}.npy', p)
        log(f'  {spec}: first-event AUC={auc:.6f}, all-event AUC={auc_all:.6f}, rounds={best}')
        if spec == 'baseline':
            baseline_iter = best
        del train, valid, model, xfit, xt
        gc.collect()
    # Test event-aware postprocessing on the validation set; event groups have
    # exactly ten candidates. Choose with a conservative margin. This optimizes
    # the competition's row-wise AUC rather than within-event accuracy.
    post_exponents = (0.0, 0.25, 0.50, 0.75, 1.0) if args.event_postprocess else (0.0,)
    for rec in records:
        pred0 = predictions[rec['spec']]
        opt_exp, opt_auc = 0.0, rec['auc']
        for power in post_exponents[1:]:
            q = event_adjust(pred0, len(R['tev']), power)
            auc_p = float(roc_auc_score(yt[first_rows], q[first_rows]))
            if auc_p > opt_auc + args.min_gain:
                opt_exp, opt_auc = power, auc_p
        rec['post_exponent'] = float(opt_exp)
        rec['auc_raw'] = float(rec['auc'])
        rec['auc'] = float(opt_auc)
        if opt_exp:
            predictions[rec['spec']] = event_adjust(pred0, len(R['tev']), opt_exp)
        log(f"  {rec['spec']}: event postprocess exponent={opt_exp:g} first-event AUC={opt_auc:.6f}")
    # Simpler baseline is retained unless a challenger has a meaningful observed lift.
    base = next(r for r in records if r['spec'] == 'baseline')
    top = max(records, key=lambda r: r['auc'])
    selected = top if top['auc'] > base['auc'] + args.min_gain else base
    # A blend must beat the strongest single model with an additional margin, not just the baseline.
    ensemble = None
    if top['spec'] != 'baseline':
        pb, pc = predictions['baseline'], predictions[top['spec']]
        for weight in (0.25, 0.5, 0.75):
            blend = (1-weight) * pb + weight * pc
            score = float(roc_auc_score(yt[first_rows], blend[first_rows]))
            if score > selected['auc'] + args.min_gain and (ensemble is None or score > ensemble['auc']):
                ensemble = dict(auc=score, baseline='baseline', challenger=top['spec'],
                                weight=weight)
    manifest = dict(configuration=config_signature(args), baseline=base, experiments=records, selected=selected,
                    blend=ensemble, gate=args.min_gain)
    (cache / 'v19_fast_selection.json').write_text(json.dumps(manifest, indent=2))
    log('MODEL SELECTION: ' + json.dumps({'selected':selected,'blend':ensemble}))
    return manifest


def train_final_predict(R, args, manifest, cache):
    selected = manifest['selected']
    specs = [selected['spec']]
    blend = manifest.get('blend')
    if blend:
        specs = [blend['baseline'], blend['challenger']]
    if args.model_spec:
        specs = [args.model_spec]
        blend = None
    outputs = {}
    for spec in dict.fromkeys(specs):
        ix, nms = feature_view(R, spec)
        dtrain = lgb.Dataset(np.asarray(R['Xfit'][:, ix], np.float32),
                             label=R['yfit'], feature_name=nms)
        rounds_entry = next((r for r in manifest['experiments'] if r['spec'] == spec), selected)
        rounds = max(20, int(rounds_entry['rounds'] * args.refit_scale))
        prediction_logit = np.zeros(len(R['Xt']), dtype=np.float64)
        Xev = np.asarray(R['Xt'][:, ix], np.float32)
        for seed in range(args.seeds):
            log(f'FINAL {spec}: seed {seed+1}/{args.seeds}, {rounds} trees')
            model = lgb.train(experiment_params(args, spec, seed), dtrain, num_boost_round=rounds)
            q = np.clip(model.predict(Xev), 1e-7, 1-1e-7)
            prediction_logit += np.log(q / (1-q)) / args.seeds
            del model
        z = prediction_logit + np.log(args.neg_frac)
        outputs[spec] = 1/(1+np.exp(-np.clip(z,-30,30)))
        # Use the same event-level transformation selected on out-of-time validation.
        power = float(rounds_entry.get('post_exponent', 0.0))
        if power:
            outputs[spec] = event_adjust(outputs[spec], len(R['tev']), power)
        del dtrain, Xev
        gc.collect()
    if blend:
        w = blend['weight']
        pred = (1-w)*outputs[blend['baseline']] + w*outputs[blend['challenger']]
    else:
        pred = outputs[specs[0]]
    return pred


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--train', default='train.csv')
    p.add_argument('--evaluation', default='evaluation.csv')
    p.add_argument('--out', default='submission_V19_fast_update1.csv')
    p.add_argument('--cache-dir', default='huawei_cache_V19_fast_update1')
    p.add_argument('--mode', default='both', choices=['both', 'validate', 'submit'])
    p.add_argument('--val-hours', type=float, default=24.0, help='hold-out = first event per user in the last N hours')
    p.add_argument('--cutoff', type=int, default=0, help='official cutoff (unix s); 0 = end of the last training day')
    p.add_argument('--folds', type=int, default=2)
    p.add_argument('--table-mode', default='hybrid', choices=['hybrid', 'causal', 'oof'],
                   help='hybrid: tables of a training row = other users (all data before the split) + own user before '
                        'the row\'s time block; causal: everybody before the block (v10); oof: other users only')
    p.add_argument('--block-hours', type=int, default=48)
    p.add_argument('--dim', type=int, default=64)
    p.add_argument('--svd-iters', type=int, default=4, help='Randomized SVD power iterations')
    p.add_argument('--window', type=int, default=16)
    p.add_argument('--bag-emb', type=int, default=1, help='second embedding: all-pairs (bag) co-clicks, 1 = on')
    p.add_argument('--min-count', type=int, default=2)
    p.add_argument('--cds', type=float, default=1.0, help='context-distribution smoothing of the PPMI')
    p.add_argument('--resid-lam', type=float, default=20.0, help='shrinkage of the impression residual direction')
    p.add_argument('--resid-mode', default='mean', choices=['mean', 'ridge'])
    p.add_argument('--resid-dim', type=int, default=16)
    p.add_argument('--ext', type=int, default=100, help='max clicks of the user click log')
    p.add_argument('--prev-events', type=int, default=12, help='previous events of the user kept for exposure/negatives')
    p.add_argument('--ctr-tau', type=float, default=3.0, help='days, decay of the weighted item CTR')
    p.add_argument('--transitions', type=int, default=1, choices=[0, 1],
                   help='Use causal sparse click transition features, compared against baseline')
    p.add_argument('--cl-events', type=int, default=32_000)
    p.add_argument('--cl-l2', type=float, default=1e-4)
    p.add_argument('--cl-iter', type=int, default=85)
    p.add_argument('--cross-k', type=int, default=8)
    p.add_argument('--cl-crossfit', type=int, default=0, help='cross-fit the taste model over two user halves')
    p.add_argument('--mf', type=int, default=1, help='1 = add the supervised history-set MF ensemble (needs torch)')
    p.add_argument('--mf-days', type=int, default=2, help='MF scores for the last N time blocks of the fit period')
    p.add_argument('--mf-seeds', type=int, default=1)
    p.add_argument('--mf-steps', type=int, default=1600)
    p.add_argument('--mf-batch', type=int, default=820, help='events (and click-log examples) per MF step')
    p.add_argument('--mf-dim', type=int, default=32)
    p.add_argument('--mf-lr', type=float, default=3.0e-3)
    p.add_argument('--mf-l2', type=float, default=0.05)
    p.add_argument('--mf-aux', type=float, default=0.1, help='weight of the click-log loss')
    p.add_argument('--mf-init', type=float, default=0.005)
    p.add_argument('--mf-ctx', type=int, default=50, help='other clicks used as click-log context')
    p.add_argument('--mf-hist-len', type=int, default=100)
    p.add_argument('--neg-frac', type=float, default=0.35)
    p.add_argument('--event-chunk', type=int, default=2000)
    p.add_argument('--parse-rows', type=int, default=500_000)
    p.add_argument('--threads', type=int, default=os.cpu_count() or 8)
    p.add_argument('--lr', type=float, default=0.045)
    p.add_argument('--leaves', type=int, default=127)
    p.add_argument('--min-leaf', type=int, default=300)
    p.add_argument('--ff', type=float, default=0.4)
    p.add_argument('--l2', type=float, default=20.0)
    p.add_argument('--max-bin', type=int, default=255)
    p.add_argument('--max-trees', type=int, default=2300)
    p.add_argument('--rounds', type=int, default=0, help='submit mode: number of trees (0 = from validation)')
    p.add_argument('--refit-scale', type=float, default=1.15)
    p.add_argument('--seeds', type=int, default=1)
    p.add_argument('--experiment', default='expanded', choices=['compare', 'baseline', 'expanded'],
                   help='compare v16 features against expanded features and tree regularisation')
    p.add_argument('--min-gain', type=float, default=0.00035,
                   help='minimum local AUC improvement before selecting a challenger')
    p.add_argument('--model-spec', default='',
                   help='submit override: baseline, expanded, baseline_shallow, expanded_shallow')
    p.add_argument('--quality', type=int, default=0, choices=[0, 1],
                   help='Use longer original-capacity settings (higher runtime; not necessarily higher AUC)')
    p.add_argument('--event-postprocess', type=int, default=1, choices=[0, 1],
                   help='Compare event-normalized outputs on held-out first events')
    args = p.parse_args()
    if args.quality:
        args.block_hours = 24
        args.window = 20
        args.svd_iters = 7
        args.cl_events = 60000
        args.cl_iter = 150
        args.cross_k = 12
        args.mf_days = 3
        args.mf_seeds = 2
        args.mf_steps = 4000
        args.mf_lr = 0.0015
        args.max_trees = 3500
        args.seeds = 2
        args.lr = 0.03
    global CROSS_K
    CROSS_K = args.cross_k
    cache = Path(args.cache_dir)
    cache.mkdir(parents=True, exist_ok=True)

    ucoder, icoder = Coder(), Coder()
    log('Parsing train ...')
    Dtr = parse_csv(args.train, True, ucoder, icoder, args.parse_rows)
    log('Parsing evaluation ...')
    Dev = parse_csv(args.evaluation, False, ucoder, icoder, args.parse_rows)
    NI, NU = len(icoder.d), len(ucoder.d)
    log(f'Events: train {len(Dtr["ts"]):,} | eval {len(Dev["ts"]):,} | users {NU:,} | items {NI:,}')
    cutoff = args.cutoff or int((Dtr['ts'].max() // 86400 + 1) * 86400)
    if (Dev['ts'] < cutoff).any():
        cutoff = int(Dtr['ts'].max()) + 60
    log(f'Cutoff {pd.to_datetime(cutoff, unit="s")}')

    cx = Ctx()
    cx.NI, cx.NU, cx.L = NI, NU, args.ext
    log('Building click log and event stream ...')
    cx.log = ClickLog(Dtr, Dev, NU, NI)
    cx.stream = EventStream(Dtr, Dev, args.prev_events)
    pk = np.sort(cx.log.i.astype(np.int64) * (1 << 32) + cx.log.t)
    cx.pop_window = lambda C_, tend_, W_: (np.searchsorted(pk, C_ * (1 << 32) + tend_[:, None], 'left')
                                           - np.searchsorted(pk, C_ * (1 << 32) + (tend_ - W_)[:, None], 'left')).astype(np.float64)
    cx.item_expo = np.bincount(np.r_[Dtr['C'].reshape(-1), Dev['C'].reshape(-1)], minlength=NI).astype(np.float32)
    cx.fold_of_user = np.random.default_rng(2026).integers(0, args.folds, NU)
    cx.half_of_user = np.random.default_rng(77).integers(0, 2, NU)
    if args.mf:
        cx.mf_hist = cx.log.ext(Dtr['user'].astype(np.int64), Dtr['ts'], args.mf_hist_len)[0]

    best = args.rounds
    if args.mode in ('both', 'validate'):
        t_val = int(cutoff - args.val_hours * 3600)
        win = np.flatnonzero((Dtr['ts'] >= t_val) & (Dtr['ts'] < cutoff))
        _, first = np.unique(Dtr['user'][win], return_index=True)
        hold_first = np.sort(win[first])
        log(f'Validation: hold-out = first event per user at/after {pd.to_datetime(t_val, unit="s")}: '
            f'{len(hold_first):,} events ({len(win):,} events in the window)')
        R = run_split(args, cx, Dtr, Dev, t_val, ('holdout', win), cache, 'val')
        names = R['names']
        np.save(cache / 'val_yt.npy', R['yt'])
        np.save(cache / 'val_tev.npy', R['tev'])
        np.save(cache / 'val_first.npy', hold_first)
        (cache / 'val_names.json').write_text(json.dumps(names))
        first_mask = np.isin(R['tev'], hold_first)
        rows_first = np.flatnonzero(np.repeat(first_mask, 10))
        manifest = fit_and_evaluate(R, args, cache, rows_first)
        del R
        gc.collect()
    if args.mode == 'validate':
        return
    selection_file = cache / 'v19_fast_selection.json'
    if selection_file.exists():
        manifest = json.loads(selection_file.read_text())
        if manifest.get('configuration') != config_signature(args):
            raise SystemExit('Validation selection was built with different settings. Run --mode validate with these exact flags first.')
    else:
        raise SystemExit('No validated selection found. Run --mode validate first, using the same cache directory.')
    R = run_split(args, cx, Dtr, Dev, cutoff, ('eval', None), cache, 'sub')
    pred = train_final_predict(R, args, manifest, cache)
    rowid = Dev['rowid'].reshape(-1).astype(str)
    sub = pd.DataFrame({'rowid': rowid, 'predicted_probability': pred})
    assert len(sub) == len(rowid) and np.isfinite(pred).all()
    sub.to_csv(args.out, index=False, float_format='%.9g')
    log(f'Wrote {len(sub):,} predictions to {Path(args.out).resolve()}')
    check_submission(args.out, rowid)


def check_submission(path, rowid):
    """Re-read the written file and check it against the Phase-1 rules."""
    with open(path, encoding='utf-8') as fh:
        header = fh.readline().strip()
    assert header == 'rowid,predicted_probability', f'bad header: {header!r}'
    s = pd.read_csv(path, dtype={'rowid': str})
    assert list(s.columns) == ['rowid', 'predicted_probability']
    assert len(s) == len(rowid), f'{len(s)} rows, expected {len(rowid)}'
    assert not s['rowid'].duplicated().any(), 'duplicate rowids'
    assert set(s['rowid']) == set(rowid), 'missing or unknown rowids'
    v = s['predicted_probability'].to_numpy(np.float64)
    assert np.isfinite(v).all() and (v >= 0).all() and (v <= 1).all(), 'values outside [0, 1]'
    log(f'Submission check passed: {len(s):,} rows, unique rowids, all values in [0, 1] '
        f'(min {v.min():.3g}, max {v.max():.3g}, {len(np.unique(v)):,} distinct values)')


if __name__ == '__main__':
    main()
