#!/usr/bin/env python3
"""Huawei TechArena 2026 - Phase 1 click prediction.   V11 Update 5

    pip install numpy pandas scipy scikit-learn lightgbm
    python huawei_v11_update5.py --train train.csv --evaluation evaluation.csv --out submission_v11u5.csv
    --mode validate | submit | both (default)        peak memory ~3 GB

NEW IN UPDATE 5
  * Recommender-space profiles split by behaviour: the user's clicked items, lists of clicked events and lists of
    ignored events (clicked-event lists weigh ~3x more); a refitted taste+recommender score (tpe5).
  Tested without gain in this round: recommender-space dimension 8/10/12 (9 stays best), dropping its lowest-variance
  axis, taste x recommender interaction, per-user reliance on the recommender, learned per-dimension weights in the
  recommender space.

NEW IN V12
  * Taste vectors are compared in the TASTE SUBSPACE: a metric learned on the raw 9-d ALS vectors showed one axis
    with ~half weight; it is exactly the lowest-variance axis of the item vectors and contains the popularity
    direction (alignment 0.99).  It is removed label-free per table (single taste AUC 0.8139 -> 0.8149).
  * Memory-safe pipeline (pre-allocated feature matrix, raw matrix freed after LightGBM binning).
  Tested without gain in this round: taste information in candidate lists (oracle slot), row-order/position effects,
  non-linear relation between taste and recommender spaces (neighbour overlap at chance), EASE item-item model
  (0.62 vs 0.83 for ALS on the same rows).

NEW IN UPDATE 3 (same hold-out: Update 2 0.8344 -> see log of your run; here ~0.835)
  * Per-user "pickiness": how well taste explained the user's past choices (hold-out ranking quality ranges
    0.775 -> 0.833 across its quartiles); taste+recommender score rescaled by a per-user temperature.
  * Event-level summaries of the recommender score.
  * Training without negative down-sampling and without per-user weights (better in a direct comparison).
  * Ensemble of 3 LightGBM configurations (base / shallow 15 leaves / extra-trees) x seeds, averaged in logit space.
  * --table-mode hybrid (training rows get evaluation-quality tables minus their own users' future) is available;
    it gave only +0.0002 for ~3x the table time, so the default stays causal.
  Tested without gain: ranking objectives (lambdarank / xendcg, alone or blended), taste-adjusted item bias
  (split-half reliability 0.13), a hybrid click-ALS with fixed recommender dimensions, recommender-weighted
  ("explaining away") ALS confidences, LightGBM leaves/feature-fraction variants.

NEW IN UPDATE 2 (all measured on the same honest hold-out as Update 1: 0.8317 -> 0.8344)
  1. A second information channel: the RECOMMENDER SPACE.  The simulator chooses candidates with its own ~9-dim
     latent model (the user x shown-item matrix has 9 near-equal singular values above the noise floor).  This space
     is independent of the click-taste space (canonical correlations ~ null), yet clicks depend on it: inside an
     event, adding the user's recommender-profile cosine to taste lowers the choice NLL 1.686 -> 1.658.  It is
     estimated from ~7x more data than taste (every candidate list is a label-free observation).  The user profile
     is built ONLY from lists shown before the row's information time (future lists encode the click, because the
     recommender follows recent clicks - using them leaked +0.002 in tests).
  2. Training rows mirror evaluation.csv: a training row of a day block only sees data before the block start
     (evaluation rows know nothing between the cutoff and the event).
  3. Delay-proof recency: "clicks ago" / "events ago" instead of hours-since (evaluation events arrive up to 7 days
     after the cutoff; the raw hours-since effect is between-user confounding, within a user it is reversed).
  4. Rows weighted 1/(user events in block): evaluation has one event per user.
  5. Taste ensemble focused on d=9 (real-data optimum; blends with 10/12-dim models hurt).

WHAT WAS TESTED AND DID NOT HELP (so nobody spends submissions on it)
  A replica simulator (static 10-d taste, softmax + no-click, same volumes) matched the real data (event CTR 0.64,
  ALS AUC 0.81, top-bin CTR 0.32).  With TRUE vectors it scores 0.91, so the gap is estimation noise, but none of
  these estimators beat implicit ALS on simulator or real data: joint softmax MAP (users+items), user-side MAP,
  differentiable fold-in trained end-to-end, Gibbs-sampled and variational-Bayes ALS, bagging, cross-fitting,
  exact leave-user-out fold-in, reliability-weighted ALS.  Taste is static (k-th last click equally informative
  for all k), single-interest (pooled vector beats nearest-item), no time-of-day/weekday, no item lifecycle.

(Update 1 notes kept below.)

    pip install numpy pandas scipy scikit-learn lightgbm
    python huawei_v11_update1.py --train train.csv --evaluation evaluation.csv --out submission_v11u1.csv

    --mode validate   honest local score only (hold-out = first event per user in the last 24h of train)
    --mode submit     submission only (uses the tree count saved by a previous validate run, if any)
    --mode both       (default) validate, then submit

WHAT THE DATA SAYS (findings that drive this design)
  * Almost all signal is user x item affinity: item CTR alone = AUC 0.525, user CTR alone = 0.544, but a
    10-dimensional taste model alone = 0.81 on the honest hold-out.
  * The latent taste space is ~10-dimensional: the normalised click matrix has 10 near-equal singular values
    (0.53) above the noise floor, and every estimator peaks at d = 9-10 (d=16: 0.77, d=32: 0.75, d=64: 0.72).
    V11 used 16/32/64-dim embeddings -> mostly noise dimensions.
  * Taste is STATIC: recency-weighting the history always hurts and using the full click log (not just the last
    20) helps.  So the best user estimate uses every known click of the user, including warm-up clicks.
  * Cosine beats dot product (item vector norms mostly carry popularity noise).
  * Impressions that were shown but NOT clicked are informative negatives: adding them to implicit ALS
    lifts the hold-out from 0.778 to 0.81.
  * No position leak (clicked slot is uniform), no daily drift in CTR, item popularity is a weak signal.

LOCAL RESULT (hold-out = first event per user on the last training day, tables fitted before it)
  * single best taste feature (averaged ALS cosine, event softmax share)  AUC 0.819
  * full model                                                            AUC 0.8317
  * more training blocks (5 vs 3) and LightGBM leaf/regularisation changes moved it by < 0.0005.

PIPELINE
  1. Parse (chunked).  Click log = every click known from any history (train + evaluation) plus labelled clicks.
  2. Item factors, fitted ONLY on data before time T:
       - implicit ALS with clicks (confidence alpha) and shown-not-clicked impressions (confidence beta),
         several (d, alpha, beta) settings;
       - PPMI-SVD (d=12) of the user-normalised co-click matrix.
  3. User vectors are "folded in" per event in closed form (one 10x10 solve) from the user's clicks and
     non-clicked impressions strictly before the event, so every row sees exactly the past.
  4. LightGBM on ~80 features: taste scores (cos/dot per model), event-relative versions (rank, gap to best,
     share), repeat/exposure, item statistics, user propensity, context.
  5. Training rows come from day blocks; the item factors used for block k are fitted on data before day k
     (exactly the situation of the evaluation rows w.r.t. the cutoff).  No row ever sees its own label.
"""
import argparse, gc, json, os, time, itertools
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import roc_auc_score
try:
    import lightgbm as lgb
except ImportError as exc:
    raise SystemExit('pip install numpy pandas scipy scikit-learn lightgbm') from exc
import warnings
warnings.filterwarnings('ignore', category=RuntimeWarning)

HL = 20
DAY = 86400
T0 = 1737331200            # 2025-01-20 00:00 UTC
NAN = np.nan


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


# ============================================================================================ parsing
class Coder:
    def __init__(self):
        self.d = {}

    def encode(self, values):
        s = pd.Series(np.asarray(values, dtype=object))
        codes = s.map(self.d)
        miss = codes.isna().to_numpy()
        if miss.any():
            new = pd.unique(s[miss])
            base = len(self.d)
            self.d.update(zip(new.tolist(), range(base, base + len(new))))
            codes = s.map(self.d)
        return codes.to_numpy(dtype=np.int64).astype(np.int32)


def parse_csv(path, labelled, uc, ic, chunk_rows=500_000):
    parts = {k: [] for k in ('C', 'Y', 'u', 'ts', 'tb', 'dt', 'Hi', 'Ht', 'rowid')}
    t0, seen = time.perf_counter(), 0
    for df in pd.read_csv(path, dtype=str, chunksize=chunk_rows - chunk_rows % 10, keep_default_na=False):
        n = len(df)
        if n % 10:
            raise ValueError('every event must be 10 contiguous rows')
        E = n // 10
        ev = df['event_id'].to_numpy(dtype=object).reshape(E, 10)
        if not all((ev[:, j] == ev[:, 0]).all() for j in range(1, 10)):
            raise ValueError('every event must be 10 contiguous rows')
        parts['C'].append(ic.encode(df['item_id'].to_numpy(dtype=object)).reshape(E, 10))
        if labelled:
            parts['Y'].append(df['clicked'].to_numpy(dtype=object).astype(np.uint8).reshape(E, 10))
        parts['rowid'].append(df['rowid'].to_numpy(dtype=object).reshape(E, 10))
        parts['u'].append(uc.encode(df['user_id'].to_numpy(dtype=object)[::10]))
        parts['ts'].append(df['timestamp'].to_numpy(dtype=object)[::10].astype(np.int64))
        parts['tb'].append(df['time_bucket'].to_numpy(dtype=object)[::10].astype(np.int8))
        parts['dt'].append(df['day_type'].to_numpy(dtype=object)[::10].astype(np.int8))
        Hl = [json.loads(x) for x in df['history_item_ids'].to_numpy(dtype=object)[::10]]
        Tl = [json.loads(x) for x in df['history_timestamps'].to_numpy(dtype=object)[::10]]
        lens = np.fromiter((len(h) for h in Hl), np.int64, count=E)
        tot = int(lens.sum())
        Hi = np.full((E, HL), -1, np.int32)
        Ht = np.zeros((E, HL), np.int64)
        if tot:
            fi = ic.encode([str(x) for h in Hl for x in h])
            ft = np.fromiter(itertools.chain.from_iterable(Tl), np.int64, count=tot)
            rows = np.repeat(np.arange(E), lens)
            pos = np.arange(tot) - np.repeat(np.cumsum(lens) - lens, lens)
            cols = HL - np.repeat(lens, lens) + pos
            ok = cols >= 0
            Hi[rows[ok], cols[ok]] = fi[ok]
            Ht[rows[ok], cols[ok]] = ft[ok]
        parts['Hi'].append(Hi)
        parts['Ht'].append(Ht)
        seen += n
        log(f'  {Path(path).name}: {seen:,} rows ({time.perf_counter() - t0:.0f}s)')
    D = {k: np.concatenate(v) for k, v in parts.items() if v}
    o = np.argsort(D['ts'], kind='stable')
    return {k: v[o] for k, v in D.items()}


# ============================================================================================ click log / events
class ClickLog:
    """All known clicks (histories of train + evaluation, labelled train clicks), de-duplicated on
    (user, item, minute), sorted by (user, time)."""

    def __init__(self, Dtr, Dev):
        us, ts, its = [], [], []
        for X in (Dtr, Dev):
            v = X['Hi'] >= 0
            us.append(np.broadcast_to(X['u'][:, None], X['Hi'].shape)[v])
            ts.append(X['Ht'][v])
            its.append(X['Hi'][v])
        e = np.flatnonzero(Dtr['Y'].max(1) > 0)
        us.append(Dtr['u'][e]); ts.append(Dtr['ts'][e]); its.append(Dtr['C'][e, Dtr['Y'][e].argmax(1)])
        u = np.concatenate(us).astype(np.int64)
        t = np.concatenate(ts).astype(np.int64)
        i = np.concatenate(its).astype(np.int64)
        assert u.max() < (1 << 22) and i.max() < (1 << 18)
        key = np.unique((u << 42) | (i << 24) | ((t // 60) - (T0 // 60 - 8_000_000)))
        self.u = key >> 42
        self.i = ((key >> 24) & ((1 << 18) - 1)).astype(np.int32)
        self.t = ((key & ((1 << 24) - 1)) + (T0 // 60 - 8_000_000)) * 60
        o = np.lexsort((self.t, self.u))
        self.u, self.i, self.t = self.u[o], self.i[o], self.t[o]
        self.key = self.u * (1 << 32) + self.t
        log(f'  click log: {len(self.u):,} unique clicks')

    def ext(self, users, ts, L):
        """Up to L most recent clicks of each user strictly before ts (right-aligned, -1 padded)."""
        base = users.astype(np.int64) * (1 << 32)
        end = np.searchsorted(self.key, base + ts, 'left')
        st = np.searchsorted(self.key, base, 'left')
        idx = end[:, None] - L + np.arange(L)[None]
        ok = idx >= st[:, None]
        idc = np.where(ok, idx, 0)
        return np.where(ok, self.i[idc], -1), np.where(ok, self.t[idc], 0), end - st


class Events:
    """Train (labelled) + evaluation (unlabelled) events sorted by (user, time)."""

    def __init__(self, Dtr, Dev):
        self.Etr = len(Dtr['u'])
        self.u = np.r_[Dtr['u'], Dev['u']].astype(np.int64)
        self.t = np.r_[Dtr['ts'], Dev['ts']].astype(np.int64)
        self.C = np.r_[Dtr['C'], Dev['C']]
        self.Y = np.r_[Dtr['Y'], np.zeros_like(Dev['C'], dtype=np.uint8)]
        self.lab = np.r_[np.ones(len(Dtr['u']), bool), np.zeros(len(Dev['u']), bool)]
        self.o = np.lexsort((self.t, self.u))
        self.pos = np.empty_like(self.o); self.pos[self.o] = np.arange(len(self.o))
        self.key = self.u[self.o] * (1 << 32) + self.t[self.o]
        self.ust = np.searchsorted(self.u[self.o], self.u[self.o], 'left')
        lab_s = self.lab[self.o]
        self.c_lab = np.r_[0, np.cumsum(lab_s)]
        self.c_clk = np.r_[0, np.cumsum(lab_s & (self.Y[self.o].max(1) > 0))]

    def prev_at(self, users, t_info, M):
        """M most recent events of each user strictly before t_info (oldest first, -1 padded)."""
        base = users.astype(np.int64) * (1 << 32)
        end = np.searchsorted(self.key, base + t_info, 'left')
        st = np.searchsorted(self.key, base, 'left')
        idx = end[:, None] - M + np.arange(M)[None]
        ok = idx >= st[:, None]
        P = np.where(ok, self.o[np.where(ok, idx, 0)], -1)
        return P, end - st, self.c_lab[end] - self.c_lab[st], self.c_clk[end] - self.c_clk[st]

    def prev(self, gidx, M):
        """M most recent previous events (strictly earlier ts) of the same user, oldest first, -1 padded."""
        p = self.pos[gidx]
        first_same = np.searchsorted(self.key, self.key[p], 'left')
        st = self.ust[p]
        idx = first_same[:, None] - M + np.arange(M)[None]
        ok = idx >= st[:, None]
        P = np.where(ok, self.o[np.where(ok, idx, 0)], -1)
        n_all = first_same - st
        n_lab = self.c_lab[first_same] - self.c_lab[st]
        n_clk = self.c_clk[first_same] - self.c_clk[st]
        return P, n_all, n_lab, n_clk


# ============================================================================================ factor models
def _als_solve(P, N, F, alpha, beta, lam):
    """Closed-form implicit-ALS row solve.  P: binary positives (rows x items), N: negative counts."""
    d = F.shape[1]
    G = F.T @ F
    outer = (F[:, :, None] * F[:, None, :]).reshape(len(F), -1)
    out = np.empty((P.shape[0], d))
    W = (alpha * P + beta * N).tocsr()
    B = (1 + alpha) * (P @ F)
    for a in range(0, P.shape[0], 50_000):
        S = (W[a:a + 50_000] @ outer).reshape(-1, d, d) + G[None] + lam * np.eye(d)[None]
        out[a:a + 50_000] = np.linalg.solve(S, B[a:a + 50_000][:, :, None])[:, :, 0]
    return out


def pos_neg_matrices(rows, items_pos, rows_neg, items_neg, nrows, NI):
    Xp = sp.csr_matrix((np.ones(len(rows)), (rows, items_pos)), shape=(nrows, NI))
    Xp.data[:] = 1.0
    Xn = sp.csr_matrix((np.ones(len(rows_neg)), (rows_neg, items_neg)), shape=(nrows, NI))
    Xn = (Xn - Xn.multiply(Xp > 0)).tocsr()
    Xn.eliminate_zeros()
    return Xp.tocsr(), Xn


def fit_als(Xp, Xn, d, alpha, beta, lam, iters, seed):
    rng = np.random.default_rng(seed)
    I = rng.standard_normal((Xp.shape[1], d)) * 0.01
    Xpt, Xnt = Xp.T.tocsr(), Xn.T.tocsr()
    for _ in range(iters):
        U = _als_solve(Xp, Xn, I, alpha, beta, lam)
        I = _als_solve(Xpt, Xnt, U, alpha, beta, lam)
    return I


def fit_ppmi_svd(u, i, NU, NI, dim, seed):
    X = sp.csr_matrix((np.ones(len(u), np.float32), (u, i)), shape=(NU, NI))
    X.data[:] = 1
    nu = np.asarray(X.sum(1)).ravel()
    Xw = sp.diags(1 / np.maximum(nu, 1)) @ X
    M = (Xw.T @ X).tocsr()
    M.setdiag(0); M.eliminate_zeros()
    rs = np.asarray(M.sum(1)).ravel()
    Mc = M.tocoo()
    pmi = np.log(Mc.data * rs.sum() / (rs[Mc.row] * rs[Mc.col] + 1e-12))
    k = pmi > 0
    P = sp.csr_matrix((pmi[k].astype(np.float32), (Mc.row[k], Mc.col[k])), shape=(NI, NI))
    svd = TruncatedSVD(dim, n_iter=8, random_state=seed)
    Z = svd.fit_transform(P) / np.sqrt(np.maximum(svd.singular_values_, 1e-9))
    nz = np.linalg.norm(Z, axis=1)
    return (Z / (nz[:, None] + 1e-9)).astype(np.float32), nz > 1e-6


class Tables:
    """Everything computed from data strictly before t_end."""


def build_tables(args, cx, t_end, excl=None):
    """Tables from data before t_end.  excl = (user mask, t_from): those users' data at/after t_from is left out
    (hybrid tables for training rows: everything the evaluation tables would have, minus the rows' own future)."""
    tt = time.perf_counter()
    Dtr, L, NU, NI = cx.Dtr, cx.L, cx.NU, cx.NI
    T = Tables()
    T.t_end = t_end
    T.t_cap = t_end
    m = L.t < t_end
    em = Dtr['ts'] < t_end
    if excl is not None:
        um, t_from = excl
        m &= ~(um[L.u] & (L.t >= t_from))
        em &= ~(um[Dtr['u']] & (Dtr['ts'] >= t_from))
        T.t_cap = t_from
    C, Y = Dtr['C'][em], Dtr['Y'][em]
    nrow = np.repeat(Dtr['u'][em], 10)
    negm = Y.ravel() == 0
    Xp, Xn = pos_neg_matrices(L.u[m], L.i[m], nrow[negm], C.ravel()[negm], NU, NI)
    T.models = []
    pop = np.bincount(L.i[m], minlength=NI).astype(np.float64)
    for k, (d, a, b, lam) in enumerate(args.als):
        I = fit_als(Xp, Xn, d, a, b, lam, args.als_iters, seed=k)
        In = I / (np.linalg.norm(I, axis=1, keepdims=True) + 1e-9)
        # ---- drop the popularity axis: the lowest-variance axis of the (click-weighted) item vectors carries no
        # taste (a learned metric gives it ~half weight; dropping it: 0.8139 -> 0.8149 for d=9).  Label-free, so
        # it is identified per table.  d=10 also has one extra noise axis -> drop 2.
        ce, cv = np.linalg.eigh(np.cov((In * np.sqrt(pop)[:, None]).T))
        ndrop = max(0, d - args.taste_dim)
        P = cv[:, ndrop:] @ cv[:, ndrop:].T
        Ip = In @ P
        T.models.append(dict(I=I.astype(np.float64), P=P, In=(Ip / (np.linalg.norm(Ip, axis=1, keepdims=True) + 1e-9)),
                             alpha=a, beta=b, lam=lam, nrm=np.linalg.norm(I, axis=1)))
    T.Z, T.zk = fit_ppmi_svd(L.u[m], L.i[m], NU, NI, args.svd_dim, 0)
    # ---- recommender ("exposure") space: the simulator picks candidates with its own ~9-dim latent model.
    # Clicks depend on it beyond taste, and it is estimated from ALL candidate lists (label-free, ~7x the clicks).
    Xs = sp.csr_matrix((np.ones(C.size, np.float32), (nrow, C.ravel())), shape=(NU, NI))
    Xs.data[:] = 1
    nu_, ni_ = np.asarray(Xs.sum(1)).ravel(), np.asarray(Xs.sum(0)).ravel()
    esvd = TruncatedSVD(args.expo_dim + 1, n_iter=8, random_state=0)
    esvd.fit(sp.diags(1 / np.sqrt(nu_ + 1)) @ Xs @ sp.diags(1 / np.sqrt(ni_ + 1)))
    Ve = esvd.components_.T[:, 1:]                                         # drop the trivial (popularity) direction
    T.Ve = (Ve / (np.linalg.norm(Ve, axis=1, keepdims=True) + 1e-9)).astype(np.float32)
    # item statistics
    T.clk_log = np.bincount(L.i[m], minlength=NI).astype(np.float64)
    T.imp = np.bincount(C.ravel(), minlength=NI).astype(np.float64)
    T.iclk = np.bincount(C.ravel(), weights=Y.ravel(), minlength=NI)
    T.g = (T.iclk.sum() + 1) / (T.imp.sum() + 10)
    tb = np.repeat(Dtr['tb'][em].astype(np.int64), 10)
    T.imp_tb = np.bincount(C.ravel() * 4 + tb, minlength=NI * 4).reshape(NI, 4).astype(np.float64)
    T.iclk_tb = np.bincount(C.ravel() * 4 + tb, weights=Y.ravel(), minlength=NI * 4).reshape(NI, 4)
    log(f'  tables before {pd.to_datetime(t_end, unit="s")}: {int(m.sum()):,} clicks, {int(em.sum()):,} events '
        f'({time.perf_counter() - tt:.0f}s)')
    return T


# ============================================================================================ features
def add_relative(f, names, temps=(2.0, 4.0, 8.0)):
    for n in names:
        a = f[n]
        a0 = np.where(np.isnan(a), np.nanmin(a) - 1 if np.isfinite(np.nanmin(a)) else -1, a)
        f[n + '_gap'] = a0 - a0.max(1, keepdims=True)
        f[n + '_dm'] = a0 - a0.mean(1, keepdims=True)
        f[n + '_rk'] = (-a0).argsort(1, kind='stable').argsort(1).astype(np.float64)
        for t in (temps if (n.startswith('cos') or len(temps) == 1) else temps[-1:]):
            e = np.exp(t * (a0 - a0.max(1, keepdims=True)))
            f[n + f'_sh{int(t)}'] = e / e.sum(1, keepdims=True)


def build_chunk(args, cx, T, X, gidx, ix):
    """X: data dict (train or eval), ix: event indices into X, gidx: global event indices (Events)."""
    NI = cx.NI
    C = X['C'][ix].astype(np.int64)
    u = X['u'][ix].astype(np.int64)
    ts = X['ts'][ix].astype(np.int64)
    E = len(ix)
    f = {}

    def ev(a):
        return np.broadcast_to(np.asarray(a, np.float64)[:, None], (E, 10))

    # ---- information cut-off: like evaluation.csv, a row only knows what happened before the tables' time
    # (training rows of a day block do NOT see the same day's earlier clicks/outcomes; --cap-info 0 restores it)
    t_info = np.minimum(ts, T.t_cap) if args.cap_info else ts
    # ---- user click log strictly before t_info
    XI, XT, nlog = cx.L.ext(u, t_info, args.ext)
    xv = XI >= 0
    nx = xv.sum(1)
    # ---- previous events (labelled ones give negatives / exposures)
    P, n_all, n_lab, n_clk = cx.ev.prev_at(u, t_info, args.prev_events)
    pv = P >= 0
    Pz = np.where(pv, P, 0)
    PC = np.where(pv[:, :, None], cx.ev.C[Pz], -1)
    PY = np.where(pv[:, :, None], cx.ev.Y[Pz], 0)
    PL = np.where(pv, cx.ev.lab[Pz], False)
    PT = np.where(pv, cx.ev.t[Pz], 0)
    # ---- fold-in user vectors (exactly the ALS user step, using only the past)
    rr = np.repeat(np.arange(E), nx)
    negmask = (PY == 0) & (PC >= 0) & PL[:, :, None]
    nn_ = negmask.reshape(E, -1).sum(1)
    Xp, Xn = pos_neg_matrices(rr, XI[xv], np.repeat(np.arange(E), nn_), PC.reshape(E, -1)[negmask.reshape(E, -1)], E, NI)
    for k, Mdl in enumerate(T.models):
        Uv = _als_solve(Xp, Xn, Mdl['I'], Mdl['alpha'], Mdl['beta'], Mdl['lam'])
        un = np.linalg.norm(Uv, axis=1)
        dot = np.einsum('ed,ecd->ec', Uv, Mdl['I'][C])
        Uv = Uv @ Mdl['P']                                                    # taste subspace (popularity axis removed)
        cos = np.einsum('ed,ecd->ec', Uv / (np.linalg.norm(Uv, axis=1)[:, None] + 1e-12), Mdl['In'][C])
        f[f'cos{k}'] = np.where(nx[:, None] > 0, cos, NAN)
        f[f'dot{k}'] = dot
        f[f'unorm{k}'] = ev(un)
        f[f'inorm{k}'] = Mdl['nrm'][C]
        if k == 0:
            cc = np.einsum('ecd,efd->ecf', Mdl['In'][C], Mdl['In'][C])
            f['cc_mean0'] = (cc.sum(2) - 1) / 9
            # ---- user click propensity beyond what taste explains: score the user's previous labelled events
            # with the same (causal) user vector and compare their outcomes to the event-level affinity.
            uvn = Uv / (np.linalg.norm(Uv, axis=1)[:, None] + 1e-12)
            pcos = np.einsum('ed,emcd->emc', uvn, Mdl['In'][np.where(PC >= 0, PC, 0)])
            plse = np.log(np.exp(args.tau * pcos).sum(2)) / args.tau            # (E, M) soft-max affinity
            lab = pv & PL & (nx[:, None] > 0)
            pyc = (PY.max(2) > 0) & lab
            cur_lse = np.log(np.exp(args.tau * cos).sum(1)) / args.tau
            f['ev_lse'] = ev(np.where(nx > 0, cur_lse, NAN))
            if lab.any():
                xa, ya = plse[lab], pyc[lab].astype(np.float64)
                # pooled logistic fit of P(event click) on affinity, from past events only (2 Newton steps)
                w = np.zeros(2)
                Xa = np.c_[xa, np.ones(len(xa))]
                for _ in range(6):
                    pa = 1 / (1 + np.exp(-(Xa @ w)))
                    H = (Xa * (pa * (1 - pa))[:, None]).T @ Xa + 1e-3 * np.eye(2)
                    w -= np.linalg.solve(H, Xa.T @ (pa - ya))
            else:
                w = np.array([0.0, 0.5])
            ph = 1 / (1 + np.exp(-(w[0] * plse + w[1])))
            res = np.where(lab, pyc - ph, 0).sum(1)
            vv = np.where(lab, ph * (1 - ph), 0).sum(1)
            f['u_resid'] = ev(res / (lab.sum(1) + 3.0))
            f['u_shift'] = ev(res / (vv + 1.0))
            f['u_exp_ctr'] = ev(np.where(lab.any(1), np.where(lab, ph, 0).sum(1) / np.maximum(lab.sum(1), 1), NAN))
            f['ev_p_click'] = ev(np.where(nx > 0, 1 / (1 + np.exp(-(w[0] * cur_lse + w[1] + f['u_shift'][:, 0]))), NAN))
            f['ev_lse_vs_prev'] = ev(np.where(lab.any(1), cur_lse - np.where(lab, plse, 0).sum(1) / np.maximum(lab.sum(1), 1), NAN))
            f['prev_lse_clk'] = ev(np.where(pyc.any(1), np.where(pyc, plse, 0).sum(1) / np.maximum(pyc.sum(1), 1), NAN))
            nc = lab & ~pyc
            f['prev_lse_noclk'] = ev(np.where(nc.any(1), np.where(nc, plse, 0).sum(1) / np.maximum(nc.sum(1), 1), NAN))
            # ---- per-user "pickiness": how well taste explained the user's past choices (percentile of the clicked
            # candidate among its event, causal user vector).  Sharp users deserve stretched taste scores.
            pyy = (PY == 1) & lab[:, :, None]
            cl_cos = np.where(pyy, pcos, 0).sum(2)                             # cos of the clicked item per event
            pct = ((pcos < cl_cos[:, :, None]) & (PC >= 0)).sum(2) / 9.0
            npy = pyc.sum(1)
            f['u_fit'] = ev((np.where(pyc, pct, 0).sum(1) + 0.75 * 3) / (npy + 3))
            f['u_fit_n'] = ev(npy)
            # recent click activity (clicks in the last 5 labelled events)
            f['u_clk_last5'] = ev(pyc[:, -5:].sum(1))
            f['u_lab_last5'] = ev(lab[:, -5:].sum(1))
    f['cos_mean'] = np.nanmean(np.stack([f[f'cos{k}'] for k in range(len(T.models))]), 0)
    # ---- PPMI-SVD history pooling (item-item view; excludes the candidate itself from the pool)
    zv = xv & T.zk[np.where(xv, XI, 0)]
    A = sp.csr_matrix((np.ones(int(zv.sum()), np.float32), (np.repeat(np.arange(E), zv.sum(1)), XI[zv])), shape=(E, NI))
    S = A @ T.Z
    match = (C[:, :, None] == XI[:, None, :]) & xv[:, None, :]
    cnt = match.sum(2)
    cntz = (match & zv[:, None, :]).sum(2)
    ce = T.Z[C]
    pool = S[:, None, :] - cntz[:, :, None] * ce
    pn = np.linalg.norm(pool, axis=2)
    okz = T.zk[C] & (pn > 1e-6)
    f['svd_cos'] = np.where(okz, (ce * pool).sum(2) / (pn + 1e-9), NAN)
    f['svd_cos_inc'] = np.where(T.zk[C] & (np.linalg.norm(S, axis=1)[:, None] > 0),
                                np.einsum('ecd,ed->ec', ce, S) / (np.linalg.norm(S, axis=1)[:, None] + 1e-9), NAN)
    he = T.Z[np.where(xv, XI, 0)]
    sims = np.einsum('ecd,eld->ecl', ce, he)
    mm = zv[:, None, :] & ~match
    f['svd_max'] = np.where(mm.any(2), np.where(mm, sims, -2).max(2), NAN)
    top = np.sort(np.where(mm, sims, -2), 2)[:, :, -3:]
    tm = top > -2
    f['svd_top3'] = np.where(tm.any(2), (top * tm).sum(2) / np.maximum(tm.sum(2), 1), NAN)
    f['svd_pool_conc'] = ev(np.linalg.norm(S, axis=1) / np.maximum(zv.sum(1), 1))
    # ---- repeat behaviour
    dth = np.where(xv, (ts[:, None] - XT) / 3600.0, NAN)
    f['rep_cnt'] = cnt.astype(np.float64)
    f['rep_frac'] = cnt / np.maximum(nx, 1)[:, None]
    Lx = XI.shape[1]
    ago = (Lx - 1 - np.arange(Lx))[None, None, :]                       # clicks ago (0 = most recent click)
    f['rep_last_ago'] = np.where(cnt > 0, np.where(match, ago, 10 ** 6).min(2), NAN)
    f['rep_first_ago'] = np.where(cnt > 0, np.where(match, ago, -1).max(2), NAN)
    f['rep_last_ago_frac'] = f['rep_last_ago'] / np.maximum(nx, 1)[:, None]
    if args.abs_recency:
        f['rep_since_h'] = np.where(cnt > 0, np.where(match, dth[:, None, :], np.inf).min(2), NAN)
        f['rep_first_h'] = np.where(cnt > 0, np.where(match, dth[:, None, :], -np.inf).max(2), NAN)
    f['hist20_cnt'] = match[:, :, -20:].sum(2).astype(np.float64)
    # ---- recommender-space affinity: user profile = candidate lists shown before t_info (causal)
    PCz = np.where(PC >= 0, PC, 0)
    Ue = (T.Ve[PCz] * (PC >= 0)[:, :, :, None]).reshape(E, -1, T.Ve.shape[1]).sum(1)
    ne_ = (PC >= 0).reshape(E, -1).sum(1)
    uen = np.linalg.norm(Ue, axis=1)
    f['ecos'] = np.where(ne_[:, None] > 0, np.einsum('ed,ecd->ec', Ue / (uen[:, None] + 1e-9), T.Ve[C]), NAN)
    f['e_conc'] = ev(np.where(ne_ > 0, uen / np.maximum(ne_, 1), NAN))
    f['e_n'] = ev(ne_)
    # ---- Update 5: recommender-space profiles split by what the user DID (within-event NLL 1.6529 -> 1.6509):
    #  * profile of the user's clicked items (click log before t_info), in recommender space;
    #  * lists shown in events the user clicked vs. lists the user ignored (clicked-event lists weigh ~3x more).
    Ck = (T.Ve[np.where(xv, XI, 0)] * xv[:, :, None]).sum(1)
    f['ecos_clk'] = np.where(nx[:, None] > 0, np.einsum('ed,ecd->ec', Ck / (np.linalg.norm(Ck, axis=1)[:, None] + 1e-9), T.Ve[C]), NAN)
    evc = ((PY.max(2) > 0) & PL)[:, :, None, None]                       # (E, M, 1, 1) clicked labelled events
    Vp = T.Ve[PCz] * (PC >= 0)[:, :, :, None]
    Uc = (Vp * evc).reshape(E, -1, T.Ve.shape[1]).sum(1)
    Un_ = (Vp * (~evc & PL[:, :, None, None])).reshape(E, -1, T.Ve.shape[1]).sum(1)
    f['ecos_cev'] = np.where(np.linalg.norm(Uc, axis=1)[:, None] > 0,
                             np.einsum('ed,ecd->ec', Uc / (np.linalg.norm(Uc, axis=1)[:, None] + 1e-9), T.Ve[C]), NAN)
    f['ecos_nev'] = np.where(np.linalg.norm(Un_, axis=1)[:, None] > 0,
                             np.einsum('ed,ecd->ec', Un_ / (np.linalg.norm(Un_, axis=1)[:, None] + 1e-9), T.Ve[C]), NAN)
    vec = T.Ve[C]
    loo = vec.sum(1, keepdims=True) - vec
    f['ecos_list'] = (vec * loo / (np.linalg.norm(loo, axis=2, keepdims=True) + 1e-9)).sum(2)
    # ---- exposures in previous events
    shown = (C[:, :, None, None] == PC[:, None, :, :])
    sh_ev = shown.any(3)
    clk_ev = (shown & (PY[:, None] == 1)).any(3)
    lab_ev = sh_ev & PL[:, None, :]
    f['expo_n'] = sh_ev.sum(2).astype(np.float64)
    f['expo_lab'] = lab_ev.sum(2).astype(np.float64)
    f['expo_clk'] = clk_ev.sum(2).astype(np.float64)
    f['expo_noclk'] = f['expo_lab'] - f['expo_clk']
    Mp = PC.shape[1]
    eago = (Mp - 1 - np.arange(Mp))[None, None, :]
    f['expo_ago'] = np.where(sh_ev.any(2), np.where(sh_ev, eago, 10 ** 6).min(2), NAN)   # events since last shown
    if args.abs_recency:
        last = np.where(sh_ev, PT[:, None, :], -1).max(2)
        f['expo_since_h'] = np.where(last > 0, (ts[:, None] - last) / 3600.0, NAN)
    # ---- user-level
    f['u_nlog'] = ev(nlog)
    f['u_nprev'] = ev(n_all)
    f['u_nlab'] = ev(n_lab)
    f['u_ctr'] = ev((n_clk + 0.63 * 3) / (n_lab + 3))
    f['u_nneg'] = ev(nn_)
    lastc = np.where(xv[:, -1], dth[:, -1], NAN)
    f['u_hist_len'] = ev(np.minimum(nlog, 20))
    span = np.where(nx > 1, (np.nanmax(dth, 1) - lastc) / np.maximum(nx - 1, 1), NAN)
    f['u_gap_mean_h'] = ev(span)                                           # click rate: independent of the delay
    labv = pv & PL
    clkv = (PY.max(2) > 0) & labv
    r_ = clkv[:, ::-1]
    f['u_noclick_streak'] = ev(np.where(r_.any(1), r_.argmax(1), labv.sum(1)))   # labelled events since last click
    f['u_clk_last10'] = ev(clkv[:, -10:].sum(1))
    f['u_lab_last10'] = ev(labv[:, -10:].sum(1))
    if args.abs_recency:
        # time-since features: inflated for evaluation rows by the delay after the cutoff (off by default)
        f['u_since_click_h'] = ev(lastc)
        f['u_since_event_h'] = ev(np.where(pv.any(1), (ts - np.where(pv, PT, 0).max(1)) / 3600.0, NAN))
        f['u_ev24'] = ev((pv & (PT >= (ts - DAY)[:, None])).sum(1))
        f['u_clk24'] = ev((xv & (XT >= (ts - DAY)[:, None])).sum(1))
        f['u_overdue'] = ev(lastc / (span + 0.05))
    # ---- context
    tb = X['tb'][ix].astype(np.int64)
    f['hour'] = ev((ts % DAY) / 3600.0)
    f['tb'] = ev(tb)
    f['dt'] = ev(X['dt'][ix])
    # ---- item statistics (before t_end)
    f['i_log_clk'] = np.log1p(T.clk_log[C])
    f['i_log_imp'] = np.log1p(T.imp[C])
    ictr = (T.iclk[C] + 30 * T.g) / (T.imp[C] + 30)
    f['i_ctr'] = ictr
    f['i_ctr_tb'] = (T.iclk_tb[C, tb[:, None]] + 20 * ictr) / (T.imp_tb[C, tb[:, None]] + 20)
    f['i_expo_all'] = np.log1p(cx.item_expo[C])
    # ---- event-level summaries + relative versions
    f['ev_cos0_max'] = ev(np.nanmax(np.nan_to_num(f['cos0'], nan=-2), 1))
    f['ev_cos0_std'] = ev(np.nanstd(f['cos0'], 1))
    f['ev_nrep'] = ev((cnt > 0).sum(1))
    add_relative(f, [f'cos{k}' for k in range(len(T.models))] + ['cos_mean', 'dot0', 'svd_cos', 'svd_max', 'i_ctr', 'ecos'])
    f['taste_plus_expo'] = np.nan_to_num(f['cos_mean'], nan=0.0) * 4.8 + np.nan_to_num(f['ecos'], nan=0.0) * 0.7
    add_relative(f, ['taste_plus_expo'], temps=(1.0,))
    # combined score with the Update-5 weights (conditional-logit fit on the hold-out-style test: 3.83 / 0.45 / 0.31)
    f['tpe5'] = (np.nan_to_num(f['cos_mean'], nan=0.0) * 3.83 + np.nan_to_num(f['ecos'], nan=0.0) * 0.45
                 + np.nan_to_num(f['ecos_clk'], nan=0.0) * 0.31)
    add_relative(f, ['tpe5', 'ecos_clk'], temps=(1.0,))
    # per-user temperature: stretch the combined score by the user's past fit (0.75 = average user)
    tfac = np.clip((f['u_fit'] - 0.5) / 0.25, 0.2, 2.5)
    f['tpe_user_temp'] = f['taste_plus_expo'] * tfac
    add_relative(f, ['tpe_user_temp'], temps=(1.0,))
    f['cos_x_fit'] = np.nan_to_num(f['cos_mean'], nan=0.0) * f['u_fit']
    f['cos_x_unorm'] = np.nan_to_num(f['cos_mean'], nan=0.0) * np.log1p(f['unorm0'])
    # event-level summaries of the recommender score and of the combined score
    f['ev_ecos_mean'] = ev(np.nanmean(f['ecos'], 1))
    f['ev_ecos_max'] = ev(np.nanmax(np.nan_to_num(f['ecos'], nan=-2), 1))
    tp = f['taste_plus_expo']
    f['ev_tpe_lse'] = ev(np.log(np.exp(tp - tp.max(1, keepdims=True)).sum(1)) + tp.max(1))
    f['ev_tpe_lse_fit'] = ev(np.log(np.exp(f['tpe_user_temp'] - f['tpe_user_temp'].max(1, keepdims=True)).sum(1)) + f['tpe_user_temp'].max(1))
    names = list(f)
    Xf = np.empty((E * 10, len(names)), np.float32)
    for j, n in enumerate(names):
        Xf[:, j] = np.asarray(f[n], np.float32).reshape(-1)
    return Xf, names


def features_for(args, cx, T, X, gidx, ix, keep=None, buf=None):
    """Feature rows for events ix.  buf = [array or None, fill position, upper bound of rows]: rows are written in
    place into one pre-allocated float32 array (no list + concatenate copy -> half the peak memory)."""
    own = buf is None
    if own:
        buf = [None, 0, len(ix) * 10]
    names = None
    for a in range(0, len(ix), args.chunk):
        Xf, names = build_chunk(args, cx, T, X, gidx[a:a + args.chunk], ix[a:a + args.chunk])
        if keep is not None:
            Xf = Xf[keep[a * 10:(a + args.chunk) * 10]]
        if buf[0] is None:
            buf[0] = np.empty((buf[2], Xf.shape[1]), np.float32)
        buf[0][buf[1]:buf[1] + len(Xf)] = Xf
        buf[1] += len(Xf)
        del Xf
    if own:
        return buf[0][:buf[1]], names
    return None, names


def train_rows(args, cx, t_split, nblocks):
    """Training rows: events of the nblocks days before t_split; block k uses tables fitted before block k
    (or hybrid tables, see --table-mode)."""
    ys, ws, names = [], [], None
    rng = np.random.default_rng(0)
    Dtr = cx.Dtr
    blocks = [(t_split - b * DAY, t_split - (b - 1) * DAY) for b in range(nblocks, 0, -1)]
    upper = int(sum(((Dtr['ts'] >= lo) & (Dtr['ts'] < hi)).sum() for lo, hi in blocks)) * 10
    buf = [None, 0, upper]
    for lo, hi in blocks:
        ix_all = np.flatnonzero((Dtr['ts'] >= lo) & (Dtr['ts'] < hi))
        if args.table_mode == 'hybrid':
            # one table per user fold: all data before t_split except this fold's users from the block start on
            fold = np.random.default_rng(2026).integers(0, args.folds, cx.NU)
            parts = [(ix_all[fold[Dtr['u'][ix_all]] == f], (fold == f, lo)) for f in range(args.folds)]
        else:
            parts = [(ix_all, None)]
        for ix, excl in parts:
            T = build_tables(args, cx, t_split if excl is not None else lo, excl)
            y = Dtr['Y'][ix].reshape(-1)
            keep = (y == 1) | (rng.random(len(y)) < args.neg_frac)
            _, names = features_for(args, cx, T, Dtr, ix, ix, keep, buf)
            ys.append(y[keep])
            ue = Dtr['u'][ix]
            cnt_u = np.bincount(ue, minlength=cx.NU)[ue].astype(np.float64)  # events of this user in the block
            ws.append(np.repeat(1.0 / cnt_u ** args.user_weight, 10)[keep])
            del T; gc.collect()
        log(f'  block {pd.to_datetime(lo, unit="s").date()}: {len(ix_all):,} events ({buf[1]:,} rows so far)')
    w = np.concatenate(ws)
    return buf[0][:buf[1]], np.concatenate(ys).astype(np.float32), (w / w.mean()).astype(np.float32), names


CONFIGS = {   # ensemble members (each ~0.8349 alone on the hold-out; the logit average 0.8351)
    'base': {},
    'shallow': dict(num_leaves=15, min_data_in_leaf=500),
    'extra': dict(extra_trees=True),
}


def lgb_params(args, seed=0, cfg='base'):
    p = dict(objective='binary', metric='auc', learning_rate=args.lr, num_leaves=args.leaves,
             min_data_in_leaf=args.min_leaf, feature_fraction=args.ff, bagging_fraction=0.8, bagging_freq=1,
             lambda_l2=args.l2, num_threads=args.threads, verbosity=-1, seed=7 + seed,
             bagging_seed=7 + seed, feature_fraction_seed=11 + seed, max_bin=255, feature_pre_filter=False)
    p.update(CONFIGS[cfg])
    return p


# ============================================================================================ main
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--train', default='train.csv')
    p.add_argument('--evaluation', default='evaluation.csv')
    p.add_argument('--out', default='submission_v11u5.csv')
    p.add_argument('--cache-dir', default='cache_v11u5')
    p.add_argument('--mode', default='both', choices=['both', 'validate', 'submit'])
    p.add_argument('--blocks', type=int, default=3, help='day blocks used as LightGBM training rows')
    p.add_argument('--val-days', type=int, default=1, help='hold-out = first event per user in the last N days')
    p.add_argument('--table-mode', default='causal', choices=['hybrid', 'causal'],
                   help='hybrid: training-row tables = all data before the split minus the row-fold users\' data from '
                        'the block start (evaluation-like feature quality); causal: tables before the block start')
    p.add_argument('--folds', type=int, default=3)
    p.add_argument('--cap-info', type=int, default=1, help='training rows only see data before their block start')
    p.add_argument('--abs-recency', type=int, default=0, help='1 = also use hours-since features (biased on eval)')
    p.add_argument('--user-weight', type=float, default=0.0, help='row weight = 1/(user events in block)^w')
    p.add_argument('--als', default='9,1000,300,10;9,1000,300,10;9,1000,300,10;10,1000,300,10',
                   help='implicit ALS models: d,alpha,beta,lambda;...')
    p.add_argument('--als-iters', type=int, default=12)
    p.add_argument('--taste-dim', type=int, default=8, help='taste axes kept after dropping the popularity axis')
    p.add_argument('--tau', type=float, default=8.0, help='temperature of the event affinity log-sum-exp')
    p.add_argument('--expo-dim', type=int, default=9, help='dimension of the recommender (exposure) space')
    p.add_argument('--svd-dim', type=int, default=12)
    p.add_argument('--ext', type=int, default=256, help='max clicks of the user log used')
    p.add_argument('--prev-events', type=int, default=64)
    p.add_argument('--neg-frac', type=float, default=1.0)
    p.add_argument('--chunk', type=int, default=4000)
    p.add_argument('--threads', type=int, default=os.cpu_count() or 4)
    p.add_argument('--lr', type=float, default=0.03)
    p.add_argument('--leaves', type=int, default=63)
    p.add_argument('--min-leaf', type=int, default=200)
    p.add_argument('--ff', type=float, default=0.5)
    p.add_argument('--l2', type=float, default=10.0)
    p.add_argument('--max-trees', type=int, default=5000)
    p.add_argument('--rounds', type=int, default=0, help='submit mode: trees per model (0 = from validation)')
    p.add_argument('--refit-scale', type=float, default=1.1)
    p.add_argument('--seeds', type=int, default=2)
    args = p.parse_args()
    args.als = [tuple(float(x) if j else int(x) for j, x in enumerate(s.split(','))) for s in args.als.split(';')]
    cache = Path(args.cache_dir); cache.mkdir(parents=True, exist_ok=True)

    pk = cache / 'parsed.npz'
    if pk.exists():
        log(f'Loading parsed data from {pk}')
        Z = np.load(pk, allow_pickle=True)
        Dtr = {k[3:]: Z[k] for k in Z.files if k.startswith('tr_')}
        Dev = {k[3:]: Z[k] for k in Z.files if k.startswith('ev_')}
        NU, NI = int(Z['NU']), int(Z['NI'])
    else:
        uc, ic = Coder(), Coder()
        log('Parsing train ...'); Dtr = parse_csv(args.train, True, uc, ic)
        log('Parsing evaluation ...'); Dev = parse_csv(args.evaluation, False, uc, ic)
        NU, NI = len(uc.d), len(ic.d)
        Dtr.pop('rowid', None)
        np.savez(pk, NU=NU, NI=NI, **{'tr_' + k: v for k, v in Dtr.items()}, **{'ev_' + k: v for k, v in Dev.items()})
    log(f'train events {len(Dtr["u"]):,} | eval events {len(Dev["u"]):,} | users {NU:,} | items {NI:,}')
    cutoff = int((Dtr['ts'].max() // DAY + 1) * DAY)
    assert Dev['ts'].min() >= cutoff - 60
    cx = Tables()
    cx.Dtr, cx.Dev, cx.NU, cx.NI = Dtr, Dev, NU, NI
    log('Click log / event stream ...')
    cx.L = ClickLog(Dtr, Dev)
    cx.ev = Events(Dtr, Dev)
    cx.item_expo = np.bincount(np.r_[Dtr['C'].ravel(), Dev['C'].ravel()], minlength=NI).astype(np.float64)

    best = args.rounds
    if args.mode in ('both', 'validate'):
        t_val = cutoff - args.val_days * DAY
        win = np.flatnonzero(Dtr['ts'] >= t_val)
        _, f_ = np.unique(Dtr['u'][win], return_index=True)
        first = np.sort(win[f_])
        log(f'VALIDATION: fit rows = {args.blocks} day blocks before {pd.to_datetime(t_val, unit="s")}, '
            f'hold-out = first event per user in the last {args.val_days} day(s) ({len(first):,} events)')
        Xfit, yfit, wfit, names = train_rows(args, cx, t_val, args.blocks)
        T = build_tables(args, cx, t_val)
        Xh, _ = features_for(args, cx, T, Dtr, first, first)
        yh = Dtr['Y'][first].reshape(-1)
        del T; gc.collect()
        log(f'{len(names)} features | fit rows {len(yfit):,}')
        if os.environ.get('V11U1_DUMP'):
            np.save(cache / 'Xfit.npy', Xfit); np.save(cache / 'yfit.npy', yfit); np.save(cache / 'Xh.npy', Xh); np.save(cache / 'yh.npy', yh)
            (cache / 'names.json').write_text(json.dumps(names))
        for nm in ('cos_mean_sh4', 'taste_plus_expo_sh1', 'tpe5_sh1'):
            log(f'   single feature {nm:10s} AUC {roc_auc_score(yh, np.nan_to_num(Xh[:, names.index(nm)], nan=-9)):.4f}')
        dtr = lgb.Dataset(Xfit, yfit, weight=wfit, feature_name=names, params=lgb_params(args))
        dtr.construct()
        dva = lgb.Dataset(Xh, yh, reference=dtr)
        dva.construct()
        del Xfit; gc.collect()
        best, zh = {}, np.zeros(len(yh))
        for cfg in CONFIGS:
            bst = lgb.train(lgb_params(args, 0, cfg), dtr, args.max_trees, valid_sets=[dva], valid_names=['holdout'],
                            callbacks=[lgb.early_stopping(150, verbose=False)])
            best[cfg] = bst.best_iteration
            ph = np.clip(bst.predict(Xh, num_iteration=best[cfg]), 1e-7, 1 - 1e-7)
            zh += np.log(ph / (1 - ph))
            log(f'   model {cfg:8s}: hold-out AUC {roc_auc_score(yh, ph):.5f}  [{best[cfg]} trees]')
            if cfg == 'base':
                gain = bst.feature_importance('gain', iteration=best[cfg])
        log(f'VALIDATION AUC (first event per user, like evaluation.csv) = {roc_auc_score(yh, zh):.5f}  '
            f'[ensemble of {len(CONFIGS)}]')
        for j in np.argsort(-gain)[:25]:
            print(f'      {names[j]:22s} {gain[j]:12.0f}')
        (cache / 'best_iter.json').write_text(json.dumps(best))
        np.save(cache / 'val_pred.npy', zh)
        del dtr, dva, bst, Xh; gc.collect()
    if args.mode == 'validate':
        return
    if not best:
        f_ = cache / 'best_iter.json'
        best = json.loads(f_.read_text()) if f_.exists() else {c: 600 for c in CONFIGS}
    if isinstance(best, int):
        best = {c: best for c in CONFIGS}
    rounds = {c: max(100, int(b * args.refit_scale)) for c, b in best.items()}
    log(f'SUBMISSION: fit rows = {args.blocks} day blocks before the cutoff, trees {rounds} x {args.seeds} seeds')
    T = build_tables(args, cx, cutoff)
    ixe = np.arange(len(Dev['u']))
    Xe, _ = features_for(args, cx, T, Dev, ixe + cx.ev.Etr, ixe)
    del T; gc.collect()
    Xfit, yfit, wfit, names = train_rows(args, cx, cutoff, args.blocks)
    dall = lgb.Dataset(Xfit, yfit, weight=wfit, feature_name=names, params=lgb_params(args))
    dall.construct()
    del Xfit; gc.collect()
    z = np.zeros(len(Xe)); n = 0
    rowid = Dev['rowid'].reshape(-1).astype(str)
    for cfg in CONFIGS:
        for s_ in range(args.seeds):
            m = lgb.train(lgb_params(args, s_, cfg), dall, rounds[cfg])
            q = np.clip(m.predict(Xe), 1e-7, 1 - 1e-7)
            z += np.log(q / (1 - q)); n += 1
            log(f'  model {cfg} seed {s_ + 1}/{args.seeds} done')
    pred = 1 / (1 + np.exp(-(z / n + np.log(args.neg_frac))))
    sub = pd.DataFrame({'rowid': rowid, 'predicted_probability': pred})
    sub.to_csv(args.out, index=False, float_format='%.8g')
    check_submission(args.out, rowid)


def check_submission(path, rowid):
    with open(path, encoding='utf-8') as fh:
        assert fh.readline().strip() == 'rowid,predicted_probability'
    s = pd.read_csv(path, dtype={'rowid': str})
    assert len(s) == len(rowid) and not s['rowid'].duplicated().any() and set(s['rowid']) == set(rowid)
    v = s['predicted_probability'].to_numpy(np.float64)
    assert np.isfinite(v).all() and (v >= 0).all() and (v <= 1).all()
    log(f'Submission check passed: {len(s):,} rows -> {Path(path).resolve()}')


if __name__ == '__main__':
    main()
