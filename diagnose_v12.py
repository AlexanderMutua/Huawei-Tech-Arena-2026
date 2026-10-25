#!/usr/bin/env python3
"""Where is the AUC lost?  Runs in seconds from the v11 cache (val_Xt/val_yt/val_tev/val_first/val_names/val_pred).

    python diagnose_v12.py --cache-dir huawei_cache_v11

Splits the official-like hold-out AUC (first event per user) into
  * EVENT part : does the user click anything in this event?   (AUC of the event's P(any click))
  * ITEM part  : which of the 10 items?                         (top-1 accuracy / mean rank among clicked events)
and two oracles that show the headroom of each part:
  * perfect event part : model's within-event shares x TRUE any-click
  * perfect item part  : model's P(any click) given to the TRUE item only
plus the AUC by segment (cold / warm users, repeat vs new items, history length).
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--cache-dir', default='huawei_cache_v11')
    a = p.parse_args()
    c = Path(a.cache_dir)
    names = json.loads((c / 'val_names.json').read_text())
    X = np.load(c / 'val_Xt.npy', mmap_mode='r')
    y = np.load(c / 'val_yt.npy').astype(np.float64)
    tev = np.load(c / 'val_tev.npy')
    first = np.isin(tev, np.load(c / 'val_first.npy'))
    pr = np.clip(np.load(c / 'val_pred.npy').astype(np.float64), 1e-7, 1 - 1e-7)
    rows = np.repeat(first, 10)
    Y = y[rows].reshape(-1, 10)
    P = pr[rows].reshape(-1, 10)
    col = lambda n: np.asarray(X[rows, names.index(n)], dtype=np.float64).reshape(-1, 10) if n in names else None

    any_y = Y.max(1)
    any_p = 1 - np.prod(1 - P, axis=1)
    share = P / P.sum(1, keepdims=True)
    print(f'first events: {len(Y):,} | events with a click {any_y.mean():.3f} | item click rate {Y.mean():.4f}')
    print(f'\nGLOBAL AUC (leaderboard-like)                       {roc_auc_score(Y.ravel(), P.ravel()):.5f}')
    print(f'EVENT part: AUC of P(any click) vs any click          {roc_auc_score(any_y, any_p):.5f}')
    ck = any_y > 0
    rk = (-P[ck]).argsort(1).argsort(1)[np.arange(ck.sum()), Y[ck].argmax(1)] + 1
    print(f'ITEM part : clicked events, top-1 acc {np.mean(rk == 1):.3f} | top-3 {np.mean(rk <= 3):.3f} '
          f'| mean rank {rk.mean():.2f} (random 5.5)')
    # within-event AUC (pairs inside the same event only)
    wa = np.mean((10 - rk) / 9.0)
    print(f'           within-event AUC                            {wa:.5f}')
    o1 = share * any_y[:, None]
    # perfect item part: same scores, but inside each clicked event the true item swaps places with the top item
    o2 = P.copy()
    e = np.flatnonzero(ck)
    ti, tp = Y[e].argmax(1), P[e].argmax(1)
    v_true, v_top = o2[e, ti].copy(), o2[e, tp].copy()
    o2[e, ti], o2[e, tp] = v_top, v_true
    print(f'\nORACLE perfect event part (true any-click x shares)  {roc_auc_score(Y.ravel(), o1.ravel() + 1e-12 * P.ravel()):.5f}')
    print(f'ORACLE perfect item part  (true item swapped to top) {roc_auc_score(Y.ravel(), o2.ravel()):.5f}')
    print('   -> the larger oracle gain shows where the next features should go')

    print('\nSEGMENTS (global AUC within the segment, share of rows, item click rate)')
    def seg(name, m):
        m = np.broadcast_to(m, Y.shape)
        if m.sum() < 1000 or Y[m].min() == Y[m].max():
            return
        print(f'  {name:38s} AUC {roc_auc_score(Y[m], P[m]):.4f} | rows {m.mean():6.1%} | ctr {Y[m].mean():.4f}')
    lab = col('user_lab_events_all')
    if lab is not None:
        seg('user with 0 labelled past events', lab == 0)
        seg('user with 1-5 labelled past events', (lab >= 1) & (lab <= 5))
        seg('user with >5 labelled past events', lab > 5)
    hl = col('hist_len')
    if hl is not None:
        seg('history length < 5', hl < 5)
        seg('history length 5-19', (hl >= 5) & (hl < 20))
        seg('history length 20', hl >= 20)
    rep = col('cand_ext_cnt')
    if rep is not None:
        seg('candidate clicked before by user', rep > 0)
        seg('candidate new to user', rep == 0)
        evrep = (rep > 0).any(1, keepdims=True)
        seg('event has no repeat candidate', ~evrep)
    kn = col('cand_emb_known')
    if kn is not None:
        seg('candidate without embedding', kn == 0)
    sl = col('since_last_click_h')
    if sl is not None:
        seg('last click < 1h ago', sl < 1)
        seg('last click 1-24h ago', (sl >= 1) & (sl < 24))
        seg('last click > 24h ago', sl >= 24)


if __name__ == '__main__':
    main()
