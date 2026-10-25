#!/usr/bin/env python3
"""Huawei TechArena 2026 - v12 second stage (runs from the v11/v12 cache, no table or feature rebuild).

WHY
  The v11 LightGBM is trained on fold-table rows ("hybrid" tables, rescaled counts, cross-user embeddings) but
  scores evaluation rows built from the FULL table.  Those two feature distributions differ.  The v11 validation run
  already left a set of rows built exactly like evaluation rows, WITH labels: val_Xt.npy = every event of the last
  training day, features from the full pre-split table.  This script trains a second model on those rows
  (no train/score shift: evaluation rows are built the same way one day later) and blends / stacks it with v11.

HONEST SCORE
  5-fold GroupKFold by USER over the day-6 window; the score is the AUC on the first event per user of the held-out
  users (= how evaluation.csv is built), computed globally over all held-out rows like the leaderboard.  The single
  number of trees is chosen on the mean fold curve (one hyper-parameter over 5 folds), so the optimism is small.

USAGE
  # 1) score only (needs the v11 cache: val_Xt.npy val_yt.npy val_tev.npy val_first.npy val_names.json val_pred.npy)
  python stage2_v12.py --cache-dir huawei_cache_v11 --train train.csv
  # 2) after `python huawei_v12.py --mode submit --features-only 1 --cache-dir huawei_cache_v11`
  #    (adds sub_Xt.npy + sub_rowid.npy; keeps the v11 eval_logit.npy), write the submission:
  python stage2_v12.py --cache-dir huawei_cache_v11 --train train.csv --submit 1 --out submission_v12.csv
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import lightgbm as lgb


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def logit(p):
    p = np.clip(p.astype(np.float64), 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def val_users(cache, train_path, tev):
    f = cache / 'val_tev_users.npy'
    if f.exists():
        return np.load(f)
    # v11 did not save user ids: rebuild them exactly as parse_csv orders events (file order, stable sort by ts)
    log(f'val_tev_users.npy not in cache: reading user_id/timestamp from {train_path} (one light pass) ...')
    us, ts = [], []
    for df in pd.read_csv(train_path, usecols=['user_id', 'timestamp'], dtype={'user_id': str}, chunksize=2_000_000):
        us.append(df['user_id'].to_numpy()[::10])
        ts.append(df['timestamp'].to_numpy(np.int64)[::10])
    u, t = np.concatenate(us), np.concatenate(ts)
    order = np.argsort(t, kind='stable')
    codes = pd.factorize(u[order])[0].astype(np.int64)
    out = codes[tev]
    np.save(f, out)
    return out


def event_feats(z):
    """Main-model logit z (E*10,) -> event-relative stacking features (E*10, 6)."""
    Z = z.reshape(-1, 10)
    mx = Z.max(1, keepdims=True)
    e = np.exp(Z - mx)
    lse = mx + np.log(e.sum(1, keepdims=True))
    rk = (-Z).argsort(1, kind='stable').argsort(1) + 1.0
    f = np.stack([Z, Z - mx, Z - Z.mean(1, keepdims=True), rk, e / e.sum(1, keepdims=True),
                  np.broadcast_to(lse, Z.shape)], axis=2)
    return f.reshape(-1, 6).astype(np.float32)


STACK_NAMES = ['main_z', 'main_gap', 'main_dm', 'main_rk', 'main_sh', 'ev_main_lse']


def params(a, seed):
    return dict(objective='binary', metric='auc', learning_rate=a.lr, num_leaves=a.leaves, min_data_in_leaf=a.min_leaf,
                feature_fraction=a.ff, bagging_fraction=0.8, bagging_freq=1, lambda_l2=a.l2, max_bin=255,
                num_threads=a.threads, verbosity=-1, seed=seed, bagging_seed=seed, feature_fraction_seed=seed + 3,
                force_row_wise=True)


def cv(a, X, y, w, groups_ev, first_rows_mask, names):
    """User-grouped CV.  Returns (oof logits at the chosen round count, chosen rounds, AUC on first events)."""
    E = len(groups_ev)
    uniq = np.unique(groups_ev)
    fold_of = dict(zip(uniq, np.random.default_rng(5).integers(0, a.folds, len(uniq))))
    fold_ev = np.array([fold_of[g] for g in groups_ev])
    fold_row = np.repeat(fold_ev, 10)
    curves, boosters = [], []
    for k in range(a.folds):
        tr = fold_row != k
        va = (fold_row == k) & first_rows_mask
        dtr = lgb.Dataset(X[tr], label=y[tr], weight=w[tr], feature_name=names, free_raw_data=True)
        dva = lgb.Dataset(X[va], label=y[va], reference=dtr)
        rec = {}
        b = lgb.train(params(a, 17 + k), dtr, num_boost_round=a.max_trees, valid_sets=[dva], valid_names=['va'],
                      callbacks=[lgb.early_stopping(a.patience, verbose=False), lgb.record_evaluation(rec)])
        c = np.array(rec['va']['auc'])
        curves.append(c)
        boosters.append(b)
        log(f'   fold {k}: best {c.max():.5f} at {c.argmax() + 1} trees ({len(c)} grown)')
    L = max(len(c) for c in curves)
    M = np.mean([np.r_[c, np.full(L - len(c), c[-1])] for c in curves], axis=0)
    R = int(M.argmax()) + 1
    oof = np.zeros(len(y))
    for k, b in enumerate(boosters):
        m = fold_row == k
        oof[m] = b.predict(X[m], num_iteration=min(R, b.current_iteration()), raw_score=True)
    auc = roc_auc_score(y[first_rows_mask], oof[first_rows_mask])
    gain = np.sum([b.feature_importance('gain') for b in boosters], axis=0)
    return oof, R, auc, gain


def best_blend(y, zs, zb):
    best = (0.0, roc_auc_score(y, zs))
    for wgt in np.arange(0.05, 1.0001, 0.05):
        s = roc_auc_score(y, (1 - wgt) * zs + wgt * zb)
        if s > best[1]:
            best = (float(wgt), s)
    return best


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--cache-dir', default='huawei_cache_v11')
    p.add_argument('--train', default='train.csv')
    p.add_argument('--submit', type=int, default=0)
    p.add_argument('--out', default='submission_v12.csv')
    p.add_argument('--neg-frac', type=float, default=0.5, help='must equal the v11 --neg-frac')
    p.add_argument('--folds', type=int, default=5)
    p.add_argument('--first-weight', type=float, default=2.0, help='sample weight of first-event-per-user rows')
    p.add_argument('--lr', type=float, default=0.03)
    p.add_argument('--leaves', type=int, default=63)
    p.add_argument('--min-leaf', type=int, default=200)
    p.add_argument('--ff', type=float, default=0.5)
    p.add_argument('--l2', type=float, default=10.0)
    p.add_argument('--max-trees', type=int, default=3000)
    p.add_argument('--patience', type=int, default=200)
    p.add_argument('--seeds', type=int, default=3)
    p.add_argument('--refit-scale', type=float, default=1.1)
    p.add_argument('--threads', type=int, default=0)
    p.add_argument('--modes', default='blend,stack', help='which second-stage variants to evaluate')
    a = p.parse_args()
    a.threads = a.threads or None
    cache = Path(a.cache_dir)

    names = json.loads((cache / 'val_names.json').read_text())
    Xv = np.load(cache / 'val_Xt.npy', mmap_mode='r')
    yv = np.load(cache / 'val_yt.npy').astype(np.float32)
    tev = np.load(cache / 'val_tev.npy')
    first = np.load(cache / 'val_first.npy')
    zmain_v = logit(np.load(cache / 'val_pred.npy')) + np.log(a.neg_frac)
    users = val_users(cache, a.train, tev)
    isfirst_ev = np.isin(tev, first)
    first_rows = np.repeat(isfirst_ev, 10)
    w = np.where(first_rows, a.first_weight, 1.0).astype(np.float32)
    log(f'day-6 window: {len(tev):,} events ({isfirst_ev.sum():,} first-per-user), {Xv.shape[1]} features, '
        f'click rate {yv.mean():.4f}')
    auc_main = roc_auc_score(yv[first_rows], zmain_v[first_rows])
    log(f'v11 main model on first events (reference)      AUC {auc_main:.5f}')

    results = {}
    Xs = np.asarray(Xv, dtype=np.float32)
    for mode in a.modes.split(','):
        if mode == 'blend':
            X, nm = Xs, names
        else:
            X, nm = np.hstack([Xs, event_feats(zmain_v)]), names + STACK_NAMES
        log(f'second stage "{mode}": {X.shape[1]} features, user-grouped {a.folds}-fold CV ...')
        oof, R, auc, gain = cv(a, X, yv, w, users, first_rows, nm)
        wgt, auc_bl = best_blend(yv[first_rows], zmain_v[first_rows], oof[first_rows])
        log(f'   "{mode}" alone AUC {auc:.5f} | blended with v11 (weight {wgt:.2f} on stage 2) AUC {auc_bl:.5f} '
            f'| {R} trees')
        top = np.argsort(gain)[::-1][:15]
        log('   top features: ' + ', '.join(nm[i] for i in top))
        results[mode] = dict(R=R, auc=auc, wgt=wgt, auc_bl=auc_bl)
        del X
    best_mode = max(results, key=lambda m: results[m]['auc_bl'])
    rb = results[best_mode]
    log(f'BEST: "{best_mode}" blend weight {rb["wgt"]:.2f} -> {rb["auc_bl"]:.5f} (v11 alone {auc_main:.5f}, '
        f'gain {rb["auc_bl"] - auc_main:+.5f})')
    (cache / 'stage2_choice.json').write_text(json.dumps(dict(mode=best_mode, **rb, auc_main=auc_main)))
    if not a.submit:
        return

    # ------------------------------------------------------------------ submission
    for f in ('sub_Xt.npy', 'eval_logit.npy'):
        assert (cache / f).exists(), f'{f} missing: run huawei_v12.py --mode submit --features-only 1 first'
    sub_names = json.loads((cache / 'sub_names.json').read_text())
    assert sub_names == names, 'evaluation features differ from the validation features (different flags?)'
    Xe = np.load(cache / 'sub_Xt.npy', mmap_mode='r')
    zmain_e = np.load(cache / 'eval_logit.npy').astype(np.float64)
    if (cache / 'sub_rowid.npy').exists():
        rowid = np.load(cache / 'sub_rowid.npy', allow_pickle=True).astype(str)
    else:
        rowid = pd.read_csv('submission_v11.csv', dtype={'rowid': str})['rowid'].to_numpy()
    assert len(rowid) == len(zmain_e) == Xe.shape[0]
    log(f'main-model logit, mean: validation {zmain_v.mean():.3f} vs evaluation {zmain_e.mean():.3f} '
        f'(should be close; a big gap means the stacked variant is risky)')
    if best_mode == 'blend':
        Xtr, Xsc, nm = Xs, np.asarray(Xe, dtype=np.float32), names
    else:
        Xtr = np.hstack([Xs, event_feats(zmain_v)])
        Xsc = np.hstack([np.asarray(Xe, dtype=np.float32), event_feats(zmain_e)])
        nm = names + STACK_NAMES
    rounds = max(50, int(rb['R'] * a.refit_scale))
    dall = lgb.Dataset(Xtr, label=yv, weight=w, feature_name=nm)
    zb = np.zeros(len(rowid))
    for s in range(a.seeds):
        log(f'stage-2 final model seed {s + 1}/{a.seeds}: {rounds} trees on {len(yv):,} rows')
        b = lgb.train(params(a, 101 + s), dall, num_boost_round=rounds)
        zb += b.predict(Xsc, raw_score=True) / a.seeds
    z = (1 - rb['wgt']) * zmain_e + rb['wgt'] * zb
    pred = 1.0 / (1.0 + np.exp(-z))
    sub = pd.DataFrame({'rowid': rowid, 'predicted_probability': pred})
    assert not sub['rowid'].duplicated().any() and np.isfinite(pred).all()
    assert ((pred >= 0) & (pred <= 1)).all()
    sub.to_csv(a.out, index=False, float_format='%.9g')
    log(f'Wrote {len(sub):,} predictions to {Path(a.out).resolve()}')


if __name__ == '__main__':
    main()
