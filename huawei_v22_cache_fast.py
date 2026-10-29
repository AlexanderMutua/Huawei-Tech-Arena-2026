#!/usr/bin/env python3
"""Huawei TechArena v22: fast, cache-only validation and submission post-processing.

No SVD, MF, feature regeneration, LightGBM, raw train/eval parsing, or GPU.
Uses v19's four validation prediction vectors for diagnostics and its actual
baseline submission for an optional conservative event-aware recalibration.

IMPORTANT: the four validation models do NOT imply four submission models.
Without the corresponding four evaluation predictions, submission-time
ensembling those models is impossible. This script never claims otherwise.

Examples:
 python huawei_v22_cache_fast.py --mode inspect --cache-dir huawei_cache_v19
 python huawei_v22_cache_fast.py --mode validate --cache-dir huawei_cache_v19
 python huawei_v22_cache_fast.py --mode submit --cache-dir huawei_cache_v19 --source-submission submission_v19.csv --out submission_v22.csv
 python huawei_v22_cache_fast.py --mode compare --source-submission submission_v19.csv --anchor-submission submission_v11.csv

Validation cross-fits a second-stage model on disjoint first events of day 6;
this does not make day 6 an independent prospective test after repeated tuning.
Prefer a new temporal holdout for confident model selection.
"""
import argparse
import json
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
import joblib

J = 10
SPECS = ('baseline', 'baseline_shallow', 'expanded', 'expanded_shallow')
FEATURES = ('logit', 'centered_logit', 'event_z', 'gap_to_best',
            'gap_to_other_mean', 'event_logit_mean', 'event_logit_sd',
            'event_logit_range', 'top_gap', 'log_softmax_share',
            'rank', 'event_pmax', 'event_pmean')

def say(*msg):
    print(*msg, flush=True)

def logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-7, 1 - 1e-7)
    return np.log(p) - np.log1p(-p)

def sigmoid(z):
    z = np.clip(np.asarray(z, dtype=np.float64), -35, 35)
    return 1.0 / (1.0 + np.exp(-z))

def correct_sampling(p, neg_frac):
    # v19 trains with fraction neg_frac of negatives and corrects on submission.
    return sigmoid(logit(p) + np.log(neg_frac))

def raw_features(p):
    p = np.asarray(p, dtype=np.float64)
    if len(p) == 0 or len(p) % J:
        raise ValueError('Predictions must have complete contiguous groups of 10 candidates.')
    if not np.isfinite(p).all() or np.min(p) < 0 or np.max(p) > 1:
        raise ValueError('Invalid probabilities.')
    ep = p.reshape(-1, J)
    z = logit(ep)
    zm = z.mean(axis=1, keepdims=True)
    zs = np.maximum(z.std(axis=1, keepdims=True), 0.12)
    hi = z.max(axis=1, keepdims=True)
    lo = z.min(axis=1, keepdims=True)
    second = np.partition(z, -2, axis=1)[:, -2:-1]
    ez = np.exp(z - hi)
    logshare = z - hi - np.log(ez.sum(axis=1, keepdims=True))
    ranks = np.argsort(np.argsort(-z, axis=1, kind='stable'), axis=1, kind='stable') + 1
    broadcast = lambda a: np.broadcast_to(a, z.shape)
    arrays = (z, z-zm, (z-zm)/zs, z-hi,
              z - (z.sum(axis=1, keepdims=True)-z)/(J-1),
              broadcast(zm), broadcast(zs), broadcast(hi-lo),
              broadcast(hi-second), logshare, ranks,
              broadcast(ep.max(axis=1,keepdims=True)),
              broadcast(ep.mean(axis=1,keepdims=True)))
    return np.stack(arrays, axis=2).reshape(len(p), len(FEATURES)).astype(np.float32)

def cache_inspect(cache):
    say('Cache:', cache.resolve())
    for name in ['val_Xfit.npy','val_Xt.npy','val_yt.npy','val_tev.npy','val_first.npy',
                 *[f'val_pred_{s}.npy' for s in SPECS], 'val_names.json',
                 'sub_Xfit.npy', 'sub_Xt.npy', 'sub_yfit.npy', 'v19_selection.json']:
        f=cache/name
        if not f.exists():
            say(f'{name:32} MISSING'); continue
        shape = ''
        if f.suffix == '.npy':
            try:
                shape = str(np.load(f, mmap_mode='r').shape)
            except Exception as exc:
                shape = f'UNREADABLE: {exc}'
        say(f'{name:32} {f.stat().st_size/2**20:9.1f} MiB  {shape}')
    say('Evaluation feature arrays are absent; this script only reuses saved predictions.')

def validation_data(cache, neg_frac):
    names = ['val_yt.npy', 'val_tev.npy', 'val_first.npy', 'val_pred_baseline.npy']
    missing = [name for name in names if not (cache/name).is_file()]
    if missing:
        raise FileNotFoundError('Required cache entries missing: ' + ', '.join(missing))
    y = np.load(cache/'val_yt.npy').reshape(-1)
    tev = np.load(cache/'val_tev.npy').reshape(-1)
    first = np.load(cache/'val_first.npy').reshape(-1)
    n = len(tev)
    if len(y) != n*J: raise ValueError('val_yt has wrong shape relative to val_tev')
    if not np.isin(np.unique(y), [0,1]).all(): raise ValueError('Nonbinary validation target')
    chosen = np.isin(tev, first)
    if chosen.sum() == 0: raise ValueError('No first events match val_first')
    preds = {}
    for spec in SPECS:
        f = cache/f'val_pred_{spec}.npy'
        if f.exists():
            q = np.load(f).reshape(-1)
            if len(q) != len(y): raise ValueError(f'Wrong shape in {f.name}')
            preds[spec] = correct_sampling(q, neg_frac)
    return y.astype(np.uint8), chosen, preds

def event_rows(event_mask):
    return np.repeat(np.asarray(event_mask, dtype=bool), J)

def auc(y, p, ev):
    idx = event_rows(ev)
    if np.unique(y[idx]).size < 2: return float('nan')
    return float(roc_auc_score(y[idx],p[idx]))

def fit_meta(x, y, evmask, C):
    idx = event_rows(evmask)
    scaler = StandardScaler()
    xx = scaler.fit_transform(x[idx]); yy = y[idx]
    m = LogisticRegression(C=C, max_iter=160, random_state=42, solver='lbfgs')
    m.fit(xx, yy)
    return scaler, m

def pred_meta(model, x):
    scaler, clf = model
    return clf.predict_proba(scaler.transform(x))[:,1]

def partition_events(first, seed):
    # Deterministic shuffled disjoint event partitions, not individual rows.
    ids = np.flatnonzero(first)
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)
    folds = np.array_split(ids, 3)
    return folds

def build_validation(cache, neg_frac, seed, min_gain, report_name):
    y, first, preds = validation_data(cache, neg_frac)
    base = preds['baseline']
    baseline_auc = auc(y, base, first)
    say(f'Validation: {len(y):,} rows, {first.sum():,} first events')
    say(f'Baseline AUC (first-event) {baseline_auc:.7f}')
    diagnostic = {}
    for name,p in preds.items():
        diagnostic[name] = {'first_auc': auc(y,p,first),
                            'all_auc': float(roc_auc_score(y,p))}
        say(f'  {name:22s}: first {diagnostic[name]["first_auc"]:.7f} | all {diagnostic[name]["all_auc"]:.7f}')
    # Model-level blends are diagnostic only, not submission-capable.
    diag_blends=[]
    for name,p in preds.items():
        if name=='baseline': continue
        for w in (.25,.5,.75):
            b = (1-w)*base + w*p
            diag_blends.append({'model':name,'weight':w,'first_auc':auc(y,b,first)})
    if diag_blends:
        top = max(diag_blends,key=lambda x:x['first_auc'])
        say('Best diagnostic model blend (NOT submission-capable):',top)
    x=raw_features(base)
    folds=partition_events(first,seed)
    n_events=len(first)
    results=[]
    # Use cross-fitting so the postranker cannot train on the same event it scores.
    for C in (0.001,0.01,0.1):
        oof=np.full(len(y),np.nan,dtype=np.float64)
        for ids in folds:
            test=np.zeros(n_events,dtype=bool); test[ids]=True
            train=first & ~test
            fitted=fit_meta(x,y,train,C)
            r=event_rows(test)
            oof[r]=pred_meta(fitted,x[r])
        if not np.isfinite(oof[event_rows(first)]).all():
            raise RuntimeError('Incomplete cross-fitted predictions')
        for w in (.1,.25,.5):
            q=base.copy()
            r=event_rows(first)
            q[r]=(1-w)*base[r] + w*oof[r]
            fold_gains=[]
            for ids in folds:
                fm=np.zeros(n_events,dtype=bool); fm[ids]=True
                fold_gains.append(auc(y,q,fm)-auc(y,base,fm))
            results.append({'C':C,'weight':w,'auc':auc(y,q,first),
                            'gain':auc(y,q,first)-baseline_auc,
                            'fold_gains':fold_gains})
    best=max(results,key=lambda r:r['auc'])
    accept = (best['gain'] >= min_gain and all(g > 0 for g in best['fold_gains']))
    # Training on all first-event labels still carries selection bias after these experiments.
    metadata = {'version':22,'neg_frac':neg_frac,'seed':seed,'min_gain':min_gain,
                'baseline_first_auc':baseline_auc,'models':diagnostic,
                'best_diagnostic_blends':sorted(diag_blends,key=lambda x:-x['first_auc'])[:5],
                'postrank_best':best,'postrank_accept':bool(accept),
                'notes': 'The selected postranker is exploratory: repeated day-6 experiments bias model selection. '
                         'Other v19 model predictions are not available for submission.'}
    manifest=cache/report_name
    manifest.write_text(json.dumps(metadata,indent=2))
    model_path=cache/'v22_meta_model.joblib'
    if accept:
        joblib.dump(fit_meta(x,y,first,best['C']),model_path)
        say('ACCEPT post-ranker provisionally (validation only):', best)
    else:
        if model_path.exists(): model_path.unlink()
        say('REJECT post-ranker: no consistent gain beyond minimum threshold:',best)
    say('Saved',manifest)
    return metadata

def read_submission(path):
    df=pd.read_csv(path,dtype={'rowid':str})
    if list(df.columns)!=['rowid','predicted_probability']:
        raise ValueError('Require exactly rowid,predicted_probability columns')
    if df.rowid.isna().any() or df.rowid.duplicated().any():
        raise ValueError('Missing or duplicate rowid')
    p=df.predicted_probability.to_numpy(dtype=np.float64)
    if len(p)%J or len(p)==0 or not np.isfinite(p).all() or (p<0).any() or (p>1).any():
        raise ValueError('Invalid submission probabilities or incomplete 10-item events')
    return df,p

def submission_compare(source, anchor):
    a,pa=read_submission(source)
    b,pb=read_submission(anchor)
    if len(a)!=len(b) or set(a.rowid)!=set(b.rowid):
        raise ValueError('Submission rowid sets differ')
    bb=b.set_index('rowid').loc[a.rowid]
    pb=bb.predicted_probability.to_numpy(np.float64)
    corr=float(np.corrcoef(pa,pb)[0,1])
    say('Rows:',len(pa),'Pearson correlation:',f'{corr:.6f}',
        'mean abs difference:', f'{np.mean(np.abs(pa-pb)):.6f}')
    say('The comparison has no labels; it cannot establish which model is better.')

def make_submission(cache, source, output, report_name, force_copy=False):
    meta_file=cache/report_name
    if not meta_file.exists(): raise FileNotFoundError('Run --mode validate first: '+str(meta_file))
    meta=json.loads(meta_file.read_text())
    df,p=read_submission(source)
    if meta['postrank_accept']:
        model_path=cache/'v22_meta_model.joblib'
        if not model_path.exists():raise FileNotFoundError(model_path)
        x=raw_features(p)
        mp=pred_meta(joblib.load(model_path),x)
        weight=meta['postrank_best']['weight']
        result=(1-weight)*p+weight*mp
        say(f'Applying event postranker with weight {weight}')
    else:
        if not force_copy:
            say('No consistent OOF gain. No submission written; do not waste leaderboard attempt.')
            say('Use --allow-copy only to make an exact baseline copy.')
            return
        result=p.copy()
        say('Writing baseline copy (not a new model)')
    if not np.isfinite(result).all() or np.min(result)<0 or np.max(result)>1:
        raise ValueError('Invalid adjusted predictions')
    out=Path(output)
    if out.resolve()==Path(source).resolve(): raise ValueError('Output would overwrite baseline')
    pd.DataFrame({'rowid':df.rowid,'predicted_probability':result}).to_csv(out,index=False,float_format='%.9g')
    say(f'Wrote {len(result):,} rows to {out.resolve()}')

def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--cache-dir',default='huawei_cache_v19')
    parser.add_argument('--mode',choices=['inspect','validate','submit','compare'],default='inspect')
    parser.add_argument('--source-submission',default='submission_v19.csv')
    parser.add_argument('--anchor-submission',default='submission_v11.csv')
    parser.add_argument('--out',default='submission_v22.csv')
    parser.add_argument('--neg-frac',type=float,default=.35)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--min-gain',type=float,default=.0005)
    parser.add_argument('--allow-copy',action='store_true')
    parser.add_argument('--report-name',default='v22_selection.json')
    args=parser.parse_args()
    if not (0<args.neg_frac<=1): parser.error('neg-frac must be in (0,1]')
    cache=Path(args.cache_dir)
    if args.mode in ('inspect','validate','submit') and not cache.is_dir():
        parser.error(f'Cache folder not found: {cache}')
    if args.mode=='inspect': cache_inspect(cache)
    elif args.mode=='validate': build_validation(cache,args.neg_frac,args.seed,args.min_gain,args.report_name)
    elif args.mode=='submit': make_submission(cache,args.source_submission,args.out,args.report_name,args.allow_copy)
    else: submission_compare(args.source_submission,args.anchor_submission)

if __name__=='__main__':
    main()
