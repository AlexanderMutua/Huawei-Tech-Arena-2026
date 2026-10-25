#!/usr/bin/env python3
"""Huawei v21: fast, leakage-conscious post-ranker based on existing v19 cache.

No SVD, MF, LightGBM retraining, or raw CSV parsing. Needs:
  huawei_cache_v19/val_pred_baseline.npy, val_yt.npy, val_tev.npy, val_first.npy
  submission_v19.csv

Usage:
 python huawei_v21_cache_v19.py --mode inspect --cache-dir huawei_cache_v19
 python huawei_v21_cache_v19.py --mode validate --cache-dir huawei_cache_v19
 python huawei_v21_cache_v19.py --mode submit --cache-dir huawei_cache_v19 --source-submission submission_v19.csv --out submission_v21.csv

Validation uses disjoint event partitions of day 6 to compare the baseline with a
cross-fitted logistic post-ranker. This is an exploratory check, not an unbiased
estimate after multiple experiments on the same holdout. By default, if the
post-ranker does not produce consistent held-out gains it preserves v19 values.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
import joblib

J=10

def say(*a): print(*a,flush=True)

def logit(p):
    p=np.clip(np.asarray(p,dtype=np.float64),1e-6,1-1e-6)
    return np.log(p)-np.log1p(-p)

def sigmoid(x):
    z=np.clip(x,-30,30)
    return 1/(1+np.exp(-z))

def features(probs):
    """Candidate-list features requiring only the ten model probabilities.
    No labels, user identifiers, item identifiers, or new embeddings.
    Each feature is computed within one event; never across unrelated rows.
    """
    p=np.asarray(probs,dtype=np.float64)
    if len(p)%J: raise ValueError('Expected ten contiguous candidate rows per event')
    e=p.reshape(-1,J)
    z=logit(e)
    zmean=z.mean(1,keepdims=True)
    zstd=np.maximum(z.std(1,keepdims=True),0.1)
    high=np.max(z,axis=1,keepdims=True)
    low=np.min(z,axis=1,keepdims=True)
    ranks=np.argsort(np.argsort(-z,axis=1,kind='stable'),axis=1,kind='stable')+1
    ez=np.exp(np.clip(z-high,-50,0))
    shares=ez/ez.sum(axis=1,keepdims=True)
    ordered=np.sort(z,axis=1)
    second=ordered[:,-2,None]
    # Raw logit, candidate-centred logit, rank and individual difference from
    # strongest alternative. Robust to changes in the intercept after negative sampling correction.
    zothers=(z.sum(1,keepdims=True)-z)/(J-1)
    cols=[z,(z-zmean)/zstd,z-zmean,z-high,z-zothers,
          np.broadcast_to(high-low,z.shape),np.broadcast_to(high-second,z.shape),
          np.broadcast_to(zstd,z.shape),ranks.astype(float),shares,
          np.broadcast_to(zmean,z.shape)]
    names=['logit','event_z','centered_logit','gap_to_best','gap_to_other_mean',
           'event_range','top_margin','event_sd','rank','softmax_share','event_mean']
    return np.stack(cols,axis=-1).reshape(-1,len(cols)).astype(np.float32),names

def load_validation(cache, neg_frac):
    paths=[cache/'val_pred_baseline.npy',cache/'val_yt.npy',cache/'val_tev.npy',cache/'val_first.npy']
    missing=[str(p) for p in paths if not p.exists()]
    if missing: raise FileNotFoundError('Missing v19 validation files: '+', '.join(missing))
    p=np.load(paths[0]).astype(np.float64)
    y=np.load(paths[1]).astype(np.uint8)
    tev=np.load(paths[2]); first=np.load(paths[3])
    if len(y)!=len(p) or len(y)!=len(tev)*J or len(y)%J:
        raise ValueError('v19 validation cache dimensions are inconsistent')
    mask=np.isin(tev,first)
    if not mask.any(): raise ValueError('No first-event validation rows found')
    # v19 validation predictions are from models trained using downsampled negatives.
    # v19 applies the correction below when generating its final submission.
    corrected=sigmoid(logit(p)+np.log(neg_frac))
    return corrected,y,mask

def index_events(mask):
    return np.flatnonzero(np.repeat(mask,J))

def metrics(y,p,events):
    idx=index_events(events)
    return roc_auc_score(y[idx],p[idx])

def model_fit(x,y,events,C):
    idx=index_events(events)
    scaler=StandardScaler()
    xx=scaler.fit_transform(x[idx]); yy=y[idx]
    m=LogisticRegression(C=C,max_iter=220,solver='lbfgs',random_state=42)
    m.fit(xx,yy)
    return scaler,m

def model_predict(bundle,x):
    sc,m=bundle
    return m.predict_proba(sc.transform(x))[:,1]

def validate(cache,neg_frac,seed,minimum_gain):
    p,y,first=load_validation(cache,neg_frac)
    x,names=features(p)
    n=len(first)
    chosen=np.flatnonzero(first)
    rng=np.random.default_rng(seed)
    rng.shuffle(chosen)
    # Two-way cross fitting within FIRST events only, so the model is never
    # evaluated on the exact events it learned from.
    half=len(chosen)//2
    halves=[chosen[:half],chosen[half:]]
    baseline=metrics(y,p,first)
    say(f'v19 validation baseline: first-event AUC={baseline:.6f}, {len(chosen):,} events')
    results=[]
    for C in (0.0003,0.003,0.03):
        out=np.full(len(y),np.nan)
        for train_ids,test_ids in ((halves[0],halves[1]),(halves[1],halves[0])):
            tr=np.zeros(n,bool); tr[train_ids]=True
            te=np.zeros(n,bool); te[test_ids]=True
            bundle=model_fit(x,y,tr,C)
            ii=index_events(te)
            out[ii]=model_predict(bundle,x[ii])
        if np.isnan(out[index_events(first)]).any(): raise AssertionError('Incomplete crossfit')
        for w in (0.25,0.5,0.75,1.0):
            pred=np.where(np.isfinite(out),(1-w)*p+w*np.nan_to_num(out,nan=0.0),p)
            score=metrics(y,pred,first)
            parts=[]
            for test_ids in halves:
                te=np.zeros(n,bool);te[test_ids]=True
                parts.append((metrics(y,pred,te),metrics(y,p,te)))
            results.append(dict(C=C,weight=w,auc=score,gain=score-baseline,
                                fold_gains=[a-b for a,b in parts]))
    best=max(results,key=lambda q:q['auc'])
    robust=best['gain']>=minimum_gain and all(g>0 for g in best['fold_gains'])
    # Train the post-ranker on all first events for application to the later test day.
    bundle=model_fit(x,y,first,best['C']) if robust else None
    manifest={'baseline_auc':baseline,'best':best,'use_postrank':bool(robust),
              'minimum_gain':minimum_gain,'feature_names':names,
              'warning':'day-6 post-ranking can overfit, even with crossfitting; leaderboard improvement is unproven'}
    (cache/'v21_meta_selection.json').write_text(json.dumps(manifest,indent=2))
    if bundle is not None: joblib.dump(bundle,cache/'v21_meta_model.joblib')
    say('Post-ranker candidate:',json.dumps(best))
    say('Decision:', 'ACCEPT exploratory meta-model' if robust else 'REJECT meta-model; preserve original v19 predictions')
    say('Saved:',cache/'v21_meta_selection.json')
    return manifest

def inspect(cache):
    say('v19 cache inspection:',cache.resolve())
    for name in ('val_Xfit.npy','val_Xt.npy','val_yt.npy','val_tev.npy','val_first.npy',
                 'val_pred_baseline.npy','val_pred_expanded.npy','val_names.json',
                 'sub_Xfit.npy','sub_Xt.npy','sub_yfit.npy','v19_selection.json'):
        path=cache/name
        if not path.exists():say(f'  {name:28} MISSING');continue
        if path.suffix=='.npy':
            try:
                arr=np.load(path,mmap_mode='r');shape=str(arr.shape)
            except Exception:shape='unreadable'
        else:shape=''
        say(f'  {name:28} {path.stat().st_size/2**20:9.1f} MiB  {shape}')
    say('NOTE: original v19 does NOT save sub_Xt.npy or val_Xt.npy.')
    say('This tool reuses v19 validation predictions and the finished v19 submission.')

def submit(cache,src,out,force):
    manifest_file=cache/'v21_meta_selection.json'
    if not manifest_file.exists():raise FileNotFoundError('Run --mode validate first')
    manifest=json.loads(manifest_file.read_text())
    src=Path(src)
    if not src.is_file():raise FileNotFoundError(f'Original v19 submission not found: {src}')
    df=pd.read_csv(src,dtype={'rowid':str})
    if list(df.columns)!=['rowid','predicted_probability']:
        raise ValueError('Submission must have rowid,predicted_probability columns in this order')
    if df.rowid.duplicated().any():raise ValueError('Duplicate row IDs')
    p=df.predicted_probability.to_numpy(np.float64)
    if len(p)%J or not np.isfinite(p).all() or (p<0).any() or (p>1).any():
        raise ValueError('Invalid submission probabilities or incomplete events')
    if not manifest['use_postrank'] and not force:
        say('No validated post-ranker gain; retaining v19 predictions exactly')
        final=p
    else:
        model_file=cache/'v21_meta_model.joblib'
        if not model_file.exists():
            if force: raise FileNotFoundError('No trained meta-model: it failed validation; cannot force without a model.')
            raise FileNotFoundError(model_file)
        x,_=features(p)
        post=model_predict(joblib.load(model_file),x)
        w=manifest['best']['weight']
        final=(1-w)*p+w*post
        say('Applying meta-model weight',w)
    if not np.isfinite(final).all() or (final<0).any() or (final>1).any():
        raise ValueError('Invalid output probabilities')
    pd.DataFrame({'rowid':df.rowid,'predicted_probability':final}).to_csv(out,index=False,float_format='%.9g')
    say(f'Wrote {len(final):,} rows to {Path(out).resolve()}')
    if not manifest['use_postrank']:
        say('This is effectively a v19 copy; do NOT waste a leaderboard submission on it.')


def main():
    ap=argparse.ArgumentParser(description='Huawei v19 cache-first, fast post-ranker')
    ap.add_argument('--cache-dir',default='huawei_cache_v19')
    ap.add_argument('--mode',choices=['inspect','validate','submit'],default='inspect')
    ap.add_argument('--source-submission',default='submission_v19.csv')
    ap.add_argument('--out',default='submission_v21.csv')
    ap.add_argument('--neg-frac',type=float,default=0.35,
                    help='v19 negative sampling rate, defaults to .35')
    ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--min-gain',type=float,default=0.0005)
    ap.add_argument('--force',action='store_true',help='apply accepted post-ranker; does not bypass missing model')
    args=ap.parse_args()
    cache=Path(args.cache_dir)
    if not cache.exists():raise FileNotFoundError(cache)
    if args.mode=='inspect':inspect(cache)
    elif args.mode=='validate':validate(cache,args.neg_frac,args.seed,args.min_gain)
    else:submit(cache,args.source_submission,args.out,args.force)
if __name__=='__main__':main()
