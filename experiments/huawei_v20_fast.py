#!/usr/bin/env python3
"""Huawei v20: fast cache-only LightGBM experiments based on v11.

NO PPMI/SVD/MF/conditional-logit recomputation. Requires the previously built
huawei_cache_v11 feature files. Never overwrites that cache.

Examples:
 python huawei_v20_fast.py --cache-dir huawei_cache_v11 --mode inspect
 python huawei_v20_fast.py --cache-dir huawei_cache_v11 --mode validate
 python huawei_v20_fast.py --cache-dir huawei_cache_v11 --mode submit --train train.csv --evaluation evaluation.csv.gz

Use --source-submission submission_v11.csv instead of --evaluation if the saved
submission contains rowids in the original evaluation CSV order.
"""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import lightgbm as lgb


def say(*a):
    print(time.strftime('[%H:%M:%S]'), *a, flush=True)


def discover(cache):
    for name in ['val_Xfit.npy','val_yfit.npy','val_Xt.npy','val_yt.npy','val_tev.npy','val_first.npy','val_names.json',
                 'sub_Xfit.npy','sub_Xt.npy','sub_yfit.npy','val_best_iter.txt']:
        p=cache/name
        say(f'{name:22s}',f'{p.stat().st_size/1048576:.1f} MiB' if p.exists() else 'MISSING')


def augment(X,names,group=10):
    """Only deterministic transformations of already-causal v11 features.
    No labels/target statistics involved; safe to apply equally to fit/holdout/test.
    """
    names=list(names)
    cols=[]; new=[]
    def feat(n, values):
        if n not in names and n not in new:
            cols.append(np.asarray(values,dtype=np.float32).reshape(-1,1));new.append(n)
    def get(n):
        return X[:,names.index(n)] if n in names else None
    def div(a,b):return a/(b+1e-4)
    for a,b in [('item_ctr','item_ctr_w'),('item_ctr','item_tb_ctr'),('cl_p','item_ctr'),
                ('cand_ext_cnt','expo_noclick'),('xcos','negsim32'),
                ('item_pop24h','item_pop72h'),('decay6','decay48'),
                ('cl_p','ev_cl_p0'),('cosp32','negsim32')]:
        aa,bb=get(a),get(b)
        if aa is not None and bb is not None:
            feat('fast_difference_'+a+'_'+b,aa-bb)
            if a in ('cl_p','item_ctr','cand_ext_cnt'):
                feat('fast_ratio_'+a+'_'+b,div(aa,bb))
    if get('cand_ext_cnt') is not None and get('expo_noclick') is not None:
        feat('fast_repeat_vs_fatigue',np.log1p(np.maximum(get('cand_ext_cnt'),0))-
             np.log1p(np.maximum(get('expo_noclick'),0)))
    if get('cl_p') is not None and get('ev_cl_p0') is not None:
        feat('fast_cl_conditional',div(get('cl_p'),np.maximum(1-get('ev_cl_p0'),0)))
    if get('item_ctr') is not None and get('item_log_imp') is not None:
        feat('fast_ctr_support',get('item_ctr')*np.log1p(np.maximum(get('item_log_imp'),0)))
    if get('hist_len') is not None and get('cand_ext_cnt') is not None:
        feat('fast_repeat_hist_fraction',div(get('cand_ext_cnt'),get('hist_len')+1))
    if get('cl_p') is not None and get('item_ctr') is not None:
        feat('fast_cl_item_interaction',get('cl_p')*get('item_ctr'))
    # Candidate-relative transformations; rows are ten contiguous candidates per event.
    if len(X)%group: raise ValueError('Cache feature matrix is not divisible by 10')
    for n in ['cl_p','item_ctr','item_ctr_w','cand_ext_cnt','negsim32','cosp32','imp_resid','ui_ctr']:
        v=get(n)
        if v is None:continue
        a=np.asarray(v,dtype=np.float32).reshape(-1,group)
        finite=np.isfinite(a)
        count=finite.sum(axis=1,keepdims=True)
        safe=np.where(finite,a,0.0)
        mean=safe.sum(axis=1,keepdims=True)/np.maximum(count,1)
        variance=(np.where(finite,(a-mean)**2,0)).sum(axis=1,keepdims=True)/np.maximum(count,1)
        std=np.sqrt(variance+1e-6)
        feat('fast_z_'+n,np.where(finite,(a-mean)/std,np.nan))
        if n in ('cl_p','item_ctr','cosp32'):
            hi=np.max(np.where(finite,a,-np.inf),axis=1,keepdims=True)
            lo=np.min(np.where(finite,a,np.inf),axis=1,keepdims=True)
            span=np.where(np.isfinite(hi-lo),hi-lo,0)
            feat('fast_range_'+n,np.repeat(span,group,axis=1))
    if not cols:return X,names
    return np.concatenate([np.asarray(X,dtype=np.float32),*cols],axis=1),names+new


def auc(yt,p,rows=None):
    if rows is not None:yt,p=yt[rows],p[rows]
    return roc_auc_score(yt,p)


def params(args,kind):
    kw=dict(objective='binary',metric='auc',learning_rate=0.045,num_leaves=63,
            min_data_in_leaf=250,lambda_l2=25,feature_fraction=0.65,
            bagging_fraction=0.85,bagging_freq=1,max_bin=127,
            num_threads=args.threads,verbosity=-1,seed=42,force_row_wise=True)
    if kind=='baseline':kw.update(learning_rate=0.03,num_leaves=127,min_data_in_leaf=300,
                                 lambda_l2=20,feature_fraction=0.4,max_bin=255,seed=7)
    if kind=='regularized':kw.update(num_leaves=31,min_data_in_leaf=450,lambda_l2=45)
    return kw


def load_cached(cache,tag):
    names=json.loads((cache/'val_names.json').read_text())
    fit=np.load(cache/f'{tag}_Xfit.npy',mmap_mode='r')
    xt=np.load(cache/f'{tag}_Xt.npy',mmap_mode='r')
    if fit.shape[1]!=len(names) or xt.shape[1]!=len(names):
        raise ValueError('Cached feature dimensions do not match val_names.json; cache may belong to a different run.')
    return fit,xt,names


def make_labels_from_csv(path,nrows,nfolds=3,block_hours=24,neg_frac=.5,chunk=500000):
    """Reproduce v11's exact sorted/grouped fit label vector without embeddings.
    Assumes original v11 defaults: fold=3, table-mode hybrid, block=24h, neg-frac=.5.
    """
    say('Reconstructing submission training labels from CSV (one-time operation).')
    users={};codes=[];tss=[];ys=[]
    for df in pd.read_csv(path,usecols=['user_id','timestamp','clicked'],dtype={'user_id':str},chunksize=chunk):
        if len(df)%10:raise ValueError('CSV chunks must contain multiples of 10 rows')
        uu=df['user_id'].to_numpy()[::10]
        missing=pd.unique(uu[~pd.Series(uu).isin(users).to_numpy()])
        for u in missing:users[u]=len(users)
        codes.append(np.fromiter((users[u] for u in uu),dtype=np.int32,count=len(uu)))
        tss.append(df['timestamp'].to_numpy(np.int64)[::10]);ys.append(df['clicked'].to_numpy(np.uint8).reshape(-1,10))
    u=np.concatenate(codes);ts=np.concatenate(tss);y=np.concatenate(ys)
    order=np.argsort(ts,kind='stable');u=u[order];ts=ts[order];y=y[order]
    cutoff=int((ts.max()//86400+1)*86400)
    ev=np.flatnonzero(ts<cutoff)
    tb0=(int(ts.min())//(block_hours*3600))*(block_hours*3600)
    blk=((ts[ev]-tb0)//(block_hours*3600)).astype(np.int64)
    folds=np.random.default_rng(2026).integers(0,nfolds,len(users))
    nb=int(blk.max())+1
    grp=folds[u[ev]]*nb+blk
    o=np.lexsort((ts[ev],grp));ev=ev[o]
    yf=y[ev].reshape(-1)
    keep=(yf==1)|(np.random.default_rng(0).random(len(yf))<neg_frac)
    out=yf[keep].astype(np.float32)
    if len(out)!=nrows:raise ValueError(f'Label reconstruction mismatch: {len(out)} != cached {nrows}. '
                                        'Verify your v11 fold/block/negative sampling settings and input data.')
    return out


def rowids_from_source(path,expected):
    df=pd.read_csv(path,usecols=['rowid'],dtype={'rowid':str})
    if len(df)!=expected:raise ValueError('Rowid count mismatch')
    if df.rowid.duplicated().any():raise ValueError('Duplicate rowids')
    return df.rowid.to_numpy()


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--cache-dir',default='huawei_cache_v11')
    ap.add_argument('--mode',choices=['inspect','validate','submit'],default='validate')
    ap.add_argument('--train',default='train.csv')
    ap.add_argument('--evaluation',default='evaluation.csv.gz')
    ap.add_argument('--source-submission',default=None,help='Existing submission CSV, for original-order rowids')
    ap.add_argument('--out',default='submission_v20_fast.csv')
    ap.add_argument('--threads',type=int,default=4)
    ap.add_argument('--max-rounds',type=int,default=900)
    ap.add_argument('--nfolds',type=int,default=3)
    ap.add_argument('--neg-frac',type=float,default=.5)
    ap.add_argument('--block-hours',type=int,default=24)
    ap.add_argument('--rounds',type=int,default=0,help='Override final number of boosting rounds')
    args=ap.parse_args();cache=Path(args.cache_dir)
    discover(cache)
    if args.mode=='inspect':return
    selection_file=Path('huawei_v20_selection.json')
    if args.mode=='validate':
        fit,xt,names=load_cached(cache,'val')
        yf=np.load(cache/'val_yfit.npy',mmap_mode='r')
        yt=np.load(cache/'val_yt.npy',mmap_mode='r')
        tev=np.load(cache/'val_tev.npy');first=np.load(cache/'val_first.npy')
        rows=np.flatnonzero(np.repeat(np.isin(tev,first),10))
        if len(yf)!=len(fit) or len(yt)!=len(xt):raise ValueError('Inconsistent validation cache')
        best=None
        for kind,add in [('baseline',False),('enhanced',True),('regularized',True)]:
            say('Trying',kind)
            X,nms=augment(fit,names) if add else (fit,names)
            V,_=augment(xt,names) if add else (xt,names)
            ds=lgb.Dataset(X,label=yf,feature_name=nms,free_raw_data=False)
            dv=lgb.Dataset(V[rows],label=yt[rows],reference=ds,free_raw_data=False)
            booster=lgb.train(params(args,kind),ds,num_boost_round=args.max_rounds,
                              valid_sets=[dv],callbacks=[lgb.early_stopping(60,verbose=False)])
            rounds=booster.best_iteration
            pred=booster.predict(V,num_iteration=rounds,num_threads=args.threads)
            score=auc(yt,pred,rows);allscore=auc(yt,pred)
            say(kind,f'first-event AUC={score:.6f} all-event AUC={allscore:.6f} rounds={rounds}')
            if best is None or score>best['auc']+0.00015:
                best=dict(spec=kind,auc=float(score),all_auc=float(allscore),rounds=int(rounds),added=add)
            del X,V,ds,dv,booster,pred
        selection_file.write_text(json.dumps(best,indent=2))
        say('Selected',best,'stored at',selection_file)
        return
    if not selection_file.exists() and not args.rounds:
        raise FileNotFoundError('Run --mode validate first or provide --rounds and selection JSON.')
    sel=json.loads(selection_file.read_text()) if selection_file.exists() else dict(spec='baseline',added=False,rounds=args.rounds)
    fit,xt,names=load_cached(cache,'sub')
    lab_file=cache/'sub_yfit_v20.npy'
    if lab_file.exists(): yf=np.load(lab_file,mmap_mode='r')
    elif (cache/'sub_yfit.npy').exists(): yf=np.load(cache/'sub_yfit.npy',mmap_mode='r')
    else:
        yf=make_labels_from_csv(args.train,len(fit),args.nfolds,args.block_hours,args.neg_frac)
        np.save(lab_file,yf)
    if len(yf)!=len(fit):raise ValueError('Wrong submission training labels')
    if sel.get('added'):fit,names=augment(fit,names);xt,_=augment(xt,json.loads((cache/'val_names.json').read_text()))
    rounds=args.rounds or max(100,int(sel['rounds']*1.15))
    say('Training',sel['spec'],f'{rounds} rounds',f'{len(fit):,} training rows')
    mod=lgb.train(params(args,sel['spec']),lgb.Dataset(fit,label=yf,feature_name=names),num_boost_round=rounds)
    raw=np.clip(mod.predict(xt,num_threads=args.threads),1e-7,1-1e-7)
    # Exact same correction as v11 for half-sampled negative fit rows.
    z=np.log(raw/(1-raw))+np.log(args.neg_frac)
    preds=1/(1+np.exp(-z))
    # v11's parsed evaluation data is timestamp-sorted. Reproduce that order explicitly.
    if args.source_submission:
        source=pd.read_csv(args.source_submission,dtype={'rowid':str})
        if list(source.columns)!=['rowid','predicted_probability']:
            raise ValueError('Source submission columns mismatch')
        ids=source.rowid.to_numpy()
    else:
        cols=pd.read_csv(args.evaluation,usecols=['rowid','timestamp'],dtype={'rowid':str})
        if len(cols)%10:raise ValueError('Evaluation candidates not grouped by 10')
        t=cols.timestamp.to_numpy()[::10]
        order=np.argsort(t,kind='stable')
        ids=cols.rowid.to_numpy().reshape(-1,10)[order].reshape(-1)
    if len(ids)!=len(preds) or len(np.unique(ids))!=len(ids):raise ValueError('Prediction/rowid mismatch')
    if not (np.isfinite(preds).all() and ((preds>=0)&(preds<=1)).all()):raise ValueError('Invalid probabilities')
    pd.DataFrame({'rowid':ids,'predicted_probability':preds}).to_csv(args.out,index=False,float_format='%.9g')
    say('Saved',args.out,'with',len(preds),'rows')

if __name__=='__main__':main()
