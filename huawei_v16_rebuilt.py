#!/usr/bin/env python3
"""Huawei TechArena 2026: v16-rebuilt, diversity-focused recommender.

This is a new, conservative replacement for original v16. It PRESERVES v10's
causal SVD, conditional-logit, repeat and CTR features, and trains diverse
candidate classifiers. Optionally blends them with an independently trained
v15 neural network. It does NOT promise an AUC uplift.

Example:
 python huawei_v16_rebuilt.py --base-cache huawei_cache_v10 \
   --teacher-cache huawei_cache_v15 --out submission_rebuilt.csv

Requirements: numpy, scipy, scikit-learn, lightgbm, pandas.
Optional: catboost (recommended for model diversity).
To generate missing v10 features first, execute huawei_v10.py without --use-cache.
Training consumes ~1-3 GB of feature matrices plus model working memory.
"""
import argparse, gc, json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score

EPS=1e-7

def auc(y,p):
    if len(np.unique(y))<2:return float('nan')
    return float(roc_auc_score(y,p))

def lg(x):return logit(np.clip(x,EPS,1-EPS))

def first_users(users):
    _, idx=np.unique(users,return_index=True)
    # v10 sorts train chronologically, so unique first indices are chronological.
    return np.sort(idx)

def idx_rows(eids):
    return (eids[:,None]*10+np.arange(10)).ravel()

def safe(arr):
    return np.nan_to_num(np.asarray(arr,dtype=np.float32),nan=-999.,posinf=999.,neginf=-999.)

def get_pack(directory):
    d=Path(directory)
    needed=('Xfit','Xval','Xev','yfit','yval','val_users','rowid')
    missing=[x for x in needed if not (d/(x+'.npy')).exists()]
    if missing: raise SystemExit('v10 feature cache missing: '+', '.join(missing)+'. Run huawei_v10.py once without --use-cache.')
    if not (d/'names.json').exists():raise SystemExit('v10 names.json is missing')
    pack={k:np.load(d/(k+'.npy'),mmap_mode='r') for k in needed}
    names=json.loads((d/'names.json').read_text())
    assert pack['Xfit'].shape[1]==len(names)==pack['Xval'].shape[1]==pack['Xev'].shape[1]
    return pack,names

def index_groups(pack,frac):
    ev=first_users(pack['val_users'])
    n=len(ev)
    if n<300: raise ValueError('Too few distinct validation users')
    n_fit=int(n*frac);n_fit=max(100,min(n-100,n_fit))
    # Early subset used to select weights and model variant; later subset is untouched confirmation.
    return idx_rows(ev[:n_fit]),idx_rows(ev[n_fit:]),idx_rows(ev)

def add_features(base,names):
    """Row-local, causal nonlinear crosses valid even with sampled negative rows."""
    X=safe(base)
    crosses=[('cl_p','item_ctr'),('cl_p','user_ev_ctr'),('lr64','item_pop'),
             ('cl_p','cand_ext_cnt'),('cosp32','item_ctr'),
             ('cl_logp','ui_ctr'),('cand_ext_cnt','user_ctr')]
    additions=[];extra=[]
    for x,y in crosses:
        if x not in names or y not in names:continue
        a=np.clip(X[:,names.index(x)],-100,100)
        b=np.clip(X[:,names.index(y)],-100,100)
        additions.append((a*b).astype(np.float32)[:,None]);extra.append(x+'_times_'+y)
    if 'cl_p' in names and 'item_ctr' in names:
        a=np.clip(X[:,names.index('cl_p')],1e-7,1-1e-7)
        b=np.clip(X[:,names.index('item_ctr')],1e-7,1-1e-7)
        additions.append((lg(a)-lg(b)).astype(np.float32)[:,None]);extra.append('cl_vs_item_logodds')
    if not additions:return X,list(names)
    return np.concatenate([X]+additions,axis=1),list(names)+extra

def fit_lgb(Xfit,yfit,Xval,yval,Xeval,rows_stop,variant,args):
    p={ 'objective':'binary','metric':'auc','num_threads':args.threads,'verbosity':-1,
        'force_row_wise':True,'seed':42,'max_bin':127,'learning_rate':0.035,
        'num_leaves':63,'min_data_in_leaf':160,'lambda_l2':15.,
        'feature_fraction':0.75,'bagging_fraction':0.9,'bagging_freq':1}
    if variant=='deep':p.update(num_leaves=127,min_data_in_leaf=240,lambda_l2=25.,learning_rate=.025,feature_fraction=.65)
    elif variant=='shallow':p.update(num_leaves=31,min_data_in_leaf=110,lambda_l2=8.,learning_rate=.045,feature_fraction=.9)
    data=lgb.Dataset(Xfit,label=yfit,free_raw_data=False)
    val=lgb.Dataset(Xval[rows_stop],label=yval[rows_stop],reference=data,free_raw_data=False)
    model=lgb.train(p,data,num_boost_round=args.rounds,valid_sets=[val],
                    callbacks=[lgb.early_stopping(args.patience,verbose=False),lgb.log_evaluation(150)])
    it=model.best_iteration or args.rounds
    print(f'{variant}: best iteration={it}',flush=True)
    vp=model.predict(Xval,num_iteration=it)
    ep=model.predict(Xeval,num_iteration=it)
    return vp,ep,model

def fit_cat(Xfit,yfit,Xval,yval,Xeval,rows_stop,args):
    try:from catboost import CatBoostClassifier
    except ImportError:
        print('CatBoost not installed; skipping. pip install catboost',flush=True)
        return None
    model=CatBoostClassifier(iterations=args.cat_rounds,depth=7,learning_rate=.045,
        l2_leaf_reg=12.,loss_function='Logloss',eval_metric='AUC',thread_count=args.threads,
        random_seed=77,verbose=200,allow_writing_files=False)
    model.fit(Xfit,yfit,eval_set=(Xval[rows_stop],yval[rows_stop]),
              early_stopping_rounds=90,use_best_model=True)
    print('CatBoost best iteration',model.best_iteration_,flush=True)
    return model.predict_proba(Xval)[:,1],model.predict_proba(Xeval)[:,1],model

def teacher_predictions(cache,pack):
    if not cache:return None
    d=Path(cache)
    a,b=d/'nn_val_logit.npy',d/'nn_eval_logit.npy'
    if not(a.exists() and b.exists()):
        print('No v15 teacher cache found; not blending NN.',flush=True);return None
    va=np.load(a,mmap_mode='r');ev=np.load(b,mmap_mode='r')
    if len(va)!=len(pack['yval']) or len(ev)!=len(pack['rowid']):
        print('Teacher cache row counts mismatch: ignoring',flush=True);return None
    # A matching length cannot prove identical row ordering! User must explicitly opt in.
    print('Teacher cache is supplied; confirm it came from exactly the same sorted CSVs and coder mapping.',flush=True)
    return expit(va.astype(np.float64)),expit(ev.astype(np.float64))

def choose(preds,y,selection,confirmation,min_gain):
    """Coarse blend search on selection ONLY; report confirmation honestly."""
    names=list(preds)
    for name in names:print(f'{name:14} select={auc(y[selection],preds[name][0][selection]):.6f} '
                            f'confirm={auc(y[confirmation],preds[name][0][confirmation]):.6f}',flush=True)
    top=sorted(names,key=lambda x:auc(y[selection],preds[x][0][selection]),reverse=True)
    candidates=[]
    for n in top:
        candidates.append((n,[(n,1.0)],'prob'))
    # At most top three predictors to avoid overfitting a large weight grid.
    for i,n in enumerate(top[:3]):
      for k in top[i+1:3]:
       for w in (.25,.5,.75):
        for mode in ('prob','logit'):
         candidates.append((f'{n}_{k}_{w}_{mode}',[(n,1-w),(k,w)],mode))
    def pred(weights,mode,side):
        if mode=='prob':return sum(w*preds[n][side] for n,w in weights)
        return expit(sum(w*lg(preds[n][side]) for n,w in weights))
    best=max(candidates,key=lambda c:auc(y[selection],pred(c[1],c[2],0)[selection]))
    best_select=auc(y[selection],pred(best[1],best[2],0)[selection])
    best_confirm=auc(y[confirmation],pred(best[1],best[2],0)[confirmation])
    baseline=top[0];base_confirm=auc(y[confirmation],preds[baseline][0][confirmation])
    print(f'Selection winner {best[0]}: select={best_select:.6f}, '
          f'confirmation={best_confirm:.6f}; top standalone {baseline} confirmation={base_confirm:.6f}',flush=True)
    # Confirmation is a guardrail; choosing the winner this way mildly conditions on confirmation.
    # Report it as a check, not an unbiased estimate after selection.
    if best_confirm < base_confirm+min_gain:
        print('Confirmation did not support blend; using selection-leading standalone',flush=True)
        best=(baseline,[(baseline,1.0)],'prob')
    return best,pred(best[1],best[2],1)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--base-cache',default='huawei_cache_v10')
    ap.add_argument('--teacher-cache',default='huawei_cache_v15')
    ap.add_argument('--trust-teacher',action='store_true',help='explicitly assert v15 sorted row alignment')
    ap.add_argument('--out',default='submission_v16_rebuilt.csv')
    ap.add_argument('--report',default='v16_rebuilt_report.json')
    ap.add_argument('--threads',type=int,default=8)
    ap.add_argument('--rounds',type=int,default=1100)
    ap.add_argument('--cat-rounds',type=int,default=900)
    ap.add_argument('--patience',type=int,default=100)
    ap.add_argument('--selection-fraction',type=float,default=.55)
    ap.add_argument('--min-gain',type=float,default=.0002)
    ap.add_argument('--no-catboost',action='store_true')
    ap.add_argument('--models',default='shallow,deep',help='comma-separated LightGBM variants')
    ap.add_argument('--no-extra',action='store_true',help='ablation: omit new interactions')
    args=ap.parse_args()
    pack,names=get_pack(args.base_cache)
    ix_select,ix_confirm,ix_all=index_groups(pack,args.selection_fraction)
    yfit=np.asarray(pack['yfit'],dtype=np.uint8); yval=np.asarray(pack['yval'],dtype=np.uint8)
    print('Training rows',len(yfit),'validation rows',len(yval),'selection candidates',len(ix_select),flush=True)
    # Each candidate (label) in v10 has been independently negative-downsampled;
    # this affects probability calibration but not standalone ROC AUC.
    Xfit=safe(pack['Xfit']);Xval=safe(pack['Xval']);Xev=safe(pack['Xev'])
    if not args.no_extra:
        print('Adding row-local nonlinear feature crosses',flush=True)
        old_names=list(names)
        Xfit,names=add_features(Xfit,old_names)
        Xval,_=add_features(Xval,old_names)
        Xev,_=add_features(Xev,old_names)
    predictors={}
    variants=[x.strip() for x in args.models.split(',') if x.strip()]
    for variant in variants:
        if variant not in ('shallow','deep','base'):raise ValueError('Bad LightGBM variant '+variant)
        pv,pe,mdl=fit_lgb(Xfit,yfit,Xval,yval,Xev,ix_select,variant,args)
        predictors['lgb_'+variant]=(pv,pe)
        del mdl;gc.collect()
    if not args.no_catboost:
        cat=fit_cat(Xfit,yfit,Xval,yval,Xev,ix_select,args)
        if cat is not None:
            predictors['catboost']=(cat[0],cat[1]);del cat;gc.collect()
    if args.trust_teacher:
        teacher=teacher_predictions(args.teacher_cache,pack)
        if teacher is not None:predictors['v15_nn']=teacher
    print('\nFIRST EVENT OF EACH USER / chronological holdout:',flush=True)
    chosen,out=choose(predictors,yval,ix_select,ix_confirm,args.min_gain)
    rowids=np.asarray(pack['rowid']).astype(str)
    if len(out)!=len(pack['rowid']):raise ValueError('Prediction/rowid count mismatch')
    if not np.isfinite(out).all() or (out<0).any() or (out>1).any():raise ValueError('Invalid predicted probabilities')
    if len(set(rowids))!=len(rowids):raise ValueError('Duplicate rowid')
    pd.DataFrame({'rowid':rowids,'predicted_probability':out}).to_csv(args.out,index=False,float_format='%.9g')
    report={'winner':chosen[0],'weights':chosen[1],'blend_mode':chosen[2],
            'first_event_selection_auc':{k:auc(yval[ix_select],v[0][ix_select]) for k,v in predictors.items()},
            'first_event_confirmation_auc':{k:auc(yval[ix_confirm],v[0][ix_confirm]) for k,v in predictors.items()},
            'note':'Models trained on v10 downsampled fit and earlier day; no full-data refit. Compare leaderboard cautiously.'}
    Path(args.report).write_text(json.dumps(report,indent=2))
    print('SAVED',args.out,'rows',len(rowids),flush=True)
if __name__=='__main__':main()
