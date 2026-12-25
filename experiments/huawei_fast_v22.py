#!/usr/bin/env python3
"""Huawei TechArena 2026: FAST, causal, CPU-only click prediction.

Requirements: pip install numpy pandas scipy scikit-learn lightgbm zstandard
Examples:
  python huawei_fast_v22.py --train train.csv --evaluation evaluation.csv.gz --mode validate
  python huawei_fast_v22.py --train train.csv --evaluation evaluation.csv.gz --mode both --out submission_v22.csv
  python huawei_fast_v22.py --train "train(4).tgz" --evaluation evaluation.csv.gz --mode both

Key differences from v19:
  * One small LightGBM (no 4-seed torch MF, no conditional-logit optimiser).
  * One SVD from each user's *initial*, pre-first-event history (no target/future labels).
  * Cheap day-causal item/user stats; original history timing and co-click taste features.
  * Group-relative features for the 10 candidates; predictions remain independent probabilities.
  * Local hold-out: first event of each user in last train day, like official evaluation.
  * Cached parsed events + features. Use --rebuild to reset them.

There is no guaranteed AUC. Compare local AUC to 0.8279 first-event v16.
"""
import argparse
import contextlib
import gzip
import io
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import roc_auc_score
import lightgbm as lgb

J = 10
HL = 20

def say(s): print(time.strftime('%H:%M:%S'), s, flush=True)

@contextlib.contextmanager
def input_reader(path):
    path = Path(path)
    with open(path, 'rb') as raw:
        magic = raw.read(4); raw.seek(0)
        if magic[:2] == b'\x1f\x8b':
            with gzip.GzipFile(fileobj=raw) as stream: yield stream
        elif magic == b'\x28\xb5\x2f\xfd':
            try: import zstandard as zstd
            except ImportError: raise SystemExit('Install zstandard: pip install zstandard')
            with zstd.ZstdDecompressor().stream_reader(raw) as zr:
                with io.BufferedReader(zr, buffer_size=2**20) as stream: yield stream
        else: yield raw

class Encode:
    def __init__(self): self.mapping = {}
    def one(self, value):
        r = self.mapping.get(value)
        if r is None:
            r = len(self.mapping)
            self.mapping[value] = r
        return r
    def many(self, values):
        # For candidate/item/user IDs, pandas mapping is considerably faster than Python row loops.
        s = pd.Series(values, copy=False)
        c = s.map(self.mapping)
        miss = c.isna()
        if miss.any():
            unique = pd.unique(s[miss])
            start = len(self.mapping)
            self.mapping.update((x, start+i) for i, x in enumerate(unique))
            c = s.map(self.mapping)
        return c.to_numpy(dtype=np.int32)

def parse(path, label, U, I, chunk_rows=150000, limit_events=0):
    """Parse one user/event per 10-row slate, preserving evaluation rowid order."""
    say('Reading ' + str(path))
    parts = {k:[] for k in ['C','H','HT','U','T','B','D','Y','RID']}
    names = ['rowid','event_id','user_id','item_id','timestamp','time_bucket','day_type',
             'history_item_ids','history_timestamps'] + (['clicked'] if label else [])
    types = {k:'str' for k in ['rowid','event_id','user_id','item_id','history_item_ids','history_timestamps']}
    chunk_rows = (chunk_rows//10)*10
    seen=0
    with input_reader(path) as stream:
        for df in pd.read_csv(stream, usecols=names, dtype=types, chunksize=chunk_rows):
            n=len(df)
            if n%10: raise ValueError('CSV chunk did not align to 10-candidate events')
            ne=n//10
            if not (df['event_id'].to_numpy().reshape(ne,10)==df['event_id'].to_numpy()[::10,None]).all():
                raise ValueError('10-row grouping assumption violated')
            C=I.many(df['item_id'].to_numpy()).reshape(ne,10)
            u=U.many(df['user_id'].to_numpy()[::10]); t=df['timestamp'].to_numpy(np.int64)[::10]
            b=df['time_bucket'].to_numpy(np.int8)[::10]
            d=df['day_type'].to_numpy(np.int8)[::10]
            H=np.full((ne,HL),-1,np.int32); HT=np.zeros((ne,HL),np.int64)
            hi=df['history_item_ids'].to_numpy()[::10]; ht=df['history_timestamps'].to_numpy()[::10]
            for e in range(ne):
                ids=json.loads(hi[e])[-HL:]; ts=json.loads(ht[e])[-HL:]
                if len(ids)!=len(ts): raise ValueError('Misaligned history arrays')
                if ids:
                    k=len(ids); H[e,-k:]=[I.one(v) for v in ids]; HT[e,-k:]=ts
            if label: parts['Y'].append(df['clicked'].to_numpy(np.uint8).reshape(ne,10))
            else: parts['RID'].append(df['rowid'].to_numpy().reshape(ne,10))
            for key,val in [('C',C),('H',H),('HT',HT),('U',u),('T',t),('B',b),('D',d)]: parts[key].append(val)
            seen+=ne
            if seen%75000 < ne: say(f'  {seen:,} events ({seen*10:,} candidate rows)')
            if limit_events and seen>=limit_events: break
    out={k:np.concatenate(v) for k,v in parts.items() if v}
    say(f'Parsed {len(out["T"]):,} events; ID dictionaries: {len(U.mapping):,} users, {len(I.mapping):,} items')
    return out

def save_events(cache, key, data):
    for k,v in data.items(): np.save(cache / f'{key}_{k}.npy',v, allow_pickle=(k=='RID'))

def load_events(cache, key):
    out={}
    for k in ['C','H','HT','U','T','B','D','Y','RID']:
        fn=cache / f'{key}_{k}.npy'
        if fn.exists(): out[k]=np.load(fn, allow_pickle=(k=='RID'))
    return out

def unit(x):
    return x / (np.linalg.norm(x,axis=-1,keepdims=True)+1e-8)

def make_embedding(D, NI, NU, dim, seed=42):
    """Use only clicks preceding each user's first observed training event.

    This avoids the severe future-label leakage of constructing train embeddings from
    every user's full-week clicks. It is deliberately one SVD rather than 7x folds.
    """
    say('Learning single cold-start co-click embedding from pre-training user histories')
    # Events need not be sorted for this step.
    order=np.lexsort((D['T'],D['U']))
    uu=D['U'][order]
    first=order[np.r_[True, uu[1:]!=uu[:-1]]]
    H=D['H'][first]; ids=H>=0
    row=np.repeat(D['U'][first],ids.sum(1)).astype(np.int32)
    col=H[ids]
    if not len(col): return np.zeros((NI,dim),np.float32),np.zeros(NI,np.float32)
    M=sp.csr_matrix((np.ones(len(col),np.float32),(row,col)),shape=(NU,NI))
    M.data[:]=1
    pop=np.asarray(M.sum(0)).ravel().astype(np.float32)
    peruser=np.asarray(M.sum(1)).ravel().astype(np.float32)
    # Each user contributes approximately equally; downweight globally popular items.
    M=sp.diags((1/np.sqrt(np.maximum(peruser,1))).astype(np.float32)) @ M
    # Item x user embedding, intentionally no labelled events.
    A=M.T.tocsr()
    nc=min(dim, min(A.shape)-2)
    if nc<2:return np.zeros((NI,dim),np.float32),pop
    svd=TruncatedSVD(n_components=nc,n_iter=4,random_state=seed)
    Z=svd.fit_transform(A).astype(np.float32)
    Z=unit(Z)
    Z[pop<2]=0
    if nc<dim: Z=np.pad(Z,((0,0),(0,dim-nc)))
    say(f'  {NI:,} item vectors; variance captured {svd.explained_variance_ratio_.sum():.3f}')
    return Z,pop

def add_relative(f,keys):
    for key in keys:
        a=np.nan_to_num(f[key],nan=-1e4).astype(np.float32)
        mean=a.mean(axis=1,keepdims=True)
        mx=a.max(axis=1,keepdims=True)
        f[key+'_vs_mean']=a-mean
        f[key+'_gap']=a-mx
        f[key+'_rank']=(-a).argsort(1,kind='stable').argsort(1).astype(np.float32)

def features(D,ix,ctx,chunk=7000):
    """One row per candidate. All item/user label stats in ctx from previous days."""
    Z=ctx['Z']; pop=ctx['pop']; NI=len(pop)
    imp=ctx['imp']; clk=ctx['clk']; i_last=ctx['ilast']; c_last=ctx['clast']
    bybimp=ctx['bybimp']; bybclk=ctx['bybclk']
    uev=ctx['uev']; uc=ctx['uc'];
    globalrate=float(ctx['globalrate']); names=None; blocks=[]
    pairkeys=ctx['pairkeys']; paircounts=ctx['paircounts']
    for start in range(0,len(ix),chunk):
        idx=ix[start:start+chunk]
        C=D['C'][idx]; H=D['H'][idx]; HT=D['HT'][idx]
        U=D['U'][idx]; T=D['T'][idx]; TB=D['B'][idx].astype(np.int32)
        n=len(idx); valid=H>=0; hz=np.maximum(H,0)
        lens=valid.sum(1).astype(np.float32)
        ages=np.where(valid,(T[:,None]-HT)/3600.0,1e9).astype(np.float32)
        match=(C[:,:,None]==H[:,None,:]) & valid[:,None,:]
        rec=np.where(match,ages[:,None,:],1e9).min(axis=2)
        rec[rec>=1e8]=np.nan
        count=match.sum(2).astype(np.float32)
        # Day-causal labelled co-click evidence. Unlike latent SVD, this captures
        # strong *specific* item-pair preferences without fitting an MF model.
        if len(pairkeys):
            query=(C.astype(np.int64)[:,:,None]*NI+hz[:,None,:]).reshape(-1)
            positions=np.searchsorted(pairkeys,query)
            good=positions<len(pairkeys)
            counts=np.zeros(len(query),np.float32)
            counts[good]=(paircounts[positions[good]]*(pairkeys[positions[good]]==query[good]))
            ccnt=counts.reshape(n,J,HL)*valid[:,None,:]
        else:
            ccnt=np.zeros((n,J,HL),np.float32)
        # Transform raw co-click counts with item popularity to avoid "popular
        # item" masquerading as a strong conditional preference.
        normco=np.log1p(ccnt)/(np.sqrt(np.log1p(ctx['clk'][C]))[:,:,None]+1.0)
        co_sum=normco.sum(2)
        co_max=normco.max(2)
        co_recent=(normco*np.exp(-ages[:,None,:]/48.0)).sum(2)
        # Embedding distance: negative scaling for popularity-neutral user taste.
        E=Z[C]; EH=Z[hz]*valid[:,:,None]
        hs=EH.sum(1)
        # leave the identical candidate out of pooled similarity (avoid trivial repeat leakage)
        pool=hs[:,None,:]-count[:,:,None]*E
        ep=unit(pool)
        taste=(E*ep).sum(2)
        hasvec=(np.linalg.norm(pool,axis=2)>1e-7)&(np.linalg.norm(E,axis=2)>0)
        taste=np.where(hasvec,taste,np.nan)
        pair=np.einsum('ejk,elk->ejl',E,EH,optimize=True)
        mask=valid[:,None,:] & (C[:,:,None]!=H[:,None,:])
        pair=np.where(mask,pair,-2)
        best=pair.max(2)
        best=np.where(best>-1.5,best,np.nan)
        top=np.sort(pair,axis=2)[:,:,-3:]; ok=top>-1.5
        top3=np.where(ok.any(2),(np.maximum(top,-1)*ok).sum(2)/np.maximum(ok.sum(2),1),np.nan)
        # Lightweight long-vs-recent taste.
        w6=np.exp(-ages/6)*valid
        w48=np.exp(-ages/48)*valid
        recent6=unit(np.einsum('el,eld->ed',w6,EH,optimize=True))
        recent48=unit(np.einsum('el,eld->ed',w48,EH,optimize=True))
        rate=(clk[C]+30*globalrate)/(imp[C]+30)
        last=(c_last[C]+20*globalrate)/(i_last[C]+20)
        bucket=(bybclk[C,TB[:,None]]+15*rate)/(bybimp[C,TB[:,None]]+15)
        user_rate=(uc[U]+2*0.63)/(uev[U]+2)
        f={}
        def ev(x):return np.broadcast_to(np.asarray(x,dtype=np.float32)[:,None],C.shape)
        f['item_ctr']=rate
        f['item_ctr_recent']=last
        f['item_ctr_bucket']=bucket
        f['item_clicks']=np.log1p(clk[C])
        f['item_impressions']=np.log1p(imp[C])
        f['item_warmup_pop']=np.log1p(pop[C])
        f['item_click_over_warmup']=(clk[C]+1)/(pop[C]+10)
        f['item_ctr_trend']=last-rate
        f['user_ctr']=ev(user_rate)
        f['user_events']=ev(np.log1p(uev[U]))
        f['user_clicks']=ev(np.log1p(uc[U]))
        f['hour']=ev(((T%86400)/3600).astype(np.float32))
        f['time_bucket']=ev(TB)
        f['day_type']=ev(D['D'][idx])
        f['hist_len']=ev(lens)
        f['hist_last_age_h']=ev(np.where(lens>0,ages[:,-1],np.nan))
        f['hist_earliest_age_h']=ev(np.where(lens>0,np.where(valid,ages,-1).max(1),np.nan))
        f['hist_clicks_24h']=ev(((ages<24)&valid).sum(1))
        f['hist_clicks_6h']=ev(((ages<6)&valid).sum(1))
        f['hist_clicks_72h']=ev(((ages<72)&valid).sum(1))
        f['hist_unique_pop_avg']=ev((np.log1p(pop[hz])*valid).sum(1)/np.maximum(lens,1))
        f['history_recency_rate']=ev(((ages<24)&valid).sum(1)/np.maximum(lens,1))
        f['repeat_count']=count
        f['repeat_in_history']=(count>0).astype(np.float32)
        f['repeat_last_h']=rec
        f['repeat_first_h']=np.where(count>0,np.where(match,ages[:,None,:],-1).max(2),np.nan)
        f['repeat_decay6']=(match*np.exp(-ages[:,None,:]/6)).sum(2)
        f['repeat_decay48']=(match*np.exp(-ages[:,None,:]/48)).sum(2)
        f['repeat_decay168']=(match*np.exp(-ages[:,None,:]/168)).sum(2)
        f['repeat_recency_position']=np.where(count>0,np.where(match,np.arange(HL,dtype=np.float32)[None,None,:],-1).max(2),np.nan)
        f['co_click_sum']=co_sum
        f['co_click_max']=co_max
        f['co_click_recent']=co_recent
        f['co_click_count_sum']=np.log1p(ccnt.sum(2))
        f['taste_pooled']=taste
        f['taste_max']=best
        f['taste_top3']=top3
        f['taste_recent6']=(E*recent6[:,None,:]).sum(2)
        f['taste_recent48']=(E*recent48[:,None,:]).sum(2)
        f['taste_recent_diff']=f['taste_recent6']-np.nan_to_num(taste,nan=0)
        f['taste_known']=(np.linalg.norm(E,axis=2)>0).astype(np.float32)
        f['hist_embed_concentration']=ev(np.linalg.norm(hs,axis=1)/np.maximum(lens,1))
        f['slate_item_ctr_mean']=ev(rate.mean(1))
        f['slate_item_ctr_max']=ev(rate.max(1))
        f['slate_repeat_count']=ev((count>0).sum(1))
        # candidate competition: present slate is the denominator of the user's choice
        sim=np.einsum('ejd,ekd->ejk',E,E,optimize=True)
        eye=np.eye(J,dtype=bool)[None]
        f['slate_candidate_mean_sim']=np.where(~eye,sim,0).sum(2)/9
        f['slate_candidate_max_sim']=np.where(~eye,sim,-2).max(2)
        chosen=np.nan_to_num(taste,nan=-2).argmax(1)
        f['similarity_to_best_taste']=sim[np.arange(n),:,chosen]
        add_relative(f,['item_ctr','item_ctr_recent','item_warmup_pop','repeat_count','repeat_decay48',
                        'taste_pooled','taste_max','taste_recent6','taste_top3','co_click_sum','co_click_recent'])
        if names is None:names=list(f)
        B=np.empty((n*J,len(names)),dtype=np.float32)
        for j,key in enumerate(names): B[:,j]=np.asarray(f[key],dtype=np.float32).reshape(-1)
        blocks.append(B)
    return np.concatenate(blocks),names

def build_feature_sets(D,Ev,Z,pop,cache,fast_limit=0,feature_chunk=7000):
    """Fit rows use stats from STRICTLY EARLIER DAYS; test rows use all train days."""
    trdays=((D['T']//86400)-(D['T'].min()//86400)).astype(np.int16)
    lastday=int(trdays.max()); ndays=lastday+1
    NU=max(int(D['U'].max()),int(Ev['U'].max()))+1; NI=Z.shape[0]
    ctx=dict(Z=Z,pop=pop,imp=np.zeros(NI,np.float32),clk=np.zeros(NI,np.float32),
             ilast=np.zeros(NI,np.float32),clast=np.zeros(NI,np.float32),
             bybimp=np.zeros((NI,4),np.float32),bybclk=np.zeros((NI,4),np.float32),
             uev=np.zeros(NU,np.float32),uc=np.zeros(NU,np.float32),globalrate=0.063,
             pairkeys=np.zeros(0,np.int64),paircounts=np.zeros(0,np.float32))
    names=None; daypaths=[]
    Xva=None; yva=None; 
    for day in range(ndays):
        idx=np.flatnonzero(trdays==day)
        if not len(idx): continue
        say(f'Building features for day {day} ({len(idx):,} events; previous days only)')
        if day>=2:
            X,names=features(D,idx,ctx,feature_chunk)
            xp=cache/f'day{day}_X.npy'; yp=cache/f'day{day}_Y.npy'
            np.save(xp,X); np.save(yp,D['Y'][idx].reshape(-1))
            daypaths.append((day,xp,yp,len(X)))
            if day==lastday:
                # Local score: first event on the last day of each user.
                users=D['U'][idx]
                _,first=np.unique(users,return_index=True)
                ix=np.sort(first)
                mask=np.zeros(len(idx),bool);mask[ix]=True
                Xva=X[mask.repeat(J)]
                yva=D['Y'][idx][mask].reshape(-1)
                say(f'  last-day first-event validation: {len(ix):,} slates, {len(yva):,} rows')
        # add current-day labels to AFTER building current-day features
        C=D['C'][idx].reshape(-1);Y=D['Y'][idx].reshape(-1)
        addimp=np.bincount(C,minlength=NI).astype(np.float32)
        addclk=np.bincount(C,weights=Y,minlength=NI).astype(np.float32)
        ctx['imp']+=addimp;ctx['clk']+=addclk
        ctx['ilast']=addimp;ctx['clast']=addclk
        bins=np.repeat(D['B'][idx].astype(np.int32),J)
        ctx['bybimp']+=np.bincount(C*4+bins,minlength=NI*4).reshape(NI,4)
        ctx['bybclk']+=np.bincount(C*4+bins,weights=Y,minlength=NI*4).reshape(NI,4)
        us=D['U'][idx]
        ctx['uev']+=np.bincount(us,minlength=NU)
        ctx['uc']+=np.bincount(us,weights=D['Y'][idx].sum(1),minlength=NU)
        ctx['globalrate']=float(ctx['clk'].sum()/max(ctx['imp'].sum(),1))
        # Fold in this day's positive candidate <- previous clicked items pairs.
        pos=D['Y'][idx].max(1).astype(bool)
        if pos.any():
            hits=D['C'][idx][pos,np.argmax(D['Y'][idx][pos],axis=1)].astype(np.int64)
            hp=D['H'][idx][pos]
            m=(hp>=0)&(hp!=hits[:,None])
            raw=(hits[:,None]*NI+hp.astype(np.int64))[m]
            daykeys,daycounts=np.unique(raw,return_counts=True)
            if len(ctx['pairkeys']):
                joined=np.r_[ctx['pairkeys'],daykeys]
                vals=np.r_[ctx['paircounts'],daycounts.astype(np.float32)]
                # Stable sort + reduce, avoids a gigantic dense item-item table.
                order=np.argsort(joined,kind='stable');joined=joined[order];vals=vals[order]
                first=np.r_[True,joined[1:]!=joined[:-1]]
                ctx['pairkeys']=joined[first]
                ctx['paircounts']=np.add.reduceat(vals,np.flatnonzero(first)).astype(np.float32)
            else:
                ctx['pairkeys']=daykeys
                ctx['paircounts']=daycounts.astype(np.float32)
    if lastday<3: raise ValueError('Need >=4 distinct training days; --limit-events should span multiple days')
    # Assemble fit set on disk with ~constant peak RAM. The last day stays separate.
    total=sum(t[3] for t in daypaths[:-1])
    from numpy.lib.format import open_memmap
    Xfit=open_memmap(cache/'Xfit.npy',mode='w+',dtype=np.float32,shape=(total,len(names)))
    Yfit=open_memmap(cache/'Yfit.npy',mode='w+',dtype=np.uint8,shape=(total,))
    offset=0
    for day,xp,yp,num in daypaths[:-1]:
        Xfit[offset:offset+num]=np.load(xp,mmap_mode='r')
        Yfit[offset:offset+num]=np.load(yp,mmap_mode='r')
        offset+=num
    Xfit.flush();Yfit.flush()
    del Xfit,Yfit
    _,xp,yp,num=daypaths[-1]
    xp.replace(cache/'Xlast.npy');yp.replace(cache/'Ylast.npy')
    for _,xp,yp,_ in daypaths[:-1]: xp.unlink();yp.unlink()
    np.save(cache/'Xva.npy',Xva);np.save(cache/'Yva.npy',yva)
    (cache/'feature_names.json').write_text(json.dumps(names))
    say(f'Feature arrays fit {(total,len(names))}, last day {(num,len(names))}, validation {Xva.shape}')
    del Xva
    say('Building evaluation features using all previous training days')
    Xe,checknames=features(Ev,np.arange(len(Ev['T'])),ctx,feature_chunk)
    assert checknames==names
    np.save(cache/'Xe.npy',Xe)
    return names

def train(args,cache,names,Ev):
    say('Loading saved feature arrays as memory maps')
    xfit=np.load(cache/'Xfit.npy',mmap_mode='r'); yfit=np.load(cache/'Yfit.npy',mmap_mode='r')
    xlast=np.load(cache/'Xlast.npy',mmap_mode='r'); ylast=np.load(cache/'Ylast.npy',mmap_mode='r')
    xva=np.load(cache/'Xva.npy',mmap_mode='r'); yva=np.load(cache/'Yva.npy',mmap_mode='r')
    say(f'Fit {len(yfit):,} rows, validation {len(yva):,}; {len(names)} features')
    params=dict(objective='binary',metric='auc',learning_rate=args.lr,num_leaves=args.leaves,
                max_depth=-1,min_data_in_leaf=args.min_leaf,feature_fraction=0.85,
                bagging_fraction=0.85,bagging_freq=1,lambda_l2=15.0,
                max_bin=127,num_threads=args.threads,verbosity=-1,seed=42)
    A=lgb.Dataset(xfit,label=yfit,feature_name=names,free_raw_data=False)
    B=lgb.Dataset(xva,label=yva,feature_name=names,reference=A,free_raw_data=False)
    model=lgb.train(params,A,num_boost_round=args.rounds,valid_sets=[B],valid_names=['first_event'],
                    callbacks=[lgb.early_stopping(args.patience,verbose=True),lgb.log_evaluation(100)])
    pv=model.predict(xva,num_threads=args.threads)
    auc=roc_auc_score(yva,pv)
    say(f'FIRST-EVENT VALIDATION AUC: {auc:.6f} (best_iteration={model.best_iteration})')
    # All rows of the last day, diagnostic only (not the main validation measure).
    p_last=model.predict(xlast,num_threads=args.threads)
    say(f'All last-day events diagnostic AUC: {roc_auc_score(ylast,p_last):.6f}')
    importance=sorted(zip(names,model.feature_importance(importance_type='gain')),key=lambda z:-z[1])
    pd.DataFrame(importance,columns=['feature','gain']).to_csv(cache/'feature_importance.csv',index=False)
    say('Top features: '+', '.join(f'{k}={v:.0f}' for k,v in importance[:12]))
    (cache/'validation.json').write_text(json.dumps({'first_event_auc':auc,'all_last_day_auc':roc_auc_score(ylast,p_last),
                                         'best_iteration':model.best_iteration,'features':len(names)},indent=2))
    if args.mode=='validate':return
    if auc < args.min_auc and not args.force_submit:
        say(f'SAFETY GATE: local AUC {auc:.6f} < required {args.min_auc:.6f}; '
            'submission NOT generated. Run --mode validate to inspect results, '
            'or --force-submit to override knowingly.')
        return
    say('Fitting final model on all available train days')
    # Concat once; there are no last-day target labels in prior-day statistics.
    allx=np.concatenate([np.asarray(xfit),np.asarray(xlast)],axis=0)
    ally=np.concatenate([np.asarray(yfit),np.asarray(ylast)],axis=0)
    F=lgb.Dataset(allx,label=ally,feature_name=names)
    final_round=max(100,int(model.best_iteration*1.07))
    final=lgb.train(params,F,num_boost_round=final_round)
    xe=np.load(cache/'Xe.npy',mmap_mode='r')
    p=final.predict(xe,num_threads=args.threads)
    p=np.clip(np.nan_to_num(p,nan=0.063,posinf=1.0,neginf=0.0),1e-8,1-1e-8)
    ids=Ev['RID'].reshape(-1)
    assert len(p)==len(ids) and len(set(ids))==len(ids)
    out=pd.DataFrame({'rowid':ids,'predicted_probability':p})
    out.to_csv(args.out,index=False,float_format='%.9g')
    say(f'WROTE {len(out):,} predictions to {args.out}; min {p.min():.5g}, max {p.max():.5g}')
    # Report companion zip, retaining plain CSV for inspection.
    if args.zip:
        from zipfile import ZipFile,ZIP_DEFLATED
        target=str(args.out)+'.zip'
        with ZipFile(target,'w',compression=ZIP_DEFLATED,compresslevel=6) as z:
            z.write(args.out,arcname=Path(args.out).name)
        say('Compressed submission: '+target)

def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--train',default='train.csv'); ap.add_argument('--evaluation',default='evaluation.csv')
    ap.add_argument('--out',default='submission_v22.csv')
    ap.add_argument('--mode',choices=['validate','both','submit'],default='both')
    ap.add_argument('--cache-dir',default='huawei_cache_fast_v22');ap.add_argument('--rebuild',action='store_true')
    ap.add_argument('--threads',type=int,default=min(os.cpu_count() or 4,8))
    ap.add_argument('--dim',type=int,default=32);ap.add_argument('--lr',type=float,default=0.045)
    ap.add_argument('--leaves',type=int,default=63);ap.add_argument('--min-leaf',type=int,default=250)
    ap.add_argument('--rounds',type=int,default=1600);ap.add_argument('--patience',type=int,default=85)
    ap.add_argument('--chunk-rows',type=int,default=150000);ap.add_argument('--feature-chunk',type=int,default=7000)
    ap.add_argument('--limit-events',type=int,default=0,help='Parsing smoke test only; do NOT submit limited-data model')
    ap.add_argument('--zip',action='store_true')
    ap.add_argument('--min-auc',type=float,default=0.8279,
                    help='Do not output a submission below your established v16 local score')
    ap.add_argument('--force-submit',action='store_true',
                    help='Override minimum-AUC safety gate; test submissions may score worse')
    args=ap.parse_args()
    c=Path(args.cache_dir);c.mkdir(parents=True,exist_ok=True)
    marker=c/'cache_manifest.json'
    expected={'train':str(Path(args.train).resolve()),'evaluation':str(Path(args.evaluation).resolve()),
              'dim':args.dim,'limit_events':args.limit_events,'version':3}
    cache_valid=marker.exists() and not args.rebuild and json.loads(marker.read_text())==expected
    if args.mode=='submit':
        if not cache_valid or not (c/'Xe.npy').exists():
            raise SystemExit('Run --mode both first (or use --mode both directly)')
        Ev=load_events(c,'eval'); names=json.loads((c/'feature_names.json').read_text());train(args,c,names,Ev);return
    if cache_valid and (c/'Xe.npy').exists() and (c/'Xfit.npy').exists():
        say('Reusing cached features (no parsing or SVD)')
        Ev=load_events(c,'eval'); names=json.loads((c/'feature_names.json').read_text())
    else:
        U=Encode();I=Encode()
        D=parse(args.train,True,U,I,args.chunk_rows,args.limit_events)
        Ev=parse(args.evaluation,False,U,I,args.chunk_rows,args.limit_events)
        if not np.all(D['Y'].sum(1)<=1):raise ValueError('Multiple clicks in an event')
        if not np.all(D['T'][1:]>=D['T'][:-1]):raise ValueError('Training events must be time sorted')
        save_events(c,'eval',Ev)
        Z,pop=make_embedding(D,len(I.mapping),len(U.mapping),args.dim)
        names=build_feature_sets(D,Ev,Z,pop,c,args.limit_events,args.feature_chunk)
        marker.write_text(json.dumps(expected,indent=2))
    train(args,c,names,Ev)

if __name__=='__main__':main()
