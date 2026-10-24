#!/usr/bin/env python3
"""Huawei TechArena 2026 v16: shared-item set MF -> causal CTR features -> LightGBM.

Design principles:
  * No free per-user embeddings.  Every user representation is formed from clicked items.
  * One item embedding table serves both history and candidate item scoring.
  * Training combines complete-event supervised softmax with extra self-supervision
    from all historically observed clicks. A click may use OTHER clicks from the
    user's observed pre-cutoff set as context (never itself).
  * Negatives for click-log contrastive learning follow observed impression frequency,
    not a uniform item catalog distribution.
  * Every day's MF and click statistics are trained only on earlier timestamps.
  * Two LightGBM models predict candidate clicks and event click/no-click likelihood.
  * First-event/user, chronologically held-out validation targets official global AUC.

Usage:
  python huawei_v16.py --train train.csv --evaluation evaluation.csv --out submission_v16.csv
  python huawei_v16.py --self-test

Requires huawei_v10.py (parsing/causal state) next to this file.
Libraries: pip install numpy pandas scipy scikit-learn torch lightgbm

IMPORTANT: No external leaderboard score is guaranteed. Save each version's caches.
"""
import argparse
import gc
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from scipy.special import expit, logit, softmax
from sklearn.metrics import roc_auc_score

try:
    import huawei_v10 as v
except ImportError as exc:
    raise SystemExit('Place huawei_v10.py next to huawei_v16.py') from exc

BASE = ['hour','time_bucket','day_type','hist_len','hist_unique','hist_clicks_24h',
        'hist_last_age_h','hist_span_h','item_ctr','item_log_n','item_recent_ctr',
        'item_recent_n','item_tb_ctr','item_pop_log','user_ctr','user_log_n',
        'user_event_ctr','user_event_log_n','user_tb_ctr','ui_ctr','ui_log_n',
        'repeat_count','repeat_fraction','repeat_last_age_h','repeat_decay24',
        'event_click_ratio','event_candidate_repeat_count','event_item_pop_mean',
        'mf_score','mf_prob','mf_cos','mf_logp','mf_p0','mf_ctx_norm',
        'mf_max','mf_mean','mf_gap_top2', 'mf_score_dm','mf_score_z',
        'mf_prob_dm','mf_prob_rank','item_ctr_dm','item_ctr_rank','item_pop_dm',
        'repeat_count_dm','ui_ctr_dm']
FEATURES = BASE
EV_FEATURES = ['mf_p0','mf_max','mf_mean','mf_gap_top2','mf_std','mf_entropy',
               'top_item_ctr','mean_item_ctr','top_item_pop','history_len','user_event_ctr',
               'user_ctr','prev_user_events','hour','day_type','candidate_repeats',
               'event_candidate_ctr_spread','top_mf_prob','mean_mf_prob']


def logit_safe(prob):
    return logit(np.clip(np.asarray(prob, dtype=np.float64), 1e-6, 1-1e-6))


def fingerprint(D, E, args):
    h = hashlib.sha256()
    for data in (D,E):
        for k in ('ts','C','user'):
            x = np.asarray(data[k]); h.update(k.encode()); h.update(str(x.shape).encode())
            # All ids/timestamps, not just prefix/suffix. This catches reordered data.
            for i in range(0,len(x),100_000):
                h.update(np.ascontiguousarray(x[i:i+100_000]).view('uint8'))
    h.update(str((args.block_hours,args.ext,FEATURES,EV_FEATURES)).encode())
    return h.hexdigest()[:24]


def v15_fingerprint(Dtr, Dev, block_hours, ext):
    """Reconstruct exactly the fingerprint used in huawei_nn_v15.py."""
    h=hashlib.sha256()
    for D in (Dtr,Dev):
        for name in ('ts','C','user'):
            ar=np.asarray(D[name])
            h.update(str(ar.shape).encode())
            h.update(np.ascontiguousarray(ar[:min(128,len(ar))]).tobytes())
            h.update(np.ascontiguousarray(ar[-min(128,len(ar)):]).tobytes())
    h.update(str((block_hours,ext,20)).encode())
    return h.hexdigest()[:24]

def build_hist(D, log, limit, NI):
    n = len(D['ts']); X = np.empty((n,limit),np.int32); T = np.zeros((n,limit),np.int64)
    for a in range(0,n,20_000):
        b = min(a+20_000,n)
        xi,xt = log.ext(D['user'][a:b].astype(np.int64),D['ts'][a:b],limit)
        X[a:b] = np.where(xi>=0,xi,NI)
        T[a:b] = np.where(xi>=0,xt,0)
    return X,T


class SharedItemMF(nn.Module):
    """Set-based FISM-style MF; no user ID embeddings or recency parameters."""
    def __init__(self, n_items, dim):
        super().__init__()
        self.NI = n_items
        self.emb = nn.Embedding(n_items+1,dim,padding_idx=n_items)
        nn.init.normal_(self.emb.weight,0,0.08)
        with torch.no_grad(): self.emb.weight[n_items].zero_()
        self.bias = nn.Embedding(n_items+1,1,padding_idx=n_items)
        nn.init.zeros_(self.bias.weight)
        self.scale = nn.Parameter(torch.tensor(9.,dtype=torch.float32))
        self.null_base = nn.Parameter(torch.tensor(0.,dtype=torch.float32))
        self.null_hist = nn.Parameter(torch.tensor(0.,dtype=torch.float32))
        self.null_norm = nn.Parameter(torch.tensor(0.,dtype=torch.float32))

    def encode(self,hist):
        mask=(hist!=self.NI).float()
        em=self.emb(hist)
        n=mask.sum(1)
        # Mean explicitly matches the observed unordered-set data mechanism.
        ctx=(em*mask.unsqueeze(-1)).sum(1)/n.clamp_min(1.).unsqueeze(-1)
        return ctx,n

    def logits(self,cand,hist):
        context,n=self.encode(hist)
        vec=self.emb(cand)
        cos=F.cosine_similarity(vec,context[:,None,:],dim=-1)
        scores=(vec*context[:,None,:]).sum(-1)/math.sqrt(vec.shape[-1])
        scores=scores*self.scale.clamp(0.01,70.)+self.bias(cand).squeeze(-1)
        norm=context.norm(dim=1)
        zero=(self.null_base+self.null_hist*torch.log1p(n)
              +self.null_norm*norm)
        return scores,zero,cos,norm

    def forward(self,cand,hist):
        s,z,_,_=self.logits(cand,hist)
        return torch.cat((s,z[:,None]),dim=1)


def log_training_data(log, cutoff, NU):
    """Find eligible pre-cutoff clicks with >=1 other click for the same user."""
    starts=np.searchsorted(log.u,np.arange(NU,dtype=np.int64),side='left')
    end=np.searchsorted(log.key,(np.arange(NU,dtype=np.int64)*(1<<32))+int(cutoff),side='left')
    ids=np.flatnonzero(log.t < cutoff)
    ids=ids[(end[log.u[ids]]-starts[log.u[ids]])>=2]
    return starts,end,ids


def sampled_context(log,anchor,starts,end,rng,length,NI):
    """Sample uniformly from OTHER clicks of the same user, all before cutoff.

    Repeated positions for short histories are intentional; they preserve the
    uniform full-set mean. No clicked anchor is used as its own input.
    """
    users=log.u[anchor]; a=starts[users]; b=end[users]
    counts=b-a-1
    if (counts<=0).any(): raise AssertionError('Click-log anchor has no other click')
    local=anchor-a
    offsets=np.floor(rng.random((len(anchor),length))*counts[:,None]).astype(np.int64)
    ids=a[:,None]+offsets+(offsets>=local[:,None])
    return log.i[ids].astype(np.int64)


def mf_seed(seed, cutoff, n_train_events, D, log, H, NI, NU, impression_pool, args, dev):
    rng=np.random.default_rng(seed); torch.manual_seed(seed)
    starts,end,anchors=log_training_data(log,cutoff,NU)
    if not len(anchors):
        raise ValueError('No usable clicks available before cutoff; increase time window')
    net=SharedItemMF(NI,args.mf_dim).to(dev)
    opt=torch.optim.AdamW(net.parameters(),lr=args.mf_lr,weight_decay=args.mf_wd)
    n_events=n_train_events
    # Only earlier training events are used. Labels for the day being predicted
    # are NEVER passed to this MF model.
    bs=args.mf_batch; hb=args.mf_hist; steps=args.mf_steps
    t0=time.perf_counter()
    for step in range(steps):
        net.train()
        event_loss=torch.tensor(0.,device=dev)
        if n_events:
            ix=rng.integers(0,n_events,size=bs)
            ca=torch.as_tensor(D['C'][ix].astype(np.int64),device=dev)
            hi=torch.as_tensor(H[ix,-hb:].astype(np.int64),device=dev)
            tgt=np.where(D['Y'][ix].sum(1)>0,D['Y'][ix].argmax(1),10).astype(np.int64)
            event_loss=F.cross_entropy(net(ca,hi),torch.as_tensor(tgt,device=dev))
        aid=anchors[rng.integers(0,len(anchors),size=bs)]
        ci=sampled_context(log,aid,starts,end,rng,hb,NI)
        pos=log.i[aid]
        # Sample true displayed items, not uniform IDs. Prevent trivial positive duplicates.
        neg=impression_pool[rng.integers(0,len(impression_pool),size=(bs,args.mf_neg))].copy()
        for _ in range(3):
            clash=(neg==pos[:,None]);
            if not clash.any():break
            neg[clash]=impression_pool[rng.integers(0,len(impression_pool),size=int(clash.sum()))]
        cand=np.column_stack((pos,neg)).astype(np.int64)
        s,z,_,_=net.logits(torch.as_tensor(cand,device=dev),torch.as_tensor(ci,device=dev))
        contrast=F.cross_entropy(s,torch.zeros(bs,dtype=torch.long,device=dev))
        loss=event_loss+args.mf_click_weight*contrast
        opt.zero_grad(set_to_none=True);loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),5.)
        opt.step()
        if step==0 or (step+1)%max(1,steps//3)==0:
            print(f'      MF seed {seed} step {step+1}/{steps}, event CE={event_loss.detach().item():.4f}, '
                  f'click contrast={contrast.detach().item():.4f}, elapsed={time.perf_counter()-t0:.0f}s',flush=True)
    return net


@torch.no_grad()
def mf_features(net,C,H,dev,batch=1024):
    net.eval(); n=len(C)
    out=np.empty((n,10,8),np.float32)
    for a in range(0,n,batch):
        b=min(a+batch,n)
        c=torch.as_tensor(C[a:b].astype(np.int64),device=dev)
        h=torch.as_tensor(H[a:b].astype(np.int64),device=dev)
        s,z,cos,norm=net.logits(c,h)
        sm=torch.softmax(torch.cat((s,z[:,None]),dim=1),dim=1)
        scores=s.cpu().numpy(); pp=sm[:,:10].cpu().numpy()
        zarr=z.cpu().numpy()
        out[a:b,:,0]=scores
        out[a:b,:,1]=pp
        out[a:b,:,2]=cos.cpu().numpy()
        out[a:b,:,3]=np.log(np.maximum(pp,1e-9))
        out[a:b,:,4]=sm[:,10].cpu().numpy()[:,None]
        out[a:b,:,5]=norm.cpu().numpy()[:,None]
        out[a:b,:,6]=(scores-scores.max(axis=1,keepdims=True))
        out[a:b,:,7]=zarr[:,None]
    return out


def manifest_valid(path,fp,shape):
    if not path.exists() or not (path.parent/'manifest.json').exists():return False
    meta=json.loads((path.parent/'manifest.json').read_text())
    return meta.get('fingerprint')==fp and tuple(meta.get('shape',[]))==tuple(shape)


def mf_all_blocks(D,Ev,log,Htr,Hev,bid,t0,NI,NU,args,cache,fp,dev):
    nb=int(bid.max())+1
    ftr=cache/'mf_train.npy'; fev=cache/'mf_eval.npy'
    if (cache/'manifest.json').exists() and ftr.exists() and fev.exists():
        mt=json.loads((cache/'manifest.json').read_text())
        mfconfig=dict(dim=args.mf_dim,steps=args.mf_steps,seeds=args.mf_seeds,
                      lr=args.mf_lr,wd=args.mf_wd,neg=args.mf_neg,hist=args.mf_hist,
                      click_weight=args.mf_click_weight)
        if (mt.get('fingerprint')==fp and mt.get('mfconfig')==mfconfig and
            tuple(mt.get('shape',[]))==(len(bid),10,8)):
            print('Reusing verified MF feature cache',flush=True)
            return np.load(ftr,mmap_mode='r'),np.load(fev,mmap_mode='r')
    print('Building CAUSAL shared-item MF features, independent pre-cutoff models per block',flush=True)
    mat=np.lib.format.open_memmap(ftr,mode='w+',dtype='float32',shape=(len(bid),10,8))
    eva=np.lib.format.open_memmap(fev,mode='w+',dtype='float32',shape=(len(Ev['ts']),10,8))
    starts=np.searchsorted(bid,np.arange(nb+1),side='left')
    mat[:starts[1]]=0
    for block in range(1,nb+1):
        train_end=int(starts[block]) if block<nb else len(bid)
        cutoff=t0+block*args.block_hours*3600
        print(f'  MF block {block}/{nb}: train events={train_end:,}, cutoff={pd.to_datetime(cutoff,unit="s",utc=True)}',flush=True)
        pool=D['C'][:train_end].reshape(-1)
        if len(pool)==0: pool=np.arange(NI,dtype=np.int32)
        if block<nb: C=D['C'][starts[block]:starts[block+1]]; H=Htr[starts[block]:starts[block+1]]
        else: C=Ev['C']; H=Hev
        total=np.zeros((len(C),10,8),np.float32)
        for s in range(args.mf_seeds):
            model=mf_seed(args.seed+1000*block+s,cutoff,train_end,D,log,Htr,
                          NI,NU,pool,args,dev)
            total+=mf_features(model,C,H[:,-args.mf_hist:],dev,args.predict_batch)/args.mf_seeds
            del model;gc.collect()
        if block<nb: mat[starts[block]:starts[block+1]]=total
        else:eva[:]=total
        print(f'    MF block {block}: mean click-p={total[:,:,1].mean():.5f}',flush=True)
        mat.flush();eva.flush()
    mt=dict(fingerprint=fp,shape=list(mat.shape),mfconfig=dict(dim=args.mf_dim,
         steps=args.mf_steps,seeds=args.mf_seeds,lr=args.mf_lr,wd=args.mf_wd,
         neg=args.mf_neg,hist=args.mf_hist,click_weight=args.mf_click_weight))
    (cache/'manifest.json').write_text(json.dumps(mt,indent=2))
    return np.load(ftr,mmap_mode='r'),np.load(fev,mmap_mode='r')


def rank10(x):
    # Candidate order carries no information; ranks are among scores only.
    return (-x).argsort(1,kind='stable').argsort(1).astype(np.float32)+1


def engineer(D,a,b,S,Hist,Htime,mf,pop):
    C=D['C'][a:b].astype(np.int64);Y=D.get('Y'); E=len(C)
    u=D['user'][a:b].astype(np.int64);ts=D['ts'][a:b];tb=D['tb'][a:b].astype(np.int64)
    day=D['dt'][a:b].astype(np.float32)
    hist=Hist[a:b];ht=Htime[a:b]
    valid=ht>0
    age=np.where(valid,np.maximum(ts[:,None]-ht,0)/3600.0,0.)
    length=valid.sum(1)
    repeat=(hist[:,None,:]==C[:,:,None]) & valid[:,None,:]
    rcount=repeat.sum(2).astype(np.float32)
    rep_last=np.where(rcount>0,np.where(repeat,age[:,None,:],np.inf).min(2),-1.)
    decay=(repeat*np.exp(-age[:,None,:]/24.)).sum(2)
    gn=(S.gy+1.)/(S.gn+16.); ge=(S.gevy+1.)/(S.gev+2.)
    cn=S.item_n[C];cy=S.item_y[C]
    itemctr=(cy+30*gn)/(cn+30.)
    recn=S.item_nr[C]; recctr=(S.item_yr[C]+20*itemctr)/(recn+20.)
    ctbctr=(S.item_tb_y[C,tb[:,None]]+20*itemctr)/(S.item_tb_n[C,tb[:,None]]+20.)
    un=S.user_n[u];userctr=(S.user_y[u]+30*gn)/(un+30.)
    unev=S.user_ev[u];uevctr=(S.user_evy[u]+10*ge)/(unev+10.)
    utbctr=(S.user_tb_y[u,tb]+10*userctr)/(S.user_tb_n[u,tb]+10.)
    key=(u[:,None]*S.NI+C).ravel()
    packed=np.fromiter((S.ui.get(int(k),0) for k in key),dtype=np.int64,count=key.size).reshape(E,10)
    uin=packed%1000; uiy=packed//1000
    uictr=(uiy+2*userctr[:,None])/(uin+2.)
    counts=np.where(valid,np.maximum(age,0),0)
    hlage=np.where(length>0,counts.max(1),-1)
    lastage=np.where(length>0,np.where(valid,age,np.inf).min(1),-1)
    hour=(ts%86400)/3600.
    itpop=np.log1p(pop[C]).astype(np.float32)
    mh=mf.astype(np.float32)
    mr=mh[:,:,0];p=mh[:,:,1];cos=mh[:,:,2]
    smx=mr.max(1);smn=mr.mean(1)
    sort=np.sort(mr,axis=1);gap=sort[:,-1]-sort[:,-2]
    def e(x):return np.broadcast_to(np.asarray(x)[:,None],(E,10))
    def dm(x):return x-x.mean(1,keepdims=True)
    def zz(x):return dm(x)/(x.std(1,keepdims=True)+0.1)
    cols=[e(hour),e(tb),e(day),e(length),e(np.array([len(np.unique(q[q>=0])) for q in hist])),
          e(((age<=24)&valid).sum(1)),e(lastage),e(hlage-lastage),
          itemctr,np.log1p(cn),recctr,np.log1p(recn),ctbctr,itpop,
          e(userctr),e(np.log1p(un)),e(uevctr),e(np.log1p(unev)),e(utbctr),
          uictr,np.log1p(uin),rcount,rcount/np.maximum(length[:,None],1),rep_last,decay,
          e(np.full(E,ge)),e((rcount>0).sum(1)),e(itpop.mean(1)),
          mr,p,cos,mh[:,:,3],mh[:,:,4],mh[:,:,5],e(smx),e(smn),e(gap),
          dm(mr),zz(mr),dm(p),rank10(p),dm(itemctr),rank10(itemctr),dm(itpop),dm(rcount),dm(uictr)]
    X=np.stack(cols,axis=2).astype(np.float32)
    assert X.shape[-1]==len(FEATURES), (X.shape,len(FEATURES))
    np.nan_to_num(X,copy=False,nan=-1.,posinf=1e6,neginf=-1e6)
    # Independent event/no-click learner sees only the context and candidate set.
    pp=np.clip(p,1e-10,1)
    evcols=[mh[:,0,4],smx,smn,gap,mr.std(1),-(pp*np.log(pp)).sum(1),
            itemctr.max(1),itemctr.mean(1),itpop.max(1),length,uevctr,userctr,
            unev,hour,day,(rcount>0).sum(1),itemctr.max(1)-itemctr.min(1),
            p.max(1),p.mean(1)]
    Z=np.stack(evcols,axis=1).astype(np.float32)
    np.nan_to_num(Z,copy=False,nan=-1.,posinf=1e6,neginf=-1e6)
    assert Z.shape[-1]==len(EV_FEATURES)
    return X,Z


def build_lgb_features(D,Ev,Htr,Ttr,Hev,Tev,mf_tr,mf_ev,bid,NI,NU,args,cache,fp):
    xpath,zpath=cache/'x_train.npy',cache/'z_train.npy'
    exp,zep=cache/'x_eval.npy',cache/'z_eval.npy'
    mpath=cache/'features_manifest.json'
    shp=(len(bid),10,len(FEATURES)); ze=(len(bid),len(EV_FEATURES))
    mf_conf = (cache/'manifest.json').read_text() if (cache/'manifest.json').exists() else ''
    mf_digest = hashlib.sha256(mf_conf.encode()).hexdigest()[:20]
    if (args.use_cache and all(p.exists() for p in (xpath,zpath,exp,zep,mpath)) and
            json.loads(mpath.read_text()).get('fingerprint')==fp and
            json.loads(mpath.read_text()).get('mf_digest')==mf_digest and
            tuple(json.loads(mpath.read_text()).get('shape',[]))==shp):
        print('Reusing verified causal LightGBM feature cache',flush=True)
        return *(np.load(p,mmap_mode='r') for p in (xpath,zpath,exp,zep)),
    out=np.lib.format.open_memmap(xpath,mode='w+',dtype='float32',shape=shp)
    outz=np.lib.format.open_memmap(zpath,mode='w+',dtype='float32',shape=ze)
    eva=np.lib.format.open_memmap(exp,mode='w+',dtype='float32',shape=(len(Ev['ts']),10,len(FEATURES)))
    ez=np.lib.format.open_memmap(zep,mode='w+',dtype='float32',shape=(len(Ev['ts']),len(EV_FEATURES)))
    S=v.State(NI,NU)
    nb=int(bid.max())+1; starts=np.searchsorted(bid,np.arange(nb+1))
    log=v.ClickLog([D,Ev],NU,NI)
    for b in range(nb):
        start,end=int(starts[b]),int(starts[b+1])
        cutoff=int(D['ts'][0])//(args.block_hours*3600)*(args.block_hours*3600)+b*args.block_hours*3600
        # Historical observed clicks known at the start of this block only.
        good=log.t<cutoff;pop=np.bincount(log.i[good],minlength=NI)
        for a in range(start,end,args.feature_chunk):
            z=min(a+args.feature_chunk,end)
            out[a:z],outz[a:z]=engineer(D,a,z,S,Htr,Ttr,mf_tr[a:z],pop)
        S.item_nr*=args.block_decay;S.item_yr*=args.block_decay
        for a in range(start,end,20_000): v.update_state(S,D,a,min(a+20_000,end),None)
        print(f'  CTR feature block {b}: {end-start:,} events',flush=True)
    cutoff=int(D['ts'][0])//(args.block_hours*3600)*(args.block_hours*3600)+nb*args.block_hours*3600
    pop=np.bincount(log.i[log.t<cutoff],minlength=NI)
    for a in range(0,len(Ev['ts']),args.feature_chunk):
        z=min(a+args.feature_chunk,len(Ev['ts']))
        eva[a:z],ez[a:z]=engineer(Ev,a,z,S,Hev,Tev,mf_ev[a:z],pop)
    for arr in (out,outz,eva,ez):arr.flush()
    mpath.write_text(json.dumps(dict(fingerprint=fp,mf_digest=mf_digest,shape=list(shp),base=FEATURES,
                                     event=EV_FEATURES),indent=2))
    return (np.load(xpath,mmap_mode='r'),np.load(zpath,mmap_mode='r'),
            np.load(exp,mmap_mode='r'),np.load(zep,mmap_mode='r'))


def first_events(D, v0, v1):
    _,first=np.unique(D['user'][v0:v1],return_index=True)
    first=np.sort(first)
    rows=(first[:,None]*10+np.arange(10)[None,:]).ravel()
    a=int(len(first)*.4);b=int(len(first)*.7)
    return (rows,(first[:a,None]*10+np.arange(10)).ravel(),
            (first[a:b,None]*10+np.arange(10)).ravel(),
            (first[b:,None]*10+np.arange(10)).ravel())


def combine(eventprob,candidate_logits,temperature=1.):
    # Global click probability = P(any click at event) * P(this item | click, event).
    scores=np.asarray(candidate_logits).reshape(-1,10)
    return (np.asarray(eventprob).reshape(-1,1)*softmax(scores/max(temperature,1e-4),axis=1)).ravel()


def eval_candidates(y,idx,pred):
    return roc_auc_score(y[idx],pred[idx])


def train_final_lgb(X,Z,Xev,Zev,D,bid,args,cache,fp):
    nb=int(bid.max())+1; v0=int(np.searchsorted(bid,nb-1));v1=len(bid)
    f0=int(np.searchsorted(bid,1))
    fit_y=D['Y'][f0:v0].reshape(-1).astype(np.uint8)
    val_y=D['Y'][v0:v1].reshape(-1).astype(np.uint8)
    event_y=(D['Y'].sum(1)>0).astype(np.uint8)
    all_first,early,select,confirm=first_events(D,v0,v1)
    # Validation indices are relative to the validation-day arrays.
    fitrows=np.arange((v0-f0)*10)
    rng=np.random.default_rng(args.seed)
    keep=(fit_y==1)|(rng.random(len(fit_y))<args.neg_frac)
    print(f'  Candidate LightGBM: {keep.sum():,} sampled fit rows, '
          f'{len(val_y):,} validation rows',flush=True)
    xfit=np.asarray(X[f0:v0].reshape(-1,len(FEATURES))[keep]); yfit=fit_y[keep]
    xva=np.asarray(X[v0:v1].reshape(-1,len(FEATURES)))
    # First-event-only validation for stopping on the first 40% of users.
    pars=dict(objective='binary',metric='auc',learning_rate=args.lgb_lr,num_leaves=args.lgb_leaves,
              max_depth=-1,min_data_in_leaf=180,feature_fraction=.85,
              bagging_fraction=.9,bagging_freq=1,lambda_l2=12.,
              num_threads=args.threads,verbosity=-1,seed=args.seed,force_row_wise=True)
    tr=lgb.Dataset(xfit,label=yfit,feature_name=FEATURES,free_raw_data=True)
    vv=lgb.Dataset(xva[early],label=val_y[early],reference=tr,free_raw_data=True)
    model=lgb.train(pars,tr,num_boost_round=args.lgb_rounds,valid_sets=[vv],
                    callbacks=[lgb.early_stopping(args.early_stop,verbose=False),lgb.log_evaluation(100)])
    rounds=model.best_iteration or args.lgb_rounds
    validp=model.predict(xva,num_iteration=rounds)
    print(f'  Candidate valid AUC all={roc_auc_score(val_y,validp):.6f} '
          f'first-event={eval_candidates(val_y,all_first,validp):.6f} round={rounds}',flush=True)
    # Rare-item and sparse-history diagnostics reveal whether the shared MF helps
    # exactly where competing systems reported their weakest results.
    counts=np.expm1(np.asarray(X[v0:v1,: ,FEATURES.index('item_log_n')])).reshape(-1)
    print('  FIRST-USER AUC by historical ITEM impressions (validation):',flush=True)
    for lo,hi in ((0,5),(5,10),(10,20),(20,40),(40,np.inf)):
        indices=all_first[(counts[all_first]>=lo)&(counts[all_first]<hi)]
        if len(indices)>=100 and len(np.unique(val_y[indices]))==2:
            print(f'    impressions [{lo},{hi}): n={len(indices):,} AUC={roc_auc_score(val_y[indices],validp[indices]):.5f}',flush=True)
    gains=model.feature_importance(importance_type='gain')
    bestfeat=np.argsort(gains)[::-1][:15]
    print('  LightGBM leading features:',', '.join(f'{FEATURES[i]}={gains[i]:.0f}' for i in bestfeat),flush=True)
    np.save(cache/'candidate_val_logit.npy',logit_safe(validp).astype(np.float32))
    print('  Training event-click LightGBM...',flush=True)
    evp=dict(objective='binary',metric='auc',learning_rate=.04,num_leaves=31,
             min_data_in_leaf=150,lambda_l2=10.,verbosity=-1,num_threads=args.threads,seed=args.seed)
    zev=np.asarray(Z[v0:v1]); zv_y=event_y[v0:v1]
    # Convert early row indices to event indexes, not individual candidates.
    tr_e=lgb.Dataset(np.asarray(Z[f0:v0]),label=event_y[f0:v0],feature_name=EV_FEATURES)
    va_e=lgb.Dataset(zev[early[::10]//10],label=zv_y[early[::10]//10],reference=tr_e)
    eventmod=lgb.train(evp,tr_e,num_boost_round=min(args.lgb_rounds,1200),valid_sets=[va_e],
                      callbacks=[lgb.early_stopping(args.early_stop,verbose=False),lgb.log_evaluation(150)])
    evround=eventmod.best_iteration or 300
    pev=eventmod.predict(zev,num_iteration=evround)
    print(f'  Event validation AUC={roc_auc_score(zv_y,pev):.6f} rounds={evround}',flush=True)
    np.save(cache/'event_val_probability.npy',pev.astype(np.float32))
    gc.collect()
    # Preserve MF-only and candidate scores, used to verify whether new features help.
    candidates={'binary':validp,
                'two_stage_T1':combine(pev,logit_safe(validp),1.),
                'two_stage_T1p3':combine(pev,logit_safe(validp),1.3),
                'two_stage_T0p7':combine(pev,logit_safe(validp),.7)}
    for alpha in (.2,.5,1.0):
        candidates[f'event_resid_{alpha}']=expit(logit_safe(validp)+alpha*logit_safe(pev).repeat(10))
    # MF-only score directly tests additional information against baseline.
    mf=np.asarray(X[v0:v1,: ,FEATURES.index('mf_prob')]).reshape(-1)
    candidates['mf_only']=mf
    for w in (.10,.25):
        candidates[f'blend_mf_{w}']=(1-w)*validp+w*mf
    # Optional correctly validated teacher ensemble. NO silent data-order assumptions.
    teacher=Path(args.teacher_cache)
    pv=teacher/'nn_val_logit.npy';pe=teacher/'nn_eval_logit.npy'
    v15_eval=None
    if pv.exists() and pe.exists():
        man=teacher/'prediction_manifest.json'
        # Only explicitly trust caches when compatibility can be checked or user opts in.
        valid=False
        if man.exists():
            old=json.loads(man.read_text())
            if (old.get('validation_n')==len(val_y) and old.get('evaluation_n')==len(Xev)*10
                    and old.get('fingerprint')==args.v15_fp):
                valid=True
        if (not valid) and args.trust_teacher:
            valid=True
        if valid:
            tv=np.load(pv).reshape(-1);te=np.load(pe).reshape(-1)
            if len(tv)==len(val_y) and len(te)==len(Xev)*10:
                candidates['v15_teacher']=expit(tv)
                v15_eval=te
                print('  Adding v15 NN teacher logits for optional blending',flush=True)
        if v15_eval is None:print('  WARNING: v15 teacher cache mismatch or unverifiable; skipping',flush=True)
    # Select on the middle 30% and report genuinely untouched later 30%.
    scored=sorted(((eval_candidates(val_y,select,p),k) for k,p in candidates.items()),reverse=True)
    print('  FIRST-USER selection and confirmation (new candidate methods):',flush=True)
    for score,k in scored:
        print(f'    {k:22s} selection={score:.6f} confirmation={eval_candidates(val_y,confirm,candidates[k]):.6f}',flush=True)
    best_name=scored[0][1];best_select=scored[0][0]
    # Fixed-grid blend between strong binary and v15 teacher; tune only selection.
    if 'v15_teacher' in candidates:
        for weight in (.2,.4,.6,.8):
            for mode in ('prob','logit'):
                if mode=='prob':
                    pred=(1-weight)*validp+weight*candidates['v15_teacher']
                else:
                    pred=expit((1-weight)*logit_safe(validp)+weight*logit_safe(candidates['v15_teacher']))
                key=f'blend_teacher_{mode}_{weight}'
                candidates[key]=pred
                value=eval_candidates(val_y,select,pred)
                if value>best_select+args.selection_gain:best_select,best_name=value,key
    conf_baseline=eval_candidates(val_y,confirm,validp)
    conf_best=eval_candidates(val_y,confirm,candidates[best_name])
    if conf_best<conf_baseline+args.confirm_gain:
        print(f'  Confirmation guardrail {conf_best:.6f} vs binary {conf_baseline:.6f}: binary selected',flush=True)
        best_name='binary'
    print(f'  Chosen postprocessing={best_name} first-event confirmation='
          f'{eval_candidates(val_y,confirm,candidates[best_name]):.6f}',flush=True)
    # Refits are trained with same *causal features* (validation block was built
    # without seeing its own labels), and time-based split no longer used.
    del model,eventmod,tr,vv,tr_e,va_e,xfit,xva
    gc.collect()
    print('  Fitting full-data candidate LightGBM...',flush=True)
    yall=D['Y'][f0:].reshape(-1).astype(np.uint8)
    mask=(yall==1)|(np.random.default_rng(args.seed+777).random(len(yall))<args.neg_frac)
    fullx=np.asarray(X[f0:].reshape(-1,len(FEATURES))[mask]);fully=yall[mask]
    full_lgb=lgb.train(pars,lgb.Dataset(fullx,label=fully,feature_name=FEATURES),
                       num_boost_round=max(20,int(rounds*args.refit_scale)))
    del fullx,fully;gc.collect()
    pev_eval=full_lgb.predict(np.asarray(Xev).reshape(-1,len(FEATURES)))
    full_lgb.save_model(str(cache/'candidate_model.txt'))
    del full_lgb;gc.collect()
    print('  Fitting full-data event-click LightGBM...',flush=True)
    full_event=lgb.train(evp,lgb.Dataset(np.asarray(Z[f0:]),label=event_y[f0:],feature_name=EV_FEATURES),
                         num_boost_round=max(20,int(evround*args.refit_scale)))
    event_eval=full_event.predict(np.asarray(Zev))
    full_event.save_model(str(cache/'event_model.txt'))
    del full_event;gc.collect()
    np.save(cache/'candidate_eval_logit.npy',logit_safe(pev_eval).astype(np.float32))
    np.save(cache/'event_eval_probability.npy',event_eval.astype(np.float32))
    if best_name=='binary':out=pev_eval
    elif best_name.startswith('two_stage_T'):
        temp={'two_stage_T1':1.,'two_stage_T1p3':1.3,'two_stage_T0p7':.7}[best_name]
        out=combine(event_eval,logit_safe(pev_eval),temp)
    elif best_name.startswith('event_resid_'):
        alpha=float(best_name.removeprefix('event_resid_'))
        out=expit(logit_safe(pev_eval)+alpha*logit_safe(event_eval).repeat(10))
    elif best_name=='mf_only':
        out=np.asarray(Xev[:,:,FEATURES.index('mf_prob')]).reshape(-1)
    elif best_name=='v15_teacher':out=expit(v15_eval)
    elif best_name.startswith('blend_mf_'):
        weight=float(best_name.removeprefix('blend_mf_'))
        out=(1-weight)*pev_eval+weight*np.asarray(Xev[:,:,FEATURES.index('mf_prob')]).reshape(-1)
    elif best_name.startswith('blend_teacher_'):
        _,_,mode,weight=best_name.split('_')
        weight=float(weight)
        if mode=='prob':out=(1-weight)*pev_eval+weight*expit(v15_eval)
        else:out=expit((1-weight)*logit_safe(pev_eval)+weight*v15_eval)
    else:raise RuntimeError('Unknown blend choice '+best_name)
    return np.clip(np.asarray(out),0,1),dict(binary_auc=eval_candidates(val_y,all_first,validp),
          chosen=best_name,selection=best_select,confirmation=eval_candidates(val_y,confirm,candidates[best_name]),
          best_round=rounds,event_round=evround)


def validate_submission(rowids,pred,outfile):
    if len(rowids)!=len(pred):raise ValueError('Prediction/rowid mismatch')
    if not np.isfinite(pred).all() or np.any(pred<0) or np.any(pred>1):
        raise ValueError('Bad predicted probabilities')
    if len(np.unique(rowids))!=len(rowids):raise ValueError('Duplicate rowid')
    path=Path(outfile);path.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame({'rowid':rowids,'predicted_probability':pred}).to_csv(path,index=False,float_format='%.9g')
    print(f'SAVED {path.resolve()} ({len(rowids):,} rows)',flush=True)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train',default='train.csv');parser.add_argument('--evaluation',default='evaluation.csv')
    parser.add_argument('--out',default='submission_v16.csv');parser.add_argument('--cache-dir',default='huawei_cache_v16')
    parser.add_argument('--teacher-cache',default='huawei_cache_v15');parser.add_argument('--trust-teacher',action='store_true')
    parser.add_argument('--use-cache',action='store_true',help='Reuse validated MF and CTR features')
    parser.add_argument('--self-test',action='store_true')
    parser.add_argument('--device',default='auto',choices=['cpu','cuda','auto'])
    parser.add_argument('--threads',type=int,default=min(8,os.cpu_count() or 8));parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--ext',type=int,default=64);parser.add_argument('--block-hours',type=int,default=24)
    parser.add_argument('--mf-dim',type=int,default=48);parser.add_argument('--mf-batch',type=int,default=256)
    parser.add_argument('--mf-hist',type=int,default=48);parser.add_argument('--mf-seeds',type=int,default=2)
    parser.add_argument('--mf-steps',type=int,default=1000);parser.add_argument('--mf-lr',type=float,default=.007)
    parser.add_argument('--mf-wd',type=float,default=.0001);parser.add_argument('--mf-neg',type=int,default=9)
    parser.add_argument('--mf-click-weight',type=float,default=.35)
    parser.add_argument('--predict-batch',type=int,default=1024);parser.add_argument('--feature-chunk',type=int,default=4000)
    parser.add_argument('--block-decay',type=float,default=.65);parser.add_argument('--neg-frac',type=float,default=.75)
    parser.add_argument('--lgb-lr',type=float,default=.035);parser.add_argument('--lgb-leaves',type=int,default=63)
    parser.add_argument('--lgb-rounds',type=int,default=2000);parser.add_argument('--early-stop',type=int,default=85)
    parser.add_argument('--refit-scale',type=float,default=1.05);parser.add_argument('--selection-gain',type=float,default=.0001)
    parser.add_argument('--confirm-gain',type=float,default=0.)
    args=parser.parse_args(argv)
    torch.set_num_threads(args.threads)
    if args.device=='auto':device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:device=torch.device(args.device)
    if args.mf_hist>args.ext:raise ValueError('--mf-hist must not exceed --ext')
    cache=Path(args.cache_dir);cache.mkdir(parents=True,exist_ok=True)
    print('Running Huawei v16 on',device,' | threads:',args.threads,flush=True)
    if args.self_test:
        test_self(args,device);return
    uc,ic=v.Coder(),v.Coder()
    D=v.parse_csv(args.train,True,uc,ic,200_000)
    E=v.parse_csv(args.evaluation,False,uc,ic,200_000)
    NI,NU=len(ic.d),len(uc.d)
    bid=((D['ts']-(int(D['ts'].min())//(args.block_hours*3600)*args.block_hours*3600))//(args.block_hours*3600)).astype(np.int32)
    nb=int(bid.max())+1
    if nb<4:raise ValueError('Need at least 4 complete time blocks for robust validation')
    t0=int(D['ts'].min())//(args.block_hours*3600)*args.block_hours*3600
    fp=fingerprint(D,E,args)
    args.v15_fp=v15_fingerprint(D,E,args.block_hours,args.ext)
    print(f'Input events={len(bid):,}, eval={len(E["ts"]):,}, users={NU:,}, items={NI:,}, days={nb}',flush=True)
    log=v.ClickLog([D,E],NU,NI)
    H,T=build_hist(D,log,args.ext,NI)
    He,Te=build_hist(E,log,args.ext,NI)
    mftr,mfev=mf_all_blocks(D,E,log,H,He,bid,t0,NI,NU,args,cache,fp,device)
    X,Z,Xev,Zev=build_lgb_features(D,E,H,T,He,Te,mftr,mfev,bid,NI,NU,args,cache,fp)
    pred,report=train_final_lgb(X,Z,Xev,Zev,D,bid,args,cache,fp)
    validate_submission(E['rowid'].reshape(-1).astype(str),pred,args.out)
    (cache/'validation_report.json').write_text(json.dumps(report,indent=2))
    print('Validation summary:',report,flush=True)


def test_self(args,device):
    ni=30;net=SharedItemMF(ni,16).to(device)
    c=torch.randint(0,ni,(4,10),device=device)
    h=torch.randint(0,ni,(4,12),device=device);h[:,0]=ni
    y=torch.tensor([10,0,2,4],device=device)
    p=net(c,h)
    assert p.shape==(4,11)
    loss=F.cross_entropy(p,y);loss.backward()
    assert torch.isfinite(loss)
    out=mf_features(net,c.cpu().numpy(),h.cpu().numpy(),device,batch=2)
    assert out.shape==(4,10,8) and np.isfinite(out).all()
    a=combine(np.array([.5,.7]),np.random.randn(20))
    assert a.shape==(20,) and all(np.isfinite(a))
    print('PASS: shared MF forward/backward, softmax, MF features and two-stage probabilities')


if __name__=='__main__': main()
