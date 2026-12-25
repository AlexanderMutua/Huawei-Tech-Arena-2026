#!/usr/bin/env python3
"""Huawei v17: exact v10 baseline + causal sparse item-item collaborative features.

Dependency: huawei_v10.py beside this file. Does not modify the baseline script.

Run:
 python huawei_v17.py --train train.csv --evaluation evaluation.csv --cache-dir huawei_cache_v17 --out submission_v17.csv

Ablation:
 python huawei_v17.py --use-cache --cache-dir huawei_cache_v17 --out submission_v17_leaves31.csv --leaves 31

Optional after training to compare an existing v15 submission (requires matching row IDs):
 python huawei_v17.py --blend-csv submission_nn_v15.csv --candidate-csv submission_v17.csv --evaluation evaluation.csv --out submission_v17_blend.csv --blend-weight 0.2

The blending command is for preparing a candidate submission only; it does not claim validation improvement.
"""
import argparse
import gc
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.metrics import roc_auc_score

import huawei_v10 as base

VERSION='v17_graph_v2_eval_cutoff_fix'


def build_sparse_graph(log, cutoff, n_items, topk=40, max_hist=48, shrink=10.0):
    """Binary user/item co-click graph. Only clicks timestamped before cutoff are used.

    Each user contributes at most max_hist distinct latest items. Weighting each user
    by 1/sqrt(history size) prevents very active users dominating associations.
    """
    m = log.t < cutoff
    users = log.u[m]
    items = log.i[m]
    # log is sorted by user, then timestamp; use last max_hist distinct items per user
    changes = np.r_[0, np.flatnonzero(np.diff(users)) + 1, len(users)]
    rr, cc, ww = [], [], []
    for a,b in zip(changes[:-1],changes[1:]):
        seen=set(); pick=[]
        for it in items[a:b][::-1]:
            it=int(it)
            if it not in seen:
                seen.add(it); pick.append(it)
                if len(pick)>=max_hist: break
        if len(pick)<2: continue
        rr.append(np.full(len(pick),len(rr),dtype=np.int32))
        cc.append(np.asarray(pick,dtype=np.int32))
        ww.append(np.full(len(pick),1.0/np.sqrt(len(pick)),dtype=np.float32))
    if not rr:
        return sp.csr_matrix((n_items,n_items),dtype=np.float32)
    rid=np.concatenate(rr); cid=np.concatenate(cc); val=np.concatenate(ww)
    mat=sp.csr_matrix((val,(rid,cid)), shape=(len(rr),n_items),dtype=np.float32)
    co=(mat.T @ mat).tocsr()
    co.setdiag(0); co.eliminate_zeros()
    pop=np.asarray(mat.power(2).sum(axis=0)).ravel().astype(np.float32)
    indptr=co.indptr; idx=co.indices; dat=co.data
    # Cosine with shrinkage, pruning to top K neighbours per item.
    starts=[]; ends=[]; values=[]
    for it in range(n_items):
        a,b=indptr[it],indptr[it+1]
        if a==b: continue
        ix=idx[a:b]
        score=dat[a:b]/(np.sqrt(pop[it]*pop[ix])+shrink)
        if len(score)>topk:
            keep=np.argpartition(score,-topk)[-topk:]
            ix=ix[keep]; score=score[keep]
        starts.append(np.full(len(ix),it,dtype=np.int32))
        ends.append(ix.astype(np.int32,copy=False))
        values.append(score.astype(np.float32,copy=False))
    del mat,co
    if not starts: return sp.csr_matrix((n_items,n_items),dtype=np.float32)
    graph=sp.csr_matrix((np.concatenate(values),(np.concatenate(starts),np.concatenate(ends))),shape=(n_items,n_items))
    graph.sort_indices()
    return graph


class GraphFeatures:
    def __init__(self, args, cache):
        self.args=args; self.cache=cache; self.active=None; self.graph=None; self.log=None
        self.n_items=None; self.t0=None; self.step=None; self.eval_block=None

    def bind(self, log, n_items, t0, block_seconds, eval_cutoff=None):
        self.log=log; self.n_items=n_items; self.t0=t0; self.step=block_seconds
        self.eval_block = None if eval_cutoff is None else int((eval_cutoff - t0) // block_seconds)

    def get(self, block):
        if self.active==block: return self.graph
        path=self.cache / f'graph_block_{block}.npz'
        if path.exists():
            graph=sp.load_npz(path).tocsr()
        else:
            cutoff=self.t0 + block*self.step
            print(f'  Graph block {block}: constructing from clicks prior to {pd.to_datetime(cutoff,unit="s",utc=True)}',flush=True)
            graph=build_sparse_graph(self.log,cutoff,self.n_items,self.args.graph_topk,self.args.graph_hist,self.args.graph_shrink)
            sp.save_npz(path,graph,compressed=True)
            print(f'  Graph block {block}: nnz={graph.nnz:,}',flush=True)
        self.active=block;self.graph=graph
        gc.collect()
        return graph

    def features(self,D,a,b):
        """Score a chunk even when it contains events from multiple UTC days.

        Evaluation can include users whose first post-cutoff event occurs days
        later. Freeze graph parameters at the TRAIN/EVALUATION cutoff for all
        evaluation events (otherwise a future graph could use future clicks).
        """
        if b <= a:
            return np.empty((0, 6), dtype=np.float32)
        ts = D['ts'][a:b].astype(np.int64)
        blocks = (ts - self.t0) // self.step
        if self.eval_block is not None:
            blocks = np.minimum(blocks, self.eval_block)
        # Fast path: this is the usual training block and all evaluation events
        # when the graph is frozen at the training cutoff.
        if np.all(blocks == blocks[0]):
            return self._features_block(D, a, b, int(blocks[0]))
        result = np.empty(((b-a)*10, 6), dtype=np.float32)
        # Preserve row order even when the events are interleaved by block.
        for block in np.unique(blocks):
            positions = np.flatnonzero(blocks == block)
            subset = {k: value[a:b][positions] for k, value in D.items()}
            result[(positions[:,None]*10 + np.arange(10)).reshape(-1)] = \
                self._features_block(subset, 0, len(positions), int(block))
        return result

    def _features_block(self,D,a,b,block):
        C=D['C'][a:b]; users=D['user'][a:b]; ts=D['ts'][a:b]
        graph=self.get(block)
        E=len(C)
        hi,ht=self.log.ext(users.astype(np.int64),ts,self.args.graph_hist)
        valid=hi>=0
        r=np.repeat(np.arange(E,dtype=np.int32),valid.sum(1))
        it=hi[valid]
        mat=sp.csr_matrix((np.ones(len(it),np.float32),(r,it)),shape=(E,self.n_items))
        mat.sum_duplicates()
        mat.data.fill(1.0)  # user click set, not sequence frequency
        scores=(mat @ graph).tocsr()
        row=np.repeat(np.arange(E),10)
        cand=C.reshape(-1)
        total=np.asarray(scores[row,cand]).reshape(E,10).astype(np.float32)
        hsz=mat.getnnz(axis=1).astype(np.float32)
        avg=total/np.sqrt(np.maximum(hsz[:,None],1.0))
        maxv=np.zeros_like(total)
        # largest association to any previously clicked item, with batched subscript lookups
        # sparse graph is directed from history item to candidate item
        for q in range(E):
            a_,b_=mat.indptr[q],mat.indptr[q+1]
            if b_<=a_: continue
            history_items=mat.indices[a_:b_]
            sub=graph[history_items,:][:,C[q]].toarray()
            maxv[q]=sub.max(axis=0) if sub.size else 0.0
        avg_rank=avg-avg.mean(1,keepdims=True)
        max_rank=maxv-maxv.mean(1,keepdims=True)
        frac=(total>0).astype(np.float32)
        return np.stack([total,avg,maxv,frac,avg_rank,max_rank],axis=-1).reshape(E*10,6)


def blend_csv(args):
    evaluation=pd.read_csv(args.evaluation,usecols=['rowid'],dtype={'rowid':str})
    v=pd.read_csv(args.candidate_csv,dtype={'rowid':str})
    n=pd.read_csv(args.blend_csv,dtype={'rowid':str})
    for tag,frame in [('candidate',v),('teacher',n)]:
        if list(frame.columns)!=['rowid','predicted_probability']:raise ValueError(f'Invalid {tag} columns')
        if frame.rowid.duplicated().any():raise ValueError(f'Duplicate {tag} rowids')
    m=evaluation[['rowid']].merge(v,on='rowid',how='left',validate='one_to_one').merge(n,on='rowid',how='left',suffixes=('_new','_teacher'),validate='one_to_one')
    if m.isna().any().any():raise ValueError('Prediction row IDs do not align with evaluation CSV')
    from scipy.special import logit,expit
    w=args.blend_weight
    p1=np.clip(m.predicted_probability_new.to_numpy(),1e-6,1-1e-6)
    p2=np.clip(m.predicted_probability_teacher.to_numpy(),1e-6,1-1e-6)
    pred=expit(w*logit(p1)+(1-w)*logit(p2))
    pd.DataFrame({'rowid':m.rowid,'predicted_probability':pred}).to_csv(args.out,index=False)
    print(f'Wrote {args.out}; new-model weight {w}; IMPORTANT: weight must be validated on held-out data.',flush=True)


def validated_teacher_blend(cache, teacher_cache, train_path, evaluation_path, output):
    """Selection/confirmation test against prior v15 neural predictions.

    Predictions must use the same exact training/evaluation files and sorted event order.
    """
    from scipy.special import expit,logit
    teacher=Path(teacher_cache)
    paths=[cache/'val_logit.npy',cache/'eval_logit.npy',teacher/'nn_val_logit.npy',teacher/'nn_eval_logit.npy']
    if not all(x.exists() for x in paths):
        print('Teacher blend skipped: one or more logit cache arrays are missing',flush=True)
        return
    newv,newe,oldv,olde=[np.load(p,mmap_mode='r') for p in paths]
    yy=np.load(cache/'yval.npy'); users=np.load(cache/'val_users.npy')
    if len(newv)!=len(oldv) or len(yy)!=len(newv) or len(newe)!=len(olde):
        raise ValueError('Incompatible teacher/new prediction array lengths')
    _,first=np.unique(users,return_index=True)
    first=np.sort(first)
    rows=(first[:,None]*10+np.arange(10)).reshape(-1,10)
    mid=len(rows)//2
    sel=rows[:mid].reshape(-1); conf=rows[mid:].reshape(-1)
    if len(sel)<50 or len(conf)<50:
        print('Teacher blend skipped: insufficient first-event observations',flush=True);return
    vals=[]
    for w in (0.0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0):
        # w = NEW model fraction; all inputs are log-odds
        pred=w*newv[sel]+(1-w)*oldv[sel]
        score=roc_auc_score(yy[sel],pred)
        vals.append((score,w))
    _,chosen=max(vals)
    score_new=roc_auc_score(yy[conf],newv[conf]);score_teacher=roc_auc_score(yy[conf],oldv[conf])
    blended=roc_auc_score(yy[conf],chosen*newv[conf]+(1-chosen)*oldv[conf])
    if blended>max(score_new,score_teacher)+0.0001:
        mode='blend';w=chosen
    elif score_new>=score_teacher:
        mode='new';w=1.0
    else:
        mode='teacher';w=0.0
    print(f'Ensemble first-event confirmation: new={score_new:.6f}, teacher={score_teacher:.6f}, '
          f'candidate blend={blended:.6f}, chosen={mode} new-weight={w:.2f}',flush=True)
    # Must not assume the teacher evaluation array order without explicitly
    # comparing row IDs, when available. Both pipelines use v10.parse_csv sorted by timestamp.
    new_ids=np.load(cache/'rowid.npy').astype(str)
    if (teacher/'rowid.npy').exists():
        teacher_ids=np.load(teacher/'rowid.npy').astype(str)
        if not np.array_equal(new_ids,teacher_ids):
            raise ValueError('Teacher and new evaluation row IDs differ')
    z=w*np.asarray(newe)+(1-w)*np.asarray(olde)
    out=pd.DataFrame({'rowid':new_ids,'predicted_probability':expit(z)})
    if out.rowid.duplicated().any() or not np.isfinite(out.predicted_probability).all():
        raise ValueError('Invalid blended submission')
    out.to_csv(output,index=False,float_format='%.9f')
    print(f'SAVED validated ensemble {output} ({len(out):,} rows)',flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--train',default='train.csv');parser.add_argument('--evaluation',default='evaluation.csv')
    parser.add_argument('--out',default='submission_v17.csv');parser.add_argument('--cache-dir',default='huawei_cache_v17')
    parser.add_argument('--use-cache',action='store_true');parser.add_argument('--threads',type=int,default=8)
    parser.add_argument('--leaves',type=int,default=63);parser.add_argument('--lr',type=float,default=0.035)
    parser.add_argument('--seeds',type=int,default=2);parser.add_argument('--max-trees',type=int,default=1600)
    parser.add_argument('--graph-topk',type=int,default=40);parser.add_argument('--graph-hist',type=int,default=48)
    parser.add_argument('--graph-shrink',type=float,default=10.0)
    parser.add_argument('--teacher-cache',default=None,help='optional v15 prediction cache for validated ensemble')
    parser.add_argument('--blend-csv');parser.add_argument('--candidate-csv');parser.add_argument('--blend-weight',type=float,default=0.2)
    args,unknown=parser.parse_known_args()
    if args.blend_csv:
        if not args.candidate_csv: parser.error('--candidate-csv is required with --blend-csv')
        return blend_csv(args)
    cache=Path(args.cache_dir);cache.mkdir(parents=True,exist_ok=True)
    manifest=cache/'v17_manifest.json'
    opts=dict(version=VERSION,train=os.path.abspath(args.train),evaluation=os.path.abspath(args.evaluation),topk=args.graph_topk,hist=args.graph_hist,shrink=args.graph_shrink)
    if args.use_cache:
        if not manifest.exists() or json.loads(manifest.read_text())!=opts:
            raise ValueError('Missing or incompatible v17 cache: run without --use-cache to rebuild')
    else:
        if manifest.exists() and json.loads(manifest.read_text())!=opts:
            raise ValueError('Cache directory has different graph settings. Choose another --cache-dir')
        # Read once to prepare click-log and causally keyed item graphs.
        print('Preparing click log for sparse graph features ...',flush=True)
        uc,ic=base.Coder(),base.Coder()
        Dtr=base.parse_csv(args.train,True,uc,ic,200_000)
        Dev=base.parse_csv(args.evaluation,False,uc,ic,200_000)
        log=base.ClickLog([Dtr,Dev],len(uc.d),len(ic.d))
        t0=int(Dtr['ts'].min())//86400*86400
        eval_cutoff=t0 + (int((Dtr['ts'].max()-t0)//86400)+1)*86400
        gf=GraphFeatures(args,cache);gf.bind(log,len(ic.d),t0,86400,eval_cutoff=eval_cutoff)
        del Dtr,Dev,uc,ic
        gc.collect()
        old_build=base.build_chunk
        def augmented(D,a,b,S,T,clicklog,L,LRW):
            X,names=old_build(D,a,b,S,T,clicklog,L,LRW)
            G=gf.features(D,a,b)
            return np.concatenate([X,G],axis=1),names+['graph_sum','graph_avg','graph_max','graph_has_match','graph_avg_dm','graph_max_dm']
        base.build_chunk=augmented
        # The full original v10 machinery is retained, including conditional logit, aligned SVD,
        # causal popularity and user statistics. Only six graph features are appended.
    original_argv=sys.argv
    sys.argv=[original_argv[0],'--train',args.train,'--evaluation',args.evaluation,
              '--out',args.out,'--cache-dir',args.cache_dir,'--threads',str(args.threads),
              '--leaves',str(args.leaves),'--lr',str(args.lr),'--seeds',str(args.seeds),
              '--max-trees',str(args.max_trees),'--ext','64','--block-hours','24']
    if args.use_cache:sys.argv.append('--use-cache')
    try:
        base.main()
        if not args.use_cache:manifest.write_text(json.dumps(opts,indent=2))
        if args.teacher_cache:
            validated_teacher_blend(cache,args.teacher_cache,args.train,args.evaluation,
                                    str(Path(args.out).with_name(Path(args.out).stem+'_ensemble.csv')))
    finally:sys.argv=original_argv

if __name__=='__main__':main()
