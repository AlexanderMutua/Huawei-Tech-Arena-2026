#!/usr/bin/env python3
"""Huawei TechArena v15: causal wide-and-deep CTR ensemble.

Requires huawei_v10.py beside this file, plus train.csv and evaluation.csv.

New experimental ingredients versus v14:
 - Causal, block-frozen user/item/user-item click-rate statistics as neural inputs.
 - Dual target-aware attention, low-rank feature crosses, item bias and set context.
 - Optional minibatch pairwise global-AUC surrogate alongside event cross entropy.
 - True chronological first-event-per-user selection/confirmation split.
 - Final refit trained on all labels (no averaging differently trained models).
 - Conservative validation-selected blending with optional v14/v13/LGB predictions.

No specific leaderboard AUC is promised. Run --self-test for a small internal test.

Examples (PowerShell, within the competition folder):
 python huawei_nn_v15.py --train train.csv --evaluation evaluation.csv --out submission_nn_v15.csv
 python huawei_nn_v15.py --blend-only --cache-dir huawei_cache_v15 --out submission_v15_reblend.csv
 python huawei_nn_v15.py --self-test
"""
import argparse
import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import roc_auc_score
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    import huawei_v10 as v
except ImportError as ex:
    raise SystemExit("Place huawei_v10.py alongside huawei_nn_v15.py") from ex

STATS = [
    'item_ctr', 'item_tb_ctr', 'item_ctr_recent', 'item_log_exposures',
    'item_log_recent', 'user_ctr', 'user_event_click_rate', 'user_tb_ctr',
    'user_log_exposures', 'user_log_events', 'ui_ctr', 'ui_log_exposures',
    'expo_log_n', 'expo_log_gap_h', 'expo_fraction', 'expo_no_click_log',
    'user_event_log_n', 'user_event_gap_h', 'global_ctr', 'global_event_click_rate'
]
SF = len(STATS)


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)


def finger(Dtr, Dev, block_hours, ext):
    # Used to prevent accidental reuse of *v15* caches after a changed data/order.
    h = hashlib.sha256()
    for D in (Dtr, Dev):
        for name in ('ts', 'C', 'user'):
            ar = np.asarray(D[name])
            h.update(str(ar.shape).encode())
            h.update(np.ascontiguousarray(ar[: min(128, len(ar))]).tobytes())
            h.update(np.ascontiguousarray(ar[-min(128, len(ar)):]).tobytes())
    h.update(str((block_hours, ext, SF)).encode())
    return h.hexdigest()[:24]


def compute_stat_chunk(D, a, b, S, EI):
    """Candidate features using *past blocks only* for clicked-label statistics.

    Exposure/event counts can use earlier events in the SAME block because
    EventIndex is label-free and enforces strictly-earlier timestamp.
    """
    C = np.asarray(D['C'][a:b], dtype=np.int64)
    u = np.asarray(D['user'][a:b], dtype=np.int64)
    ts = D['ts'][a:b]
    tb = np.asarray(D['tb'][a:b], dtype=np.int64)
    n = len(u)
    NI = S.NI
    g = (S.gy + 1.) / (S.gn + 16.)
    gev = (S.gevy + 1.) / (S.gev + 2.)

    item_n = S.item_n[C]
    item_ctr = (S.item_y[C] + 30. * g) / (item_n + 30.)
    recent_n = S.item_nr[C]
    recent_ctr = (S.item_yr[C] + 20. * item_ctr) / (recent_n + 20.)
    tb_n, tb_y = S.item_tb_n[C, tb[:, None]], S.item_tb_y[C, tb[:, None]]
    item_tb_ctr = (tb_y + 20. * item_ctr) / (tb_n + 20.)
    user_n, user_y = S.user_n[u], S.user_y[u]
    user_ctr = (user_y + 30. * g) / (user_n + 30.)
    ue, uey = S.user_ev[u], S.user_evy[u]
    user_ev_ctr = (uey + 10. * gev) / (ue + 10.)
    un, uy = S.user_tb_n[u, tb], S.user_tb_y[u, tb]
    user_tb_ctr = (uy + 10. * user_ctr) / (un + 10.)

    en, egap, _ = EI.events(u, ts)
    xn, xgap = EI.expo(u, C, ts)
    keys = (u[:, None] * NI + C).reshape(-1)
    get = S.ui.get
    packed = np.fromiter((get(int(k), 0) for k in keys), dtype=np.int64, count=keys.size)
    # Same coding as v10 State, so small-count smoothed statistics align with prior models.
    ui_n = (packed % 1000).reshape(n, 10)
    ui_y = (packed // 1000).reshape(n, 10)
    ui_ctr = (ui_y + 2. * user_ctr[:, None]) / (ui_n + 2.)
    exposure_nc = np.maximum(xn - ui_y, 0.)
    def e(z): return np.broadcast_to(np.asarray(z)[:, None], (n, 10))
    # Missing exposure/event gaps are explicitly represented as zero; count features
    # distinguish missing from a genuine zero-hour interval.
    cols = [
        item_ctr, item_tb_ctr, recent_ctr, np.log1p(item_n), np.log1p(recent_n),
        e(user_ctr), e(user_ev_ctr), e(user_tb_ctr), e(np.log1p(user_n)),
        e(np.log1p(ue)), ui_ctr, np.log1p(ui_n), np.log1p(xn),
        np.log1p(np.nan_to_num(xgap, nan=0., posinf=0.)),
        xn / np.maximum(en[:, None], 1.), np.log1p(exposure_nc),
        e(np.log1p(en)), e(np.log1p(np.nan_to_num(egap, nan=0., posinf=0.))),
        e(np.full(n, g)), e(np.full(n, gev)),
    ]
    out = np.stack(cols, axis=2).astype(np.float32)
    np.nan_to_num(out, copy=False, nan=0., posinf=0., neginf=0.)
    return out


def make_stat_arrays(Dtr, Dev, bid, cache, fp, args, NI, NU):
    meta_path = cache / 'stats_manifest.json'
    tpath, epath = cache / 'stats_train.npy', cache / 'stats_eval.npy'
    if args.use_feature_cache and meta_path.exists() and tpath.exists() and epath.exists():
        meta = json.loads(meta_path.read_text())
        if meta.get('fingerprint') == fp and meta.get('feature_names') == STATS:
            a = np.load(tpath, mmap_mode='r')
            b = np.load(epath, mmap_mode='r')
            if a.shape == (len(bid), 10, SF) and b.shape == (len(Dev['ts']), 10, SF):
                print('Reusing verified v15 causal-statistic feature cache', flush=True)
                return a, b
        print('Outdated v15 statistic cache: rebuilding', flush=True)

    print('Constructing exact label-free event exposure index...', flush=True)
    EI = v.EventIndex([Dtr, Dev], NI)
    S = v.State(NI, NU)
    out_tr = np.lib.format.open_memmap(tpath, mode='w+', dtype='float32', shape=(len(bid), 10, SF))
    out_ev = np.lib.format.open_memmap(epath, mode='w+', dtype='float32', shape=(len(Dev['ts']), 10, SF))
    nb = int(bid.max()) + 1
    starts = np.searchsorted(bid, np.arange(nb + 1))
    t0 = time.perf_counter()
    for block in range(nb):
        a, b = int(starts[block]), int(starts[block+1])
        for i in range(a, b, args.stat_chunk):
            j = min(i + args.stat_chunk, b)
            out_tr[i:j] = compute_stat_chunk(Dtr, i, j, S, EI)
        # Crucial: labels for the entire block are added only AFTER its features.
        S.item_nr *= args.block_decay
        S.item_yr *= args.block_decay
        for i in range(a, b, 20000):
            v.update_state(S, Dtr, i, min(i + 20000, b), None)
        print(f'  statistic block {block}/{nb-1}: {b-a:,} events ({time.perf_counter()-t0:.0f}s)', flush=True)
    for i in range(0, len(Dev['ts']), args.stat_chunk):
        j = min(i + args.stat_chunk, len(Dev['ts']))
        out_ev[i:j] = compute_stat_chunk(Dev, i, j, S, EI)
    out_tr.flush(); out_ev.flush()
    meta_path.write_text(json.dumps({'fingerprint': fp, 'feature_names': STATS}, indent=2))
    return np.load(tpath, mmap_mode='r'), np.load(epath, mmap_mode='r')


def make_events(D, log, L, NI):
    E = len(D['ts'])
    X = np.empty((E, L), np.int32)
    DL = np.empty((E, L), np.float16)
    for a in range(0, E, 25_000):
        b = min(E, a + 25_000)
        xi, xt = log.ext(D['user'][a:b].astype(np.int64), D['ts'][a:b], L)
        hours = np.maximum(D['ts'][a:b, None] - xt, 0) / 3600.
        X[a:b] = np.where(xi >= 0, xi, NI)
        DL[a:b] = np.where(xi >= 0, np.log1p(hours) / 6., 0.)
    hrs = (D['ts'] % 86400) / 3600.
    ctx = np.zeros((E, 8), np.float32)
    ctx[np.arange(E), np.asarray(D['tb'], dtype=np.int64)] = 1.
    ctx[:, 4] = D['dt']
    ctx[:, 5] = np.sin(2. * np.pi * hrs / 24.)
    ctx[:, 6] = np.cos(2. * np.pi * hrs / 24.)
    ctx[:, 7] = np.log1p((X != NI).sum(1)) / 4.
    out = dict(C=D['C'].astype(np.int32), X=X, DL=DL, ctx=ctx)
    if 'Y' in D:
        Y = D['Y']
        out['tgt'] = np.where(Y.sum(1) > 0, Y.argmax(1), 10).astype(np.int64)
    return out


class Data:
    def __init__(self, ev, stat, bid):
        self.ev, self.stat, self.bid = ev, stat, np.asarray(bid, np.int64)

    def batch(self, inds, device):
        ev = self.ev
        def ten(x, dtype): return torch.as_tensor(np.asarray(x[inds], dtype=dtype), device=device)
        return (ten(ev['C'], np.int64), ten(ev['X'], np.int64),
                ten(ev['DL'], np.float32), ten(self.bid, np.int64),
                ten(ev['ctx'], np.float32), ten(self.stat, np.float32))


class LowRankCross(nn.Module):
    """Small DCN-V2-inspired bounded feature interactions."""
    def __init__(self, n, rank=24, layers=2):
        super().__init__()
        self.down = nn.ModuleList(nn.Linear(n, rank, bias=False) for _ in range(layers))
        self.up = nn.ModuleList(nn.Linear(rank, n, bias=True) for _ in range(layers))
        for up in self.up:
            nn.init.zeros_(up.weight)
            nn.init.zeros_(up.bias)

    def forward(self, x):
        x0 = x
        for down, up in zip(self.down, self.up):
            x = x + x0 * up(F.silu(down(x)))
        return x


class Net(nn.Module):
    def __init__(self, tab, NI, dim=64, heads=4, drop=.2, emb_drop=.2,
                 aux_stats=True, position=False):
        super().__init__()
        assert dim % heads == 0
        self.NI, self.d, self.H, self.emb_drop = NI, dim, heads, emb_drop
        self.aux_stats, self.position = aux_stats, position
        self.register_buffer('tab', tab)
        self.P = nn.Linear(tab.shape[-1], dim, bias=False)
        self.R = nn.Embedding(NI + 1, dim, padding_idx=NI)
        nn.init.normal_(self.R.weight, 0, .015)
        self.item_bias = nn.Embedding(NI + 1, 1, padding_idx=NI)
        nn.init.zeros_(self.item_bias.weight)
        self.position_bias = nn.Embedding(10, 1)
        nn.init.zeros_(self.position_bias.weight)
        self.time = nn.Linear(1, dim)
        self.q, self.k, self.val, self.user = (nn.Linear(dim, dim) for _ in range(4))
        self.null_k = nn.Parameter(torch.zeros(1, 1, dim))
        self.null_v = nn.Parameter(torch.zeros(1, 1, dim))
        self.recent_q, self.recent_k, self.recent_v = (nn.Linear(dim, dim) for _ in range(3))
        self.mix_gate = nn.Sequential(nn.Linear(dim * 3 + 4, dim), nn.Sigmoid())
        self.set_proj = nn.Linear(dim, dim)
        self.stat_norm = nn.LayerNorm(SF*2)
        self.cross = LowRankCross(SF*2, rank=24, layers=2)
        self.stat_proj = nn.Sequential(nn.Linear(SF*2, 48), nn.SiLU(), nn.Dropout(drop/2))
        self.wide = nn.Linear(SF*2, 1, bias=False)
        self.final = nn.Sequential(nn.Linear(dim*6 + 48 + 8 + 8, 256), nn.SiLU(),
                                   nn.Dropout(drop), nn.Linear(256, 128), nn.SiLU(),
                                   nn.Dropout(drop), nn.Linear(128, 1))
        self.no_click = nn.Sequential(nn.Linear(dim*2 + 8 + SF, 96), nn.SiLU(),
                                      nn.Dropout(drop/2), nn.Linear(96, 1))

    def vec(self, items, block):
        learned = self.R(items)
        if self.training and self.emb_drop:
            learned = F.dropout(learned, p=self.emb_drop, training=True)
        return self.P(self.tab[block[:, None], items]) + learned

    def forward(self, C, X, DL, block, ctx, stats):
        B, d, H = C.size(0), self.d, self.H
        vc, vh = self.vec(C, block), self.vec(X, block)
        mask = (X != self.NI)
        mf = mask.unsqueeze(-1).float()
        um = (vh * mf).sum(1) / mf.sum(1).clamp_min(1.)
        hrs = torch.expm1(DL * 6.)

        k = torch.cat([self.null_k.expand(B, 1, d), self.k(vh) + self.time(DL.unsqueeze(-1))], dim=1)
        vv = torch.cat([self.null_v.expand(B, 1, d), self.val(vh)], dim=1)
        m = torch.cat([torch.ones(B, 1, device=C.device, dtype=torch.bool), mask], dim=1)
        q = self.q(vc)
        dh = d // H
        a = torch.einsum('bchd,blhd->bhcl', q.reshape(B, 10, H, dh), k.reshape(B, -1, H, dh)) * dh ** -.5
        a = a.masked_fill(~m[:, None, None, :], -1e4).softmax(-1)
        pooled = torch.einsum('bhcl,blhd->bchd', a, vv.reshape(B, -1, H, dh)).reshape(B, 10, d)

        r = torch.einsum('bcd,bld->bcl', self.recent_q(vc), self.recent_k(vh)) / (d ** .5)
        r = (r - 2.5*DL[:, None, :]).masked_fill(~mask[:, None, :], -1e4)
        rw = r.softmax(-1) * mask[:, None, :].float()
        rw = rw / rw.sum(-1, keepdim=True).clamp_min(1e-6)
        recent = torch.bmm(rw, self.recent_v(vh))
        uvec = self.user(um)

        matches = (C[:, :, None] == X[:, None, :]) & mask[:, None, :]
        cnt = matches.sum(2).float()
        decay = (matches.float() * torch.exp(-hrs / 24.)[:, None, :]).sum(-1)
        rep = torch.stack([(cnt > 0).float(), torch.log1p(cnt), decay], -1)
        cos = F.cosine_similarity(vc, um[:, None, :], dim=-1).unsqueeze(-1)
        gate = self.mix_gate(torch.cat([q, pooled, recent, rep, cos], -1))
        combined = gate*pooled + (1-gate)*recent

        others = (vc.sum(1, keepdim=True) - vc) / 9.
        set_context = self.set_proj(others)
        csim = F.cosine_similarity(vc, others, dim=-1).unsqueeze(-1)
        cos_recent = F.cosine_similarity(vc, recent, dim=-1).unsqueeze(-1)
        minage = torch.where(matches, hrs[:, None, :], torch.full_like(hrs[:, None, :], 1e6)).amin(-1)
        since = torch.where(cnt > 0, torch.log1p(minage)/6., torch.zeros_like(minage)).unsqueeze(-1)
        frac = (cnt / mask.sum(1).clamp_min(1).float()[:, None]).unsqueeze(-1)
        sims = F.normalize(vc, dim=-1) @ F.normalize(vc, dim=-1).transpose(1, 2)
        sims = sims.masked_fill(torch.eye(10, device=C.device, dtype=torch.bool)[None], -1.).amax(2, keepdim=True)
        # Eight scalar features: 3 repeat features + 5 interest/candidate affinities.
        scalars = torch.cat([rep, cos, csim, cos_recent, since, frac], -1)
        # Replace 'frac' with max candidate similarity as one channel by adding to
        # repeat context; preserve consistent eight-channel final dimension.
        scalars = scalars + torch.cat([torch.zeros_like(scalars[..., :7]), sims], dim=-1)

        centered = stats - stats.mean(1, keepdim=True)
        st = torch.cat([stats, centered], dim=-1)
        st = self.cross(self.stat_norm(st)) if self.aux_stats else torch.zeros_like(st)
        sx = self.stat_proj(st)
        h = torch.cat([q, combined, q*combined, uvec[:, None, :]*q,
                       recent, set_context, sx, scalars, ctx[:, None, :].expand(-1, 10, -1)], dim=-1)
        logits = self.final(h).squeeze(-1) + self.item_bias(C).squeeze(-1)
        logits = logits + (self.wide(st).squeeze(-1) if self.aux_stats else 0.)
        if self.position:
            logits = logits + self.position_bias(torch.arange(10, device=C.device))[None, :, 0]
        no = self.no_click(torch.cat([uvec, vc.mean(1), ctx, stats.mean(1)], dim=-1))
        return torch.cat([logits, no], -1)


def rank_loss(logits, target, rng_generator=None):
    """Pairwise clicked-row versus sampled non-clicked-row global ranking loss.
    Cross-event sampling better reflects the competition's global row-level AUC.
    """
    p = logits.softmax(-1)[:, :10].clamp(1e-6, 1-1e-6)
    lp = torch.logit(p)
    labels = torch.arange(10, device=target.device)[None, :] == target[:, None]
    positives = lp[labels]
    negatives = lp[~labels]
    if positives.numel() < 2 or negatives.numel() < 2:
        return logits.new_zeros(())
    neg_idx = torch.randint(negatives.numel(), (positives.numel(), 3), device=target.device)
    return F.softplus(negatives[neg_idx] - positives[:, None]).mean()


def logit(p):
    p = np.clip(np.asarray(p), 1e-7, 1-1e-7)
    return np.log(p/(1-p))


@torch.no_grad()
def predict(model, data, ids, device, bs=2048):
    model.eval()
    arr = np.empty((len(ids), 10), np.float32)
    for a in range(0, len(ids), bs):
        b = min(len(ids), a+bs)
        raw = model(*data.batch(ids[a:b], device))
        arr[a:b] = raw.softmax(-1)[:, :10].cpu().numpy()
    return logit(arr.reshape(-1)).astype(np.float32)


def fit(data, tab, NI, train_idx, args, seed, device, val_data=None, val_idx=None,
        test_data=None, save_snapshots=None):
    set_seed(seed)
    rng = np.random.default_rng(seed)
    net = Net(tab, NI, dim=args.dim, drop=args.drop, emb_drop=args.emb_drop,
              aux_stats=not args.no_stats, position=args.position_bias).to(device)
    rest = [p for n,p in net.named_parameters() if n != 'R.weight']
    opt = torch.optim.AdamW([{'params':rest, 'weight_decay':1e-5},
                             {'params':[net.R.weight], 'weight_decay':args.emb_wd}], lr=args.lr)
    nstep = (len(train_idx) + args.batch-1)//args.batch
    snapshots = {}
    ep0 = time.perf_counter()
    for ep in range(args.epochs):
        for group in opt.param_groups:
            group['lr'] = args.lr * (.72**ep)
        order = rng.permutation(train_idx)
        running = 0.; nseen = 0
        for st, start in enumerate(range(0,len(order),args.batch)):
            ix = np.sort(order[start:start+args.batch])
            C,X,DL,b,ctx,stats = data.batch(ix,device)
            if args.hist_drop:
                X = torch.where(torch.rand(X.shape, device=device) < args.hist_drop,
                                torch.full_like(X, NI), X)
            net.train()
            scores = net(C,X,DL,b,ctx,stats)
            target = torch.as_tensor(data.ev['tgt'][ix], device=device)
            loss_ce = F.cross_entropy(scores, target)
            loss = loss_ce
            if args.aux_bce:
                click_labels = (torch.arange(10,device=device)[None,:] == target[:,None]).float()
                click_p = scores.softmax(-1)[:,:10].clamp(1e-6,1-1e-6)
                loss = loss + args.aux_bce * F.binary_cross_entropy(click_p,click_labels)
            if args.pairwise:
                loss = loss + args.pairwise * rank_loss(scores,target)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.)
            opt.step()
            running += loss.item()*len(ix); nseen += len(ix)
            # Epoch and half-epoch checkpoints: selection happens on a separate
            # chronological first-event subset; do not use the confirmation half.
            is_half = st + 1 == max(1, nstep//2)
            is_end = st + 1 == nstep
            if is_half or is_end:
                mark = ep + (.5 if is_half and not is_end else 1.)
                msg = f'  snapshot {mark:.1f} epochs train-loss={running/nseen:.5f}'
                if val_data is not None:
                    pred = predict(net,val_data,val_idx,device,args.predict_batch)
                    snapshots[mark] = pred
                    msg += f' validation AUC={roc_auc_score(args.y_val, pred):.6f}'
                elif test_data is not None and (save_snapshots is None or mark in save_snapshots):
                    ixev = np.arange(len(test_data.ev['C']))
                    snapshots[mark] = predict(net,test_data,ixev,device,args.predict_batch)
                print(msg + f' elapsed={time.perf_counter()-ep0:.0f}s',flush=True)
    return snapshots


def first_user_rows(Dtr, v0, v1):
    # np.unique(return_index=True) returns indexes in user-ID order!
    # Sort them to get a genuine time-ordered validation split.
    _, first = np.unique(Dtr['user'][v0:v1],return_index=True)
    first = np.sort(first)
    rows = (first[:,None]*10 + np.arange(10)[None,:]).reshape(-1)
    cut = max(1,min(len(first)-1,round(.60*len(first))))
    sel = (first[:cut,None]*10+np.arange(10)).reshape(-1)
    conf = (first[cut:,None]*10+np.arange(10)).reshape(-1)
    return rows,sel,conf


def best_snapshots(snaps,y,selection):
    # Consider only later snapshots, limit candidates and select by the official AUC.
    marks = sorted(k for k in snaps if k >= 1.0)
    options=[]
    for k in marks:
        options.append(((k,),snaps[k]))
    for k in range(len(marks)-1):
        options.append(((marks[k],marks[k+1]),(snaps[marks[k]]+snaps[marks[k+1]])/2))
    if len(marks)>=3:
        for k in range(len(marks)-2):
            options.append((tuple(marks[k:k+3]),np.mean([snaps[m] for m in marks[k:k+3]],axis=0)))
    scored=[(roc_auc_score(y[selection],pred[selection]),keys,pred) for keys,pred in options]
    auc,keys,pred = max(scored,key=lambda x:x[0])
    return auc,keys,pred


def load_teacher(name,cache,expected_val,expected_eval):
    vp,ep = cache/'nn_val_logit.npy',cache/'nn_eval_logit.npy'
    if name=='lgb': vp,ep=cache/'val_logit.npy',cache/'eval_logit.npy'
    if not vp.exists() or not ep.exists(): return None
    va,ev = np.load(vp).reshape(-1),np.load(ep).reshape(-1)
    if len(va)!=expected_val or len(ev)!=expected_eval:
        print(f'WARNING: ignoring {name}: cache lengths do not match',flush=True)
        return None
    if not np.isfinite(va).all() or not np.isfinite(ev).all():
        print(f'WARNING: ignoring {name}: nonfinite cache',flush=True)
        return None
    return va.astype(np.float32),ev.astype(np.float32)


def blend(args,cache,rowid,y_val,sel,conf,models):
    """Greedy selection on time-earlier first events; confirm on time-later.
    Model cache ordering must be identical; lengths alone cannot prove this for
    legacy v10/v14 caches, so users must keep the same CSV and parsing settings.
    """
    scores=[]
    for name,(va,ev) in models.items():
        a,b=roc_auc_score(y_val[sel],va[sel]),roc_auc_score(y_val[conf],va[conf])
        scores.append((a,name))
        print(f'  {name}: first-event selection={a:.6f}; confirmation={b:.6f}',flush=True)
    scores.sort(reverse=True)
    selected = scores[0][1]
    weights={name:float(name==selected) for name in models}
    mode='logit'
    select_best=scores[0][0]

    def predict_mix(weights,mode,index,which=0):
        out=np.zeros(len(index),dtype=np.float64)
        for k,w in weights.items():
            if w:
                z=models[k][which][index]
                out += w*(expit(z) if mode=='probability' else z)
        return out

    # Greedy forward selection, coarse weight grid, avoids exhaustive 4D fitting
    # to the public leaderboard or repeated confirmation tuning.
    available=[name for name in models if name!=selected]
    for _ in range(min(3,len(available))):
        champion=(select_best, weights, mode, None)
        for challenger in available:
            for alpha in (.10,.20,.30,.40,.50):
                w={k:(1-alpha)*weights.get(k,0.) for k in models}
                w[challenger]+=alpha
                for md in ('logit','probability'):
                    auc=roc_auc_score(y_val[sel],predict_mix(w,md,sel))
                    if auc>champion[0]+args.selection_min_gain:
                        champion=(auc,w,md,challenger)
        if champion[3] is None: break
        select_best,weights,mode,added=champion
        available.remove(added)

    confirm_score=roc_auc_score(y_val[conf],predict_mix(weights,mode,conf))
    single_name=scores[0][1]
    single_conf=roc_auc_score(y_val[conf],models[single_name][0][conf])
    print(f'Selected ensemble on chronological first-events: {mode}, {weights}',flush=True)
    print(f'Selection AUC={select_best:.6f}; confirmation AUC={confirm_score:.6f}',flush=True)
    print(f'Best selection standalone {single_name} confirmation={single_conf:.6f}',flush=True)
    # Only one binary guardrail check is made on the confirmation set.  The
    # score used to pick model weights always comes from the selection set.
    if confirm_score < single_conf + args.confirm_min_gain and any(w<.999 for w in weights.values()):
        print('Confirmation guardrail: reverting to selection-best standalone',flush=True)
        weights={k:float(k==single_name) for k in models}
        mode='logit'
    z=predict_mix(weights,mode,np.arange(len(rowid)),which=1)
    pred=expit(z) if mode=='logit' else z
    if len(pred)!=529390:
        print(f'NOTE: evaluation row count is {len(pred):,} (competition full size: 529,390)',flush=True)
    if not np.isfinite(pred).all() or np.any(pred<0) or np.any(pred>1):
        raise ValueError('Submission contains invalid probabilities')
    submission=pd.DataFrame({'rowid':rowid,'predicted_probability':pred})
    if submission.rowid.duplicated().any():
        raise ValueError('Duplicated rowid in evaluation data')
    submission.to_csv(args.out,index=False,float_format='%.9f')
    print(f'SAVED {args.out} ({len(submission):,} rows)',flush=True)
    (cache/'blend.json').write_text(json.dumps({'mode':mode,'weights':weights,'selection_auc':select_best,
                              'confirmation_auc':confirm_score},indent=2))


def self_test():
    set_seed(42)
    dev='cpu'; ni=70
    tab=torch.randn((4,ni+1,64))*.02
    tab[:,ni]=0
    m=Net(tab,ni,dim=64,drop=.1,emb_drop=.2)
    B=8
    C=torch.randint(0,ni,(B,10))
    X=torch.randint(0,ni,(B,64))
    X[:,0]=ni
    DL=torch.rand(B,64)
    block=torch.randint(0,4,(B,))
    ctx=torch.randn(B,8)
    stats=torch.rand(B,10,SF)
    target=torch.tensor([10,0,1,3,5,10,8,2])
    p=m(C,X,DL,block,ctx,stats)
    assert p.shape==(B,11)
    loss=F.cross_entropy(p,target)+.08*rank_loss(p,target)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(torch.isfinite(t.grad).all() for t in m.parameters() if t.grad is not None)
    print('SELF-TEST PASS: shapes, softmax loss, global-AUC surrogate, gradients')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--train',default='train.csv')
    p.add_argument('--evaluation',default='evaluation.csv')
    p.add_argument('--out',default='submission_nn_v15.csv')
    p.add_argument('--cache-dir',default='huawei_cache_v15')
    p.add_argument('--v14-cache',default='huawei_cache_v14')
    p.add_argument('--teacher-cache',default='huawei_cache_v10')
    p.add_argument('--epochs',type=int,default=3)
    p.add_argument('--seeds',type=int,default=3)
    p.add_argument('--batch',type=int,default=1024)
    p.add_argument('--predict-batch',type=int,default=2048)
    p.add_argument('--dim',type=int,default=64)
    p.add_argument('--lr',type=float,default=.002)
    p.add_argument('--drop',type=float,default=.20)
    p.add_argument('--emb-drop',type=float,default=.20)
    p.add_argument('--hist-drop',type=float,default=.08)
    p.add_argument('--emb-wd',type=float,default=1e-5)
    p.add_argument('--pairwise',type=float,default=.08)
    p.add_argument('--aux-bce',type=float,default=.10)
    p.add_argument('--threads',type=int,default=min(8,os.cpu_count() or 8))
    p.add_argument('--device',choices=('auto','cpu','cuda'),default='auto')
    p.add_argument('--ext',type=int,default=64)
    p.add_argument('--window',type=int,default=20)
    p.add_argument('--min-count',type=int,default=2)
    p.add_argument('--block-hours',type=int,default=24)
    p.add_argument('--block-decay',type=float,default=.6)
    p.add_argument('--stat-chunk',type=int,default=2000)
    p.add_argument('--no-stats',action='store_true')
    p.add_argument('--position-bias',action='store_true',help='Experimental; test before submitting')
    p.add_argument('--selection-min-gain',type=float,default=.00005)
    p.add_argument('--confirm-min-gain',type=float,default=0.)
    p.add_argument('--blend-only',action='store_true')
    p.add_argument('--use-feature-cache',action='store_true')
    p.add_argument('--self-test',action='store_true')
    args=p.parse_args()
    if args.self_test:
        self_test(); return
    if args.dim%4: raise ValueError('--dim must be divisible by 4')
    torch.set_num_threads(args.threads)
    device=torch.device('cuda' if args.device=='auto' and torch.cuda.is_available() else
                        'cpu' if args.device=='auto' else args.device)
    print('Training device:',device,flush=True)
    cache=Path(args.cache_dir)
    cache.mkdir(parents=True,exist_ok=True)
    uc,ic=v.Coder(),v.Coder()
    print('Parsing train/evaluation CSVs...',flush=True)
    Dtr=v.parse_csv(args.train,True,uc,ic,200_000)
    Dev=v.parse_csv(args.evaluation,False,uc,ic,200_000)
    NI,NU=len(ic.d),len(uc.d)
    blk=args.block_hours*3600
    t0=int(Dtr['ts'].min())//blk*blk
    bid=((Dtr['ts']-t0)//blk).astype(np.int64)
    nb=int(bid.max())+1
    v0=int(np.searchsorted(bid,nb-1))
    v1=len(bid)
    yval=Dtr['Y'][v0:v1].reshape(-1)
    rows,sel,conf=first_user_rows(Dtr,v0,v1)
    rowid=Dev['rowid'].reshape(-1).astype(str)
    fp=finger(Dtr,Dev,args.block_hours,args.ext)
    print(f'Events train={len(Dtr["ts"]):,}, eval={len(Dev["ts"]):,}, '
          f'validation={v1-v0:,}, first-event users={len(rows)//10:,}',flush=True)
    args.y_val=yval

    if args.blend_only:
        v15=load_teacher('v15',cache,len(yval),len(rowid))
        if v15 is None: raise SystemExit('No saved v15 logits in --cache-dir')
    else:
        print('Reconstructing causal histories...',flush=True)
        click_log=v.ClickLog([Dtr,Dev],NU,NI)
        stat_tr,stat_ev=make_stat_arrays(Dtr,Dev,bid,cache,fp,args,NI,NU)
        print('Building causal aligned 64-dimensional item embeddings...',flush=True)
        tabpath=cache/'svd_tabs.npy'; tabmeta=cache/'svd_manifest.json'
        cached_tab=False
        if args.use_feature_cache and tabpath.exists() and tabmeta.exists():
            old=json.loads(tabmeta.read_text())
            if old.get('fingerprint')==fp and old.get('window')==args.window and old.get('min_count')==args.min_count:
                tab=np.load(tabpath)
                cached_tab=tab.shape==(nb+1,NI+1,64)
        if not cached_tab:
            ref=v.build_tables(click_log,NI,t0+nb*blk,args.window,args.min_count,seed=nb)
            tab=np.zeros((nb+1,NI+1,64),dtype=np.float32)
            tab[nb,:NI]=ref['E'][64]*8.
            for b in range(nb):
                T=v.build_tables(click_log,NI,t0+b*blk,args.window,args.min_count,seed=b)
                v.align_tables(T,ref)
                tab[b,:NI]=T['E'][64]*8.
                print(f'  embeddings block {b}/{nb-1}',flush=True)
            np.save(tabpath,tab)
            tabmeta.write_text(json.dumps({'fingerprint':fp,'window':args.window,
                                           'min_count':args.min_count}))
        tab=torch.from_numpy(np.asarray(tab))
        print('Building neural event tensors...',flush=True)
        tr=Data(make_events(Dtr,click_log,args.ext,NI),stat_tr,bid)
        ev=Data(make_events(Dev,click_log,args.ext,NI),stat_ev,np.full(len(Dev['ts']),nb))
        train_idx=np.arange(v0); val_idx=np.arange(v0,v1)
        val_pred=[]; eval_pred=[]
        for seed in range(args.seeds):
            print(f'NETWORK {seed+1}/{args.seeds}: chronological validation...',flush=True)
            snapshots=fit(tr,tab,NI,train_idx,args,seed,device,val_data=tr,val_idx=val_idx)
            auc,marks,pred=best_snapshots(snapshots,yval,sel)
            print(f'  selected snapshots {marks}: selection AUC={auc:.6f}; '
                  f'confirmation AUC={roc_auc_score(yval[conf],pred[conf]):.6f}',flush=True)
            val_pred.append(pred)
            # Refit only after choosing snapshot windows on the earlier
            # first-event validation subset; use all labels for final evaluation.
            print(f'  refit model {seed+1} on all {len(bid):,} labelled events...',flush=True)
            eval_snap=fit(tr,tab,NI,np.arange(len(bid)),args,seed+1000,device,
                          test_data=ev,save_snapshots=set(marks))
            eval_pred.append(np.mean([eval_snap[k] for k in marks],axis=0))
            cv=np.mean(val_pred,axis=0)
            ce=np.mean(eval_pred,axis=0)
            np.save(cache/'nn_val_logit.npy',cv)
            np.save(cache/'nn_eval_logit.npy',ce)
            print(f'  ensemble {len(val_pred)} first-event selection AUC={roc_auc_score(yval[sel],cv[sel]):.6f}; '
                  f'confirmation={roc_auc_score(yval[conf],cv[conf]):.6f}; '
                  f'all-events={roc_auc_score(yval,cv):.6f}',flush=True)
        (cache/'prediction_manifest.json').write_text(json.dumps({'fingerprint':fp,'validation_n':len(yval),
                                                      'evaluation_n':len(rowid),'seeds':args.seeds},indent=2))
        v15=(np.mean(val_pred,axis=0),np.mean(eval_pred,axis=0))
        del tr,ev,stat_tr,stat_ev,Dtr,Dev
        gc.collect()
    models={'v15':v15}
    for name,path in [('v14',Path(args.v14_cache)),('v13',Path(args.teacher_cache))]:
        if str(path.resolve())==str(cache.resolve()): continue
        x=load_teacher(name,path,len(yval),len(rowid))
        if x is not None: models[name]=x
    lgb=load_teacher('lgb',Path(args.teacher_cache),len(yval),len(rowid))
    if lgb is not None: models['lgb']=lgb
    print('Models available to blend:',list(models),flush=True)
    blend(args,cache,rowid,yval,sel,conf,models)


if __name__=='__main__':
    main()
