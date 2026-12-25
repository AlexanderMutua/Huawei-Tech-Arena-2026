#!/usr/bin/env python3
"""Huawei Tech Arena 2026 - v14 dual-attention ensemble, causal validation and optional v13 teacher.

Keeps v12 architecture as baseline with optional item bias and robust first-event
blend selection. Uses huawei_v10.py feature/embedding machinery.

  1) python huawei_v10.py --train train.csv --evaluation evaluation.csv --use-cache     (re-fits LightGBM from the saved
        features and now also saves val_logit.npy / eval_logit.npy in huawei_cache_v10)
  2) python huawei_nn_v10.py --train train.csv --evaluation evaluation.csv               (needs: pip install torch)

WHY A NETWORK: in your logs the taste model (cl_p) carries almost all of the signal, and it is built from FROZEN
SVD item vectors and hand-made user vectors.  The network learns instead:
  * item vectors = frozen causal SVD vector (per UTC-day block, axes aligned - exactly as in v10) projected by a learned
    layer + a FREE learned vector per item (so it can correct what the click-sequence SVD got wrong, using the 6.9M
    labelled impressions),
  * candidate-aware multi-head attention over the user's whole click log (up to 64 clicks, with time-since-click
    encodings) - a user with several interests is matched to the right one,
  * a mean-taste branch, repeat/recency features and a 'no click' slot (softmax over the 10 candidates + no click,
    like the data are generated).
Its logits are blended with LightGBM's; the weight is picked on the first half of the validation day and CONFIRMED on the
second half - if the blend does not help, the script keeps LightGBM only.
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F_
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    import huawei_v10 as v
except ImportError as exc:
    raise SystemExit('huawei_v10.py must be in the same folder as this script.') from exc


# --------------------------------------------------------------------------- data
def make_events(D, log, L, NI):
    E = len(D['ts'])
    XI = np.empty((E, L), np.int32)
    DL = np.empty((E, L), np.float16)
    for a in range(0, E, 50_000):
        b = min(a + 50_000, E)
        xi, xt = log.ext(D['user'][a:b].astype(np.int64), D['ts'][a:b], L)
        d = np.log1p(np.maximum(D['ts'][a:b, None] - xt, 0) / 3600.0) / 6.0
        XI[a:b] = np.where(xi >= 0, xi, NI)
        DL[a:b] = np.where(xi >= 0, d, 0.0)
    hrs = (D['ts'] % 86400) / 3600.0
    ctx = np.zeros((E, 8), np.float32)
    ctx[np.arange(E), D['tb'].astype(np.int64)] = 1.0
    ctx[:, 4] = D['dt']
    ctx[:, 5] = np.sin(2 * np.pi * hrs / 24)
    ctx[:, 6] = np.cos(2 * np.pi * hrs / 24)
    ctx[:, 7] = np.log1p((XI != NI).sum(1)) / 4.0
    out = dict(C=D['C'].astype(np.int32), XI=XI, DL=DL, ctx=ctx)
    if 'Y' in D:
        Y = D['Y']
        out['tgt'] = np.where(Y.sum(1) > 0, Y.argmax(1), 10).astype(np.int64)
    return out


class Data:
    def __init__(self, ev, blk):
        self.ev, self.blk = ev, blk.astype(np.int64)

    def batch(self, idx):
        e = self.ev
        t = lambda a, dt=None: torch.from_numpy(a[idx] if dt is None else a[idx].astype(dt))
        return (t(e['C'], np.int64), t(e['XI'], np.int64), t(e['DL'], np.float32),
                torch.from_numpy(self.blk[idx]), t(e['ctx']))


# --------------------------------------------------------------------------- model
class Net(nn.Module):
    def __init__(self, tab, NI, d=64, H=4, drop=0.2, emb_drop=0.25):
        super().__init__()
        self.emb_drop = emb_drop
        self.NI, self.d, self.H = NI, d, H
        self.register_buffer('tab', tab)                          # (blocks, NI+1, 64) frozen, causal, aligned
        self.P = nn.Linear(tab.shape[2], d, bias=False)
        self.R = nn.Embedding(NI + 1, d, padding_idx=NI)          # free per-item vector
        nn.init.normal_(self.R.weight, 0.0, 0.01)
        with torch.no_grad():
            self.R.weight[NI].zero_()
        self.item_bias = nn.Embedding(NI + 1, 1, padding_idx=NI)
        nn.init.zeros_(self.item_bias.weight)
        self.tl = nn.Linear(1, d)
        self.q, self.k, self.v, self.u = (nn.Linear(d, d) for _ in range(4))
        self.null_k = nn.Parameter(torch.zeros(1, 1, d))
        self.null_v = nn.Parameter(torch.zeros(1, 1, d))
        # Second history pathway explicitly emphasises recent interactions.
        self.recent_q = nn.Linear(d, d)
        self.recent_k = nn.Linear(d, d)
        self.recent_v = nn.Linear(d, d)
        self.set_proj = nn.Linear(d, d)
        self.gate = nn.Sequential(nn.Linear(3 * d + 4, d), nn.Sigmoid())
        self.mlp = nn.Sequential(nn.Linear(6 * d + 17, 256), nn.ReLU(), nn.Dropout(drop),
                                 nn.Linear(256, 128), nn.ReLU(), nn.Dropout(drop), nn.Linear(128, 1))
        self.nullmlp = nn.Sequential(nn.Linear(d + 8, 64), nn.ReLU(), nn.Linear(64, 1))

    def vec(self, items, blk):
        r = self.R(items)
        if self.training and self.emb_drop > 0:                   # drop the free (memorising) part at random
            r = r * (torch.rand(items.shape + (1,)) > self.emb_drop).float() / (1.0 - self.emb_drop)
        return self.P(self.tab[blk[:, None], items]) + r

    def forward(self, C, X, DL, blk, ctx):
        B, d, H = C.shape[0], self.d, self.H
        vc, vh = self.vec(C, blk), self.vec(X, blk)               # (B,10,d) (B,L,d)
        mask = X != self.NI
        mf = mask.unsqueeze(-1).float()
        um = (vh * mf).sum(1) / mf.sum(1).clamp(min=1.0)          # mean taste
        hrs = torch.expm1(DL * 6.0)
        k = torch.cat([self.null_k.expand(B, 1, -1), self.k(vh) + self.tl(DL.unsqueeze(-1))], 1)
        vv = torch.cat([self.null_v.expand(B, 1, -1), self.v(vh)], 1)
        m = torch.cat([torch.ones(B, 1, dtype=torch.bool), mask], 1)
        q = self.q(vc)
        dh = d // H
        att = torch.einsum('bchd,blhd->bhcl', q.view(B, 10, H, dh), k.view(B, -1, H, dh)) * dh ** -0.5
        att = att.masked_fill(~m[:, None, None, :], -1e9).softmax(-1)
        pooled = torch.einsum('bhcl,blhd->bchd', att, vv.view(B, -1, H, dh)).reshape(B, 10, d)
        uu = self.u(um)
        match = (C[:, :, None] == X[:, None, :]) & mask[:, None, :]
        cnt = match.sum(2).float()
        decay = (match.float() * torch.exp(-hrs / 24.0)[:, None, :]).sum(2)
        rep = torch.stack([(cnt > 0).float(), torch.log1p(cnt), decay], 2)
        cos = F_.cosine_similarity(vc, um[:, None, :], dim=-1).unsqueeze(-1)
        # A recency-biased attention channel, complementary to unconstrained attention.
        rquery = self.recent_q(vc)
        rkey = self.recent_k(vh)
        rs = torch.einsum('bcd,bld->bcl', rquery, rkey) * (d ** -0.5)
        # DL = log1p(hours)/6.0; use log-time penalty rather than raw hours.
        rs = rs - 2.5 * DL[:, None, :]
        rs = rs.masked_fill(~mask[:, None, :], -1e4)
        rw = torch.softmax(rs, -1) * mask[:, None, :].float()
        rw = rw / rw.sum(-1, keepdim=True).clamp_min(1e-6)
        recent = torch.bmm(rw, self.recent_v(vh))

        # Candidate-set competition and user-relative taste. No position-based
        # features: the instructions make no claim that listing position matters.
        other = (vc.sum(1, keepdim=True) - vc) / 9.0
        set_context = self.set_proj(other)
        csim = F_.cosine_similarity(vc, other, dim=-1).unsqueeze(-1)
        cos_recent = F_.cosine_similarity(vc, recent, dim=-1).unsqueeze(-1)
        # Explicit repeat recency: informative even when learned item embeddings
        # are uncertain or history size differs markedly across users.
        minage = torch.where(match, hrs[:, None, :], torch.full_like(hrs[:, None, :], 1e6)).amin(2)
        since = torch.where(cnt > 0, torch.log1p(minage)/6, torch.zeros_like(minage)).unsqueeze(-1)
        frac = (cnt / mask.sum(1).clamp_min(1).float()[:, None]).unsqueeze(-1)
        maxsim = F_.normalize(vc, dim=-1) @ F_.normalize(vc, dim=-1).transpose(1, 2)
        eye = torch.eye(10, dtype=torch.bool, device=C.device)[None]
        maxsim = maxsim.masked_fill(eye, -1.0).amax(2, keepdim=True)
        gated = self.gate(torch.cat([q, pooled, recent, rep, cos], -1))
        combined = gated * pooled + (1 - gated) * recent
        scalar = torch.cat([cos, rep, csim, cos_recent, since, frac, maxsim], -1)
        feat = torch.cat([q, combined, q * combined, uu[:, None, :] * q,
                          recent, set_context, scalar,
                          ctx[:, None, :].expand(-1, 10, -1)], -1)
        logit = self.mlp(feat).squeeze(-1) + self.item_bias(C).squeeze(-1)
        s0 = self.nullmlp(torch.cat([uu, ctx], -1))
        return torch.cat([logit, s0], 1)


def predict(model, data, idx, bs=2048):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(idx), bs):
            out.append(F_.softmax(model(*data.batch(idx[i:i + bs])), -1)[:, :10].numpy())
    return np.concatenate(out).reshape(-1)


def fit(data, tab, NI, tr_idx, args, epochs, seed, val_idx=None, dev=None):
    """Trains with history-dropout and embedding-dropout; records predictions at every half epoch."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Net(tab, NI, args.dim, drop=args.drop, emb_drop=args.emb_drop)
    emb = [model.R.weight]
    rest = [p for n, p in model.named_parameters() if n != 'R.weight']
    opt = torch.optim.Adam([dict(params=rest, weight_decay=1e-6), dict(params=emb, weight_decay=args.emb_wd)],
                           lr=args.lr)
    nsteps = (len(tr_idx) + args.batch - 1) // args.batch
    marks = {int(round(nsteps * k / 2.0)) - 1: k for k in range(1, 2 * epochs + 1)}
    snaps_val, snaps_dev = [], []
    dev_idx = np.arange(dev.ev['C'].shape[0]) if dev is not None else None
    for ep in range(epochs):
        for g in opt.param_groups:
            g['lr'] = args.lr * (0.6 ** ep)
        perm = rng.permutation(tr_idx)
        t0, tot = time.perf_counter(), 0.0
        for st, i in enumerate(range(0, len(perm), args.batch)):
            model.train()
            idx = np.sort(perm[i:i + args.batch])
            C, X, DL, bk, ctx = data.batch(idx)
            if args.hist_drop > 0:
                X = torch.where(torch.rand(X.shape) < args.hist_drop, torch.full_like(X, NI), X)
            logits = model(C, X, DL, bk, ctx)
            target = torch.from_numpy(data.ev['tgt'][idx])
            loss = F_.cross_entropy(logits, target)
            if args.aux_bce > 0:
                # Auxiliary *row-wise* objective directly matches global ROC AUC.
                yp = (torch.arange(10)[None, :] == target[:, None]).float()
                prob = logits.softmax(1)[:, :10].clamp(1e-6, 1-1e-6)
                loss = loss + args.aux_bce * F_.binary_cross_entropy(prob, yp)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(idx)
            k = marks.get(ep * nsteps + st)
            if k is not None:
                msg = f'  snapshot {k / 2:.1f} epochs  loss {tot / (st * args.batch + len(idx)):.5f}'
                if val_idx is not None:
                    pv = predict(model, data, val_idx)
                    snaps_val.append(_logit(pv))
                    msg += f' | valid AUC {roc_auc_score(args.y_val, pv):.6f}'
                if dev is not None:
                    snaps_dev.append(_logit(predict(model, dev, dev_idx)))
                print(msg + f' ({time.perf_counter() - t0:.0f}s)', flush=True)
    return snaps_val, snaps_dev


def _logit(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def best_window(snaps, y, first):
    """Best contiguous run of snapshots whose logits are averaged (chosen on the validation day)."""
    best = (-1.0, 0, 0)
    for a in range(len(snaps)):
        if a == 0: # Ignore half-epoch snapshots, which are consistently weaker.
            continue
        acc = np.zeros_like(snaps[0])
        for b in range(a, len(snaps)):
            acc = acc + snaps[b]
            auc = roc_auc_score(y[first], (acc / (b - a + 1))[first])
            if auc > best[0]:
                best = (auc, a, b)
    return best


def blend(args, cache, rowid, y_val, val_first, nn_val, nn_ev):
    """Selection/confirmation ensemble, with optional v13 teacher and LGB.

    Uses first event per user, and never tunes weights on confirmation rows.
    Cached arrays MUST refer to identical event ordering and same validation day.
    """
    from scipy.special import expit
    teacher = Path(args.teacher_cache)
    variants = {'v14': (np.asarray(nn_val).ravel(), np.asarray(nn_ev).ravel())}
    for name, vn, en in [('v13', 'nn_val_logit.npy', 'nn_eval_logit.npy'),
                         ('lgb', 'val_logit.npy', 'eval_logit.npy')]:
        if (teacher/vn).exists() and (teacher/en).exists():
            variants[name] = (np.load(teacher/vn).reshape(-1), np.load(teacher/en).reshape(-1))
        else:
            print(f'NOTE: {name} cache unavailable: excluded')
    for name,(vv,ee) in variants.items():
        if len(vv) != len(y_val) or len(ee) != len(rowid):
            raise ValueError(f'{name} cache lengths differ; check same data and timestamps')
        if not np.isfinite(vv).all() or not np.isfinite(ee).all():
            raise ValueError(f'Nonfinite {name} prediction cache')

    first = np.asarray(val_first).reshape(-1,10)
    if len(first) < 20:
        raise ValueError('Too few first-event users for blend validation')
    # Restrict every comparison to the exact same first-event-per-user population.
    # Chronological halves act as an out-of-time stability check.
    cut = len(first)//2
    fit_idx, hold_idx = first[:cut].reshape(-1), first[cut:].reshape(-1)
    for name, (vv, _) in variants.items():
        print(f'{name} first-user selection={roc_auc_score(y_val[fit_idx],vv[fit_idx]):.6f} '
              f'confirmation={roc_auc_score(y_val[hold_idx],vv[hold_idx]):.6f}')

    names = list(variants)
    def mixed(weights, ix, mode, side):
        vals = [variants[k][side] for k in names]
        out = sum(float(w) * (expit(v[ix]) if mode=='probability' else v[ix])
                  for w, v in zip(weights, vals))
        return out
    # Coarse grid for small model count, reducing overfitting in weight selection.
    import itertools
    step = 0.1
    n = len(names)
    weight_sets = []
    for tup in itertools.product(range(11), repeat=n-1):
        tail = 10-sum(tup)
        if tail >= 0:
            weight_sets.append(np.array((*tup,tail), dtype=float)/10.)
    choices=[]
    for mode in ('logit','probability'):
        for weights in weight_sets:
            score=roc_auc_score(y_val[fit_idx],mixed(weights,fit_idx,mode,0))
            choices.append((score,mode,weights))
    choices.sort(key=lambda r:r[0],reverse=True)
    chosen=choices[0]
    best_confirm=roc_auc_score(y_val[hold_idx],mixed(chosen[2],hold_idx,chosen[1],0))
    singles=[]
    for j,name in enumerate(names):
        w=np.eye(n)[j]
        singles.append((roc_auc_score(y_val[hold_idx],mixed(w,hold_idx,'logit',0)),name,w))
    base=max(singles,key=lambda x:x[0])
    # Confirmation serves as a guardrail, not as an additional tuning grid.
    if best_confirm < base[0] + args.min_blend_gain:
        print(f'Blend confirmation {best_confirm:.6f} did not exceed best standalone {base[1]} '
              f'{base[0]:.6f}; selecting standalone.')
        weights,mode=base[2],'logit'
    else:
        weights,mode=chosen[2],chosen[1]
    print('Selected mode:',mode,'weights:',dict(zip(names,np.round(weights,3))),
          'selection AUC:',round(chosen[0],6),'confirmation AUC:',round(best_confirm,6))
    # Important: fresh submission predictions must use the full matched arrays.
    full = np.arange(len(rowid))
    z=mixed(weights,full,mode,1)
    pred=expit(z) if mode=='logit' else z
    if not np.isfinite(pred).all() or (pred<0).any() or (pred>1).any():
        raise ValueError('Invalid submission probabilities')
    sub=pd.DataFrame({'rowid':rowid,'predicted_probability':pred})
    if sub.rowid.duplicated().any():
        raise ValueError('Repeated rowid')
    sub.to_csv(args.out,index=False,float_format='%.9f')
    print(f'SAVED {args.out} ({len(sub):,} rows)')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--train', default='train.csv')
    p.add_argument('--evaluation', default='evaluation.csv')
    p.add_argument('--cache-dir', default='huawei_cache_v14', help='separate output folder for v14 NN predictions')
    p.add_argument('--out', default='submission_nn_v14.csv')
    p.add_argument('--aux-bce', type=float, default=0.15, help='auxiliary row-wise logloss weight')
    p.add_argument('--teacher-cache', default='huawei_cache_v10', help='existing v13 NN logits and v10 LGB logits')
    p.add_argument('--min-blend-gain', type=float, default=0.0001)
    p.add_argument('--epochs', type=int, default=3)
    p.add_argument('--batch', type=int, default=1024)
    p.add_argument('--dim', type=int, default=64)
    p.add_argument('--lr', type=float, default=2e-3)
    p.add_argument('--emb-wd', type=float, default=1e-5)
    p.add_argument('--threads', type=int, default=min(8, os.cpu_count() or 8))
    p.add_argument('--ext', type=int, default=64)
    p.add_argument('--window', type=int, default=20)
    p.add_argument('--min-count', type=int, default=2)
    p.add_argument('--block-hours', type=int, default=24)
    p.add_argument('--seeds', type=int, default=3, help='independent networks to average')
    p.add_argument('--drop', type=float, default=0.2)
    p.add_argument('--emb-drop', type=float, default=0.25)
    p.add_argument('--hist-drop', type=float, default=0.10)
    p.add_argument('--no-refit', action='store_true', help='predict with the validation-run network (faster)')
    p.add_argument('--blend-only', action='store_true', help='skip training, blend the saved network logits')
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    if args.dim % 4 != 0:
        raise ValueError('--dim must be divisible by 4 heads')
    cache = Path(args.cache_dir)
    cache.mkdir(parents=True, exist_ok=True)

    uc, ic = v.Coder(), v.Coder()
    print('Parsing CSVs ...', flush=True)
    Dtr = v.parse_csv(args.train, True, uc, ic, 200_000)
    Dev = v.parse_csv(args.evaluation, False, uc, ic, 200_000)
    NI, NU = len(ic.d), len(uc.d)
    blk = args.block_hours * 3600
    t0 = int(Dtr['ts'].min()) // blk * blk
    bid = ((Dtr['ts'] - t0) // blk).astype(np.int64)
    nb = int(bid.max()) + 1
    val_b = nb - 1
    bstart = np.searchsorted(bid, np.arange(nb + 1))
    v0, v1 = int(bstart[val_b]), int(bstart[val_b + 1])
    y_val = Dtr['Y'][v0:v1].reshape(-1)
    _, first = np.unique(Dtr['user'][v0:v1], return_index=True)
    val_first = (first[:, None] * 10 + np.arange(10)).reshape(-1)
    rowid = Dev['rowid'].reshape(-1).astype(str)
    print(f'Events: train {len(bid):,} | eval {len(Dev["ts"]):,} | blocks {nb} | validation block {val_b}', flush=True)

    if args.blend_only:
        blend(args, cache, rowid, y_val, val_first, np.load(cache / 'nn_val_logit.npy'), np.load(cache / 'nn_eval_logit.npy'))
        return

    print('Click log and causal, axis-aligned item tables ...', flush=True)
    log = v.ClickLog([Dtr, Dev], NU, NI)
    ref = v.build_tables(log, NI, t0 + nb * blk, args.window, args.min_count, seed=nb)
    tabs = np.zeros((nb + 1, NI + 1, 64), np.float32)
    tabs[nb, :NI] = ref['E'][64] * 8.0                              # x sqrt(64): entries ~ 1
    for b in range(nb):
        T = v.build_tables(log, NI, t0 + b * blk, args.window, args.min_count, seed=b)
        v.align_tables(T, ref)
        tabs[b, :NI] = T['E'][64] * 8.0
        print(f'  table {b} ({time.strftime("%H:%M:%S")})', flush=True)
    tab = torch.from_numpy(tabs)
    del tabs

    print('Building event arrays ...', flush=True)
    dtr = Data(make_events(Dtr, log, args.ext, NI), bid)
    dev = Data(make_events(Dev, log, args.ext, NI), np.full(len(Dev['ts']), nb))
    tr_idx = np.arange(0, v0)
    val_idx = np.arange(v0, v1)
    print(f'Training on {len(tr_idx):,} events (blocks 0..{val_b - 1}), validating on {len(val_idx):,} ...', flush=True)
    args.y_val = y_val
    nv, ne = [], []
    for sd in range(args.seeds):
        print(f'--- network {sd + 1}/{args.seeds}: validation run ---', flush=True)
        sv, sdv = fit(dtr, tab, NI, tr_idx, args, args.epochs, sd, val_idx, dev)
        auc, wa, wb = best_window(sv, y_val, val_first)
        print(f'  best snapshot window {(wa + 1) / 2:.1f}..{(wb + 1) / 2:.1f} epochs: AUC {auc:.6f}', flush=True)
        nv.append(np.mean(sv[wa:wb + 1], 0))
        ev_parts = [np.mean(sdv[wa:wb + 1], 0)]
        if not args.no_refit:
            print(f'--- network {sd + 1}/{args.seeds}: refit on all {v1:,} events ---', flush=True)
            _, sd2 = fit(dtr, tab, NI, np.arange(0, v1), args, args.epochs, 100 + sd, None, dev)
            ev_parts.append(np.mean(sd2[wa:wb + 1], 0))
        ne.append(np.mean(ev_parts, 0))
        cur = np.mean(nv, 0)
        print(f'  ensemble of {sd + 1}: validation AUC {roc_auc_score(y_val, cur):.6f} '
              f'(first event/user {roc_auc_score(y_val[val_first], cur[val_first]):.6f})', flush=True)
        nn_val, nn_ev = np.mean(nv, 0), np.mean(ne, 0)
        np.save(cache / 'nn_val_logit.npy', nn_val)
        np.save(cache / 'nn_eval_logit.npy', nn_ev)
    blend(args, cache, rowid, y_val, val_first, nn_val, nn_ev)


if __name__ == '__main__':
    main()
