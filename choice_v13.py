#!/usr/bin/env python3
"""v13 experiment: a learned choice model (softmax over the 10 candidates + "no click"), blended with v11.

    pip install torch            (CPU build is fine)
    python choice_v13.py --train train.csv --evaluation evaluation.csv --cache-dir huawei_cache_v11

WHAT IT IS
  The diagnosis showed the remaining AUC is mostly in "which of the 10 items" for items new to the user.  v11 gets
  taste from co-click PPMI embeddings (never trained on the labels) + a linear conditional logit.  Here the item
  vectors are LEARNED from the choices themselves:
      user vector  u = MLP( mean of input-embeddings of the user's last L clicks  +  user-id embedding )
      item score   s_j = <u, out[c_j]> + bias[c_j] + a * log1p(times the user clicked c_j before)
      no-click     s_0 = w . [u, user feats] + no-click bias of the user
      loss         cross-entropy of the observed choice over the 11 options
  Histories come from the same click log as v11 (every click strictly before the event).

HONEST TEST
  Trained on events strictly before the v11 validation split (day 6), scores the day-6 window, and reports the AUC on
  the first event per user, alone and blended with the cached v11 validation predictions (val_pred.npy).  No
  LightGBM is retrained.  Saves val_choice_logp.npy for later stacking.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError as exc:
    raise SystemExit('pip install torch') from exc

sys.path.insert(0, str(Path(__file__).resolve().parent))
from huawei_v12 import Coder, ClickLog, parse_csv, log   # noqa: E402  (same parsing / click log as v11)


class Choice(nn.Module):
    def __init__(self, NI, NU, d, nfeat):
        super().__init__()
        self.NI = NI
        self.inp = nn.Embedding(NI + 1, d, padding_idx=NI)
        self.uid = nn.Embedding(NU, d)
        self.out = nn.Embedding(NI, d)
        self.bias = nn.Embedding(NI, 1)
        self.u0 = nn.Embedding(NU, 1)
        self.mlp = nn.Sequential(nn.Linear(d + nfeat, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.w0 = nn.Linear(d + nfeat, 1)
        self.rep = nn.Linear(2, 1)
        for e in (self.inp, self.out):
            nn.init.normal_(e.weight, std=0.05)
        for e in (self.uid, self.bias, self.u0):
            nn.init.zeros_(e.weight)
        with torch.no_grad():
            self.inp.weight[NI].zero_()

    def forward(self, H, U, C, R, Fu, hdrop=0.0):
        m = (H != self.NI).float()
        if self.training and hdrop > 0:
            m = m * (torch.rand_like(m) > hdrop).float()
        n = m.sum(1, keepdim=True).clamp(min=1.0)
        h = (self.inp(H) * m.unsqueeze(2)).sum(1) / n + self.uid(U)
        z = torch.cat([h, Fu], 1)
        u = self.mlp(z)
        s = (self.out(C) * u.unsqueeze(1)).sum(2) + self.bias(C).squeeze(2) + self.rep(R).squeeze(2)
        s0 = self.w0(z).squeeze(1) + self.u0(U).squeeze(1)
        return torch.cat([s, s0.unsqueeze(1)], 1)          # (B, 11), column 10 = no click


def build_inputs(lg, D, idx, L, NI):
    H, HT = lg.ext(D['user'][idx].astype(np.int64), D['ts'][idx].astype(np.int64), L)
    C = D['C'][idx].astype(np.int64)
    valid = H >= 0
    R = np.zeros((len(idx), 10, 2), np.float32)
    dth = np.maximum(D['ts'][idx][:, None] - HT, 0) / 3600.0
    for a in range(0, len(idx), 50_000):
        b = a + 50_000
        mt = (C[a:b, :, None] == H[a:b, None, :]) & valid[a:b, None, :]
        R[a:b, :, 0] = np.log1p(mt.sum(2))
        R[a:b, :, 1] = (mt * np.exp(-dth[a:b] / 24.0)[:, None, :]).sum(2)
    n = valid.sum(1)
    last = np.where(n > 0, (D['ts'][idx] - HT[:, -1]) / 86400.0, 30.0)
    Fu = np.stack([np.log1p(n), np.log1p(np.clip(last, 0, 30))], 1).astype(np.float32)
    H = np.where(valid, H, NI).astype(np.int64)
    return H, C, R, Fu


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--train', default='train.csv')
    p.add_argument('--evaluation', default='evaluation.csv')
    p.add_argument('--cache-dir', default='huawei_cache_v11')
    p.add_argument('--hist', type=int, default=50, help='clicks of the click log used as the user set')
    p.add_argument('--dim', type=int, default=64)
    p.add_argument('--epochs', type=int, default=4)
    p.add_argument('--batch', type=int, default=1024)
    p.add_argument('--lr', type=float, default=2e-3)
    p.add_argument('--wd', type=float, default=1e-5, help='L2 on the embeddings used in a batch')
    p.add_argument('--hdrop', type=float, default=0.2, help='history-item dropout during training')
    p.add_argument('--seeds', type=int, default=2)
    p.add_argument('--threads', type=int, default=os.cpu_count() or 4)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    cache = Path(a.cache_dir)

    uc, ic = Coder(), Coder()
    log('Parsing ...')
    Dtr = parse_csv(a.train, True, uc, ic, 500_000)
    Dev = parse_csv(a.evaluation, False, uc, ic, 500_000)
    NI, NU = len(ic.d), len(uc.d)
    off = float(np.mean(Dtr['ts'] % 60 != 0))
    if off > 0:
        log(f'WARNING: {off:.1%} of event timestamps are not whole minutes; the click log rounds to the minute, so an '
            f'event\'s own click can appear in its history (leak). Check repeat-click rates before trusting results.')
    lg = ClickLog(Dtr, Dev, NU, NI)
    tev = np.load(cache / 'val_tev.npy')
    first = np.isin(tev, np.load(cache / 'val_first.npy'))
    t_val = int(Dtr['ts'][tev].min()) // 86400 * 86400
    tr = np.flatnonzero(Dtr['ts'] < t_val)
    assert (Dtr['ts'][tev] >= t_val).all()
    log(f'train events {len(tr):,} (before {t_val}) | day-6 window {len(tev):,} | users {NU:,} items {NI:,}')

    Htr, Ctr, Rtr, Ftr = build_inputs(lg, Dtr, tr, a.hist, NI)
    Y = Dtr['Y'][tr]
    T = np.where(Y.max(1) > 0, Y.argmax(1), 10).astype(np.int64)
    Utr = Dtr['user'][tr].astype(np.int64)
    Hv, Cv, Rv, Fv = build_inputs(lg, Dtr, tev, a.hist, NI)
    Uv = Dtr['user'][tev].astype(np.int64)
    yv = Dtr['Y'][tev].astype(np.float64)
    fmu, fsd = Ftr.mean(0), Ftr.std(0) + 1e-6
    Ftr, Fv = (Ftr - fmu) / fsd, (Fv - fmu) / fsd
    tt = lambda x: torch.from_numpy(np.ascontiguousarray(x))

    logp = np.zeros((len(tev), 11))
    for seed in range(a.seeds):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        m = Choice(NI, NU, a.dim, Ftr.shape[1])
        opt = torch.optim.Adam(m.parameters(), lr=a.lr)
        steps = a.epochs * ((len(tr) + a.batch - 1) // a.batch)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.1)
        t0 = time.perf_counter()
        for ep in range(a.epochs):
            m.train()
            perm = rng.permutation(len(tr))
            tot = 0.0
            for i in range(0, len(perm), a.batch):
                b = perm[i:i + a.batch]
                H, U, C = tt(Htr[b]), tt(Utr[b]), tt(Ctr[b])
                s = m(H, U, C, tt(Rtr[b]), tt(Ftr[b]), a.hdrop)
                loss = F.cross_entropy(s, tt(T[b]))
                reg = a.wd * (m.out(C).pow(2).sum() + m.uid(U).pow(2).sum() + m.inp(H).pow(2).sum() / a.hist) / len(b)
                opt.zero_grad()
                (loss + reg).backward()
                opt.step()
                sched.step()
                tot += float(loss.detach()) * len(b)
            m.eval()
            with torch.no_grad():
                sv = torch.cat([m(tt(Hv[i:i + 8192]), tt(Uv[i:i + 8192]), tt(Cv[i:i + 8192]), tt(Rv[i:i + 8192]),
                                  tt(Fv[i:i + 8192])) for i in range(0, len(tev), 8192)]).numpy().astype(np.float64)
            lp = sv - np.logaddexp.reduce(sv, axis=1, keepdims=True)
            auc = roc_auc_score(yv[first].ravel(), lp[first, :10].ravel())
            log(f'seed {seed} epoch {ep + 1}/{a.epochs}: train NLL {tot / len(tr):.4f} | day-6 first-event AUC {auc:.5f} '
                f'({time.perf_counter() - t0:.0f}s)')
        logp += lp / a.seeds
    np.save(cache / 'val_choice_logp.npy', logp.astype(np.float32))

    # ---- compare / blend with the cached v11 predictions
    Yf = yv[first]
    cl = logp[first, :10]
    print(f'\nchoice model alone (first events)              AUC {roc_auc_score(Yf.ravel(), cl.ravel()):.5f}')
    pred = np.load(cache / 'val_pred.npy').astype(np.float64).reshape(-1, 10)
    if len(pred) == len(tev):
        z = np.log(np.clip(pred, 1e-7, 1 - 1e-7) / np.clip(1 - pred, 1e-7, 1))[first]
        base = roc_auc_score(Yf.ravel(), z.ravel())
        best = (0.0, base)
        for w in np.arange(0.1, 2.01, 0.1):
            s = roc_auc_score(Yf.ravel(), (z + w * cl).ravel())
            if s > best[1]:
                best = (float(w), s)
        print(f'v11 alone                                      AUC {base:.5f}')
        print(f'v11 logit + {best[0]:.1f} x choice log-prob             AUC {best[1]:.5f}  (gain {best[1] - base:+.5f})')
        ck = Yf.max(1) > 0
        for nm, S in (('v11', z), ('choice', cl)):
            rk = (-S[ck]).argsort(1).argsort(1)[np.arange(ck.sum()), Yf[ck].argmax(1)] + 1
            print(f'   {nm:7s} top-1 {np.mean(rk == 1):.3f} | mean rank {rk.mean():.2f}')
        print('note: the blend weight is chosen on the same rows, so read gains under ~0.001 as noise')


if __name__ == '__main__':
    main()
