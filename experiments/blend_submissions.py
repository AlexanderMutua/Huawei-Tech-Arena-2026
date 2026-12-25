#!/usr/bin/env python3
"""Rank-average several submission files (AUC only depends on the ranking, so ranks are the safe way to blend
models whose probabilities are calibrated differently).

    python blend_submissions.py --out blend.csv submission_v11.csv:0.7 submission_v10.csv:0.3

Blend weights cannot be validated locally from the submission files alone; if you blend, keep the stronger model's
weight high (0.6-0.8) and confirm on the public leaderboard before relying on it.
"""
import argparse

import numpy as np
import pandas as pd
from scipy.stats import rankdata


def main():
    p = argparse.ArgumentParser()
    p.add_argument('inputs', nargs='+', help='file.csv:weight')
    p.add_argument('--out', required=True)
    a = p.parse_args()
    base = None
    total = np.zeros(0)
    wsum = 0.0
    for spec in a.inputs:
        path, _, w = spec.rpartition(':') if ':' in spec else (spec, '', '1')
        w = float(w)
        s = pd.read_csv(path, dtype={'rowid': str})
        assert list(s.columns) == ['rowid', 'predicted_probability'], path
        if base is None:
            base = s['rowid']
            total = np.zeros(len(s))
        s = s.set_index('rowid').reindex(base)
        assert s['predicted_probability'].notna().all(), f'{path}: rowids do not match the first file'
        r = rankdata(s['predicted_probability'].to_numpy()) / len(s)
        total += w * r
        wsum += w
    pred = total / wsum
    out = pd.DataFrame({'rowid': base, 'predicted_probability': np.clip(pred, 0, 1)})
    assert not out['rowid'].duplicated().any()
    out.to_csv(a.out, index=False, float_format='%.9g')
    print(f'wrote {len(out):,} rows to {a.out}')


if __name__ == '__main__':
    main()
