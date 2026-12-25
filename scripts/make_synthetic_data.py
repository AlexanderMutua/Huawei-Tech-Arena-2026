"""Create a small synthetic dataset in the competition's CSV format."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

DAY = 86_400
START = 1_737_331_200  # 20 January 2025, 00:00 UTC


def make(out_dir, users=300, items=200, events_per_day=1.5, days=7, seed=0):
    rng = np.random.default_rng(seed)
    U, V = rng.normal(size=(users, 6)), rng.normal(size=(items, 6))
    history = {u: [] for u in range(users)}
    train, evaluation = [], []

    def event(eid, u, ts, rows, labelled):
        cand = rng.choice(items, 10, replace=False)
        score = np.append(V[cand] @ U[u], 1.0)
        p = np.exp(score - score.max())
        pick = rng.choice(11, p=p / p.sum())
        past = history[u][-20:]
        for k, item in enumerate(cand):
            row = dict(rowid=f"{eid}_{k}", event_id=f"e{eid}", user_id=f"u{u}", item_id=f"i{item}",
                       timestamp=ts, time_bucket=(ts % DAY) // 21_600,
                       day_type=int((ts // DAY + 3) % 7 >= 5),
                       history_item_ids=json.dumps([f"i{i}" for i, _ in past]),
                       history_timestamps=json.dumps([t for _, t in past]))
            if labelled:
                row["clicked"] = int(k == pick)
            rows.append(row)
        if pick < 10:
            history[u].append((cand[pick], ts))

    for u in range(users):
        for t in np.sort(rng.integers(START - 5 * DAY, START, 6)):
            history[u].append((int(rng.integers(items)), int(t)))
    n = int(users * events_per_day * days)
    times = np.sort(rng.integers(START, START + days * DAY, n))
    for eid, ts in enumerate(times):
        event(eid, int(rng.integers(users)), int(ts), train, True)
    for u in range(users):
        event(n + u, u, int(START + days * DAY + rng.integers(DAY)), evaluation, False)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(train).to_csv(out / "train.csv", index=False)
    pd.DataFrame(evaluation).to_csv(out / "evaluation.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data/synthetic")
    parser.add_argument("--users", type=int, default=300)
    make(**{"out_dir": parser.parse_args().out, "users": parser.parse_args().users})
