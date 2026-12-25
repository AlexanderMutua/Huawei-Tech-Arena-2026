# Click prediction for Huawei Tech Arena 2026

A recommender system shows a user ten items. This project predicts the probability that the user clicks each one. It was built for the Huawei Ireland Tech Arena 2026 and is scored by ROC AUC.

## Approach

`pipeline/train.py` is the final pipeline. It:

1. builds a log of past clicks and a stream of recommendation events;
2. learns item and user vectors with matrix factorisation (implicit ALS) and co-click statistics;
3. fits a choice model over the ten items plus "no click";
4. trains three LightGBM models on about 190 features and averages them;
5. optionally blends in a small neural network that scores all ten items together.

The main difficulty is **time leakage**: a user's later clicks must never influence a prediction about an earlier event. Features for each training day are built only from data before that day, and validation uses each user's first event on the final day.

## Results

ROC AUC on that validation set, from the notes and output saved during the competition:

| Model | AUC |
|---|---|
| Three LightGBM models | 0.8360 |
| LightGBM blended with the neural network | 0.8363 |

These are local validation scores, not leaderboard scores. The same validation day was reused while comparing versions, so they may be slightly optimistic.

## Run it

```bash
pip install -r requirements.txt           # add requirements-neural.txt for the neural network
python scripts/make_synthetic_data.py --out data/synthetic --users 600
python pipeline/train.py --train data/synthetic/train.csv \
  --evaluation data/synthetic/evaluation.csv --out submission.csv \
  --nn 0 --seeds 1 --als-iters 2 --max-trees 60 --min-leaf 20
```

This uses made-up data in the competition's format, so you can check that the code works; the scores it prints mean nothing. The competition data is not included. With the real files, leave out the small-run options.

## Layout

| Folder | Contents |
|---|---|
| `pipeline/` | Final pipeline |
| `experiments/` | Earlier versions and their notes, kept as a record |
| `results/` | Saved validation results |
| `baseline/` | Starter solution distributed with the competition |
| `scripts/` | Synthetic data generator |
| `tests/` | End-to-end test |

The experiment scripts are kept as they were written. Some expect cached files that are not in this repository.
