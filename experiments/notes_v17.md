# Huawei v17 — v10 + sparse co-click features

This experimental pipeline **retains all existing v10 engineered features** and appends six causal sparse item–item features. Unlike v16, it does not replace v10's conditional-logit taste score with a weaker MF model. It uses v10's existing validation, negative sampling and final LightGBM training.

## Install

Python packages: `numpy pandas scipy scikit-learn lightgbm`.

Put `huawei_v17.py` and `huawei_v10.py` in the same folder as `train.csv` and `evaluation.csv`.

## Run

```powershell
& "C:\ProgramData\anaconda3\envs\qml\python.exe" huawei_v17.py --train train.csv --evaluation evaluation.csv --cache-dir huawei_cache_v17 --out submission_v17.csv --threads 8
```

To test different LightGBM hyperparameters without rebuilding features:

```powershell
& "C:\ProgramData\anaconda3\envs\qml\python.exe" huawei_v17.py --train train.csv --evaluation evaluation.csv --cache-dir huawei_cache_v17 --use-cache --out submission_v17_leaves31.csv --leaves 31 --lr 0.025 --threads 8
```

Optional validated ensemble with the v15 cache:

```powershell
& "C:\ProgramData\anaconda3\envs\qml\python.exe" huawei_v17.py --train train.csv --evaluation evaluation.csv --cache-dir huawei_cache_v17 --use-cache --teacher-cache huawei_cache_v15 --out submission_v17.csv --threads 8
```

This writes `submission_v17_ensemble.csv` as well, provided `huawei_cache_v15` has `nn_val_logit.npy` and `nn_eval_logit.npy`. The arrays must have been generated on exactly the same CSVs, sorted in the same event order. Confirmation AUC is a guardrail, not a guarantee of public leaderboard improvement.

## Ablation

- Run the untouched `huawei_v10.py` on its original cache to establish the original baseline validation AUC.
- Train v17 with `--graph-topk 20` or `40` in *separate cache directories*; avoid repeated public submissions if validation does not beat the prior model.
- Inspect gain assigned to `graph_sum`, `graph_avg`, `graph_max`, `graph_has_match`, `graph_avg_dm`, and `graph_max_dm`.
- Compare first-event-per-user validation AUC, not simply global all-events AUC.

## Limitations

- Graph calculation rebuilds causal co-click associations once per day and can use substantial RAM/CPU on Windows; plan around the 16 GB machine. The sparse graph avoids a dense 50,000 × 50,000 matrix.
- The v10 pipeline contains a prefit conditional-logit feature, trained in-sample for some main model events. OOF versions would be a valuable future controlled experiment, but aren't implemented here.
- The original v10 refit uses a mixed set of sampled and un-sampled features. The new graph features use only timestamped historical clicks.
- The script is an experiment, not a proven improvement. It has been syntax-checked and its graph features unit-tested on synthetic input; full-data fitting and leaderboard AUC have not been verified.
