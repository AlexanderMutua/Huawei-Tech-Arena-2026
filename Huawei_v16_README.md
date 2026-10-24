# Huawei TechArena v16: shared-item MF and causal LightGBM

This package contains:
- `huawei_v16.py` — complete replacement training, validation, fusion, and submission pipeline.
- `huawei_v10.py` — **parsing and causal-label-state helper only**. v16 trains its own new MF and LightGBM models; you do **not** have to run v10.

Python 3.10+ recommended. Dependencies:

```powershell
& "C:\ProgramData\anaconda3\envs\qml\python.exe" -m pip install -U numpy pandas scipy scikit-learn lightgbm torch
```

Place both `.py` files beside your original `train.csv` and `evaluation.csv`.

## Main run: new approach

```powershell
& "C:\ProgramData\anaconda3\envs\qml\python.exe" "huawei_v16.py" --train "train.csv" --evaluation "evaluation.csv" --cache-dir "huawei_cache_v16" --teacher-cache "huawei_cache_v15" --out "submission_v16.csv" --mf-seeds 2 --mf-steps 1000 --mf-dim 48 --mf-hist 48 --ext 64 --threads 8
```

After features were created, you can repeat LightGBM fitting without rebuilding the expensive MF features:

```powershell
& "C:\ProgramData\anaconda3\envs\qml\python.exe" "huawei_v16.py" --train "train.csv" --evaluation "evaluation.csv" --cache-dir "huawei_cache_v16" --teacher-cache "huawei_cache_v15" --out "submission_v16_lgb_experiment2.csv" --use-cache --lgb-leaves 31 --lgb-lr 0.025 --threads 8
```

To test MF learning on its own, check the printed `mf_only` validation AUC versus `binary`, `two_stage...`, and `event_resid...`. The new MF features are also used by LightGBM.

### Faster initial smoke test

```powershell
& "C:\ProgramData\anaconda3\envs\qml\python.exe" "huawei_v16.py" --self-test
```

For an early small-scale experiment, `--mf-steps 400 --mf-seeds 1 --lgb-rounds 800` will run a smaller training experiment, but **will not be comparable** to full v16.

### What is substantively different from v15?

1. Shared item embedding instead of separate history/candidate embeddings. No per-user embedding is ever learned.
2. User's history is a bag of **all available pre-event clicks**, up to the chosen cap, not an attentional sequence.
3. Auxiliary click-log contrastive training: every click is represented by **other known clicks from that user**, whether those were earlier or later than the anchor click, provided they are earlier than the model cutoff. An anchor never appears in its own sampled context.
4. Negative items for the auxiliary click-log task are drawn from previous *displayed* candidate impressions. Uniform item-ID negative sampling is not used.
5. Independently trained MF snapshots per historical day prevent using current/future outcome labels when computing training features.
6. LightGBM uses the MF taste predictions plus causal item/user/user-item statistics, and a separate event-click/no-click LightGBM improves global row ranking.
7. The official ROC AUC is evaluated using one first-event per user and a 40/30/30 chronological early-stopping/selection/confirmation split. The last 30% is checked after selection.
8. Optionally compares v15 predictions from an **exactly compatible** `huawei_cache_v15`, if it contains `nn_val_logit.npy`, `nn_eval_logit.npy`, and `prediction_manifest.json` with a matching fingerprint. If missing, runs as standalone v16. Never paste predictions from differently ordered CSVs.

### Interpreting printed loss

The MF uses *two* losses: event cross-entropy (11 choices) and click-log contrastive cross-entropy (10 choices). Their magnitudes cannot be compared directly with the v15 neural loss. Optimising training loss toward exactly 0 is not the goal; AUC on untouched users and events is.

### Validation and safety

- CSV output must have `rowid,predicted_probability`; script checks finite numbers, uniqueness, and 0..1.
- No labels from a validation day are used in that day's MF or CTR features.
- The auxiliary click-log training can use later clicks relative to a *click anchor*, but **never** clicks after the model's feature-generation cutoff. The future context in this particular self-supervised task never enters earlier-day feature predictions.
- `--use-cache` verifies the input fingerprints and MF hyperparameters before reusing data. Changing MF settings rebuilds MF and dependent CTR matrices.
- Note: since older cached v15 prediction files may not exist, the program reports whether they were used.
- It has **not been trained on your complete competition data in this environment**. No AUC gain of +0.03 or +0.05 is guaranteed. The demo used a small synthetic dataset to confirm code execution and submission formatting, **not to measure competitive performance**.
- The original competition allows **10 submissions/day**. Validate locally first.

### Relevant public approaches studied

- FISM in RecBole: https://recbole.io/docs/user_guide/model/general/fism.html
- FISM source implementation: https://recbole.io/docs/v0.2.0/_modules/recbole/model/general_recommender/fism.html
- Item2Vec negative sampling concept: https://github.com/kryptologyst/Item2vec-Recommendation-System
- Etsy Engineering, semantic user-journey embeddings and impression negatives: https://www.etsy.com/codeascraft/modeling-user-journey-via-semantic-embeddings
- Negative sampling analysis: https://doi.org/10.1145/3522672

This code is a new implementation drawing on the approaches above, **not a copy** of any one source or a guarantee that it matches the team's private discussion implementation.
