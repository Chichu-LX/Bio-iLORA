# Strong baselines

The active internal DTI reference is:

```text
offline_embeddings/oof_multifp_esm_lgbm.py
  -> source_oof_svd_lgbm.py (fixed KIBA/Davis source patches)
```

OOF reference construction prevents each training pair from supplying its own
target-neighbor label feature. Frozen-embedding scaling and PCA are fitted on
unique training entities only; validation entities are transform-only.

The default commands run one predeclared model configuration and fixed patch
weight. Validation-set model/blend sweeps require an explicit research flag and
are tuning-only. Older full-train and multi-configuration runners are archived
under `old_code/experiments/strong_baseline_tuning/`.

Embedding NPZ readers accept object-dtype IDs only for trusted, locally
generated legacy caches. Untrusted NPZ/pickle inputs must not be loaded.
