# Bio-iLORA architecture v3

This package contains the active community-fusion implementation used by the
reconciled manuscript. It does not run the upstream data pipeline.

## Supported variants

The active variants include the [Plan A protocol](PLAN_A.md).

| Variant | Prefix | Latent bipartite graph | Adapter |
|---|---:|---:|---|
| `v1_baseline` | no | no | none |
| `v2_prefix_frozen` | yes | no | none |
| `v3_latent_ilora` | yes | yes | graph-conditioned dynamic LoRA |
| `v4_routing_ilora` | yes | yes | graph-conditioned routed LoRA |
| `v5_edge_routing_ilora` | yes | no | observed endpoint routing or matched control |
| `static_lora` | yes | no | static LoRA |
| `token_pooled_dynamic_lora` | yes | no | token-conditioned dynamic LoRA |

Removed experimental variants are not accepted by `Step7Config`. Checkpoints
must declare `architecture_version = 3`; older checkpoints are rejected by
default because their latent-graph semantics are incompatible.

## Latent graph implemented in `model.py`

For every candidate ligand--protein community pair, the Gaussian proxy
parameters are converted to the positive stationary Poisson rate

```text
lambda = ((2 mu - 1) + sqrt((2 mu - 1)^2 + 8 delta^2)) / 4.
```

The signed edge amplitude follows a genuine location--scale Laplace posterior.
Training uses a reparameterized sample; evaluation uses the posterior location.
The exact-zero edge operator is

```text
S_tau(w) = sign(w) max(|w| - tau, 0).
```

The attention bias multiplies the signed, thresholded amplitude by the Poisson
nonzero probability `1 - exp(-lambda)` and a positive learned global scale.
The valid-edge mask contains only cross-side ligand--protein pairs. CLS,
prefix, padding, ligand--ligand, and protein--protein pairs are excluded.

Regularization is the documented combination of Poisson KL, closed-form
Laplace KL, and an upper density-budget penalty computed from the differentiable
weighted activity. The continuous Poisson multiplier scales amplitude. The diagnostics
separate sample nonzero probability, weighted activity and thresholded location density.

## Training objective

DTI uses binary cross-entropy. DTA defaults to normalized weighted Huber loss:

```text
sum_i omega_i Huber(y_hat_i - y_i) / max(sum_i omega_i, 1).
```

Measured affinity rows have weight 1. Rows without an affinity measurement have
weight 0, including DTI-negative rows whose affinity was artificially forced to
zero and binary-only positive rows.
`--dta-negative-weight` defaults to `0.0`; changing it is an explicit ablation.
Only explicit binary labels with positive DTI mask enter classification. A measured
affinity alone never supplies a binary label. V5 rejects nonzero forced-negative weights.
The label-construction rule is used for this supervision mask and for audit
artifacts only. It is not embedded into the model, because forced-zero and
binary-only rules can otherwise reveal the DTI target.

## Data and failure policy

Real training consumes pair-graph JSONL shards from
`data/03_processed/unified/` unless explicit paths are supplied. `token_side`
must distinguish ligand (`0`) and protein (`1`) community tokens; special tokens
use a negative side ID.

V2/V3/V4/V5 and the two LoRA controls require complete frozen drug and target
embedding caches. Missing entity IDs fail fast. The
`--allow-hash-prefix-fallback` option exists only to reproduce explicitly
labelled diagnostics; results using it do not support the manuscript's cached
ChemBERTa/ESM-2 prefix claim.

Malformed JSON, schema violations, non-finite affinities, missing explicit
paths, and incompatible checkpoints fail fast. `--skip-invalid-rows` is
available only for an explicitly requested recovery run and should be reported
with its skipped-row count.

## Minimal local validation

From the project root:

```bash
source scripts/project_env.sh
python -m pytest -q
python -m bio_ilora.train_step7 \
  --mode smoke \
  --device cpu \
  --samples 12 \
  --batch-size 4 \
  --d-model 32 \
  --heads 4 \
  --layers 1 \
  --epochs 1 \
  --output-dir tmp/bio_ilora_v2_smoke
```

Smoke tests establish shape, gradient, finite-loss, and serialization behavior.
They do not validate scientific performance. Architecture-v3 claims require a
fresh server retraining run; pre-refactor checkpoints and metrics are historical
evidence only.
