# 2026-07-24 Refactor Migration

## Path map

| Legacy path | Current path |
|---|---|
| `models/step7_ilora_fusion` | `model/01_bio_ilora/src/bio_ilora` |
| `models/llm_bio_lora` | `model/02_llm_bio_lora/src/llm_bio_lora` |
| `models/strong_baselines` | `model/03_strong_baselines/src/strong_baselines` |
| `data-management/download` | `data_process/01_download` |
| `data-management/process` | `data_process/02_prepare` |
| `data-management/community` | `data_process/03_community` |
| `data-management/unified` | `data_process/04_unified` |
| `data-management/validation` | `data_process/05_validation` |
| `data-management/pipeline` | `data_process/06_pipeline` |
| `data-management/experiments` | `data_process/07_split_builders` |
| `data/raw` | `data/01_raw` |
| `data/processed` | `data/03_processed/source` |
| `data/communities` | `data/03_processed/communities` |
| `data/unified` | `data/03_processed/unified` |
| `data/embeddings` | `data/04_features/embeddings` |
| `data/feature_cache` | `data/04_features/cache` |
| `data/experiments/step7_splits` | `data/05_splits/step7` |
| `data/experiments/step7_external` | `data/06_external/step7` |
| `data/external` | `data/06_external` |

## Server migration

1. Stop writers and record file counts/checksums for legacy data paths.
2. Create the numbered target directories.
3. Copy, do not overwrite, server-only datasets into the mapped targets.
4. Run `data_process/05_validation/validate_datasets_and_communities.py`.
5. Run a CPU/small-sample smoke test before enabling GPU training.
6. Keep legacy data read-only until the first architecture-version-3 run is
   validated.

The corrected per-ligand-community top-$k$ construction is recorded as
`pair_graph_schema_version = 2`. Schema-v1/missing-version pair graphs are
rejected by the current loader. Rebuild unified pair graphs, external
Yamanishi/CSAR pair graphs, and all derived splits with `--overwrite`; copying
an old graph into the numbered directories is not a valid migration.

No large server dataset was available locally, so this refactor does not claim
that server-side data have already been migrated.
