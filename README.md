# Bio-iLORA

Research code for graph-conditioned low-rank adaptation in joint drug–target interaction classification and affinity regression. The active implementation uses architecture version 3 and pair-graph schema 2.

[Plan A · V5 配对路由、冷启动与复现实验](doc/PLAN_A.md)
[文档目录](doc/README.md) · [逐文件代码审查与优化建议](doc/CODE_REVIEW_FILES.md) · [Project structure](doc/README_PROJECT_STRUCTURE.md) · [Model variants](doc/bio_ilora.md) · [Data layout](doc/data.md)

## Check the code locally

Use a fresh Python environment. Local checks used Python 3.9 and PyTorch 2.2 on CPU. The following packages cover the tests, not every optional experiment.

```bash
python3 -m pip install -r requirements-test.txt
python3 -m pytest -q
./scripts/run_pre_ilora_pipeline.sh --dry-run --skip-download
./scripts/run_step7_train_smoke.sh --device cpu --epochs 1 --samples 12 \
  --batch-size 4 --d-model 32 --heads 4 --layers 1 --latent-graph-dim 8 \
  --num-lora-experts 2 --output-dir tmp/smoke
```

Set `PYTHON` to choose the interpreter in the shell scripts. Use `source scripts/project_env.sh` for direct module invocation. The smoke test uses synthetic samples. The dry run prints commands without downloading or processing datasets.

## Research scope

- Real runs need separately obtained datasets, licensed resources, graph files and offline embeddings. None are included here. Use only trusted, locally generated legacy object-array or pickle caches.
- Additional tools depend on the experiment, including igraph, leidenalg, LightGBM, Transformers, Accelerate, python-pptx or PyMOL. Some historical reporting scripts expect precomputed tables or local assets.
- The legacy internal split groups by a source-dependent pair ID. Check entity overlap independently before interpreting cold-start results. Existing splits without a matching manifest require explicit rebuilding. Keep earlier runs in a separate directory.
- Each variant and seed should use a distinct output directory. For LLM controls, the final predictions use `predictions_valid.csv` and best-step predictions use `predictions_valid_best.csv` when prediction export is enabled. The supplemental paired analysis reads the final CSVs. Reservoir sampling changes which examples a historical seed selects.
- CSAR label lookup and test-selected KNN results are exploratory. Historical checkpoints and metrics cannot validate the current implementation. No full-scale training or GPU performance claim is made here.
