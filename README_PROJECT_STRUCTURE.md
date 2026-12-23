# DTI/DTA Project Structure

本项目自 2026-07-24 起采用编号化目录。服务器根目录仍可设为
`/root/dti-dta`，但代码不再依赖旧的 `models/`、`data-management/`
或 `data/experiments/` 路径。

## 顶层目录

```text
model/          可训练模型与基线，采用独立 src-layout 包
data/           原始、中间、处理后、特征、划分和外部数据
data_process/   下载、清洗、社区、统一、验证、流水线和划分脚本
experiments/    01--12 论文实验及公共只读资源
old_code/       废弃实现、旧 runner、旧日志和重构前快照
scripts/        当前受支持的命令行入口
results/        运行输出；旧结果只作历史追溯
reports/        审核、迁移和待办记录
```

## 模型

```text
model/
├── 01_bio_ilora/
│   ├── src/bio_ilora/
│   ├── configs/
│   ├── tests/
│   └── pyproject.toml
├── 02_llm_bio_lora/
│   ├── src/llm_bio_lora/
│   └── pyproject.toml
└── 03_strong_baselines/
    ├── src/strong_baselines/
    └── pyproject.toml
```

运行入口会加载 `scripts/project_env.sh`，无需把编号目录当作 Python
包名。交互式运行时可执行：

```bash
source scripts/project_env.sh
python -m bio_ilora.train_step7 --mode smoke --device cpu
```

## 数据

```text
data/
├── 01_raw/        原始下载数据
├── 02_interim/    可丢弃的中间产物
├── 03_processed/  source/ 清洗表、communities/ 社区、unified/ pair graph
├── 04_features/   embeddings/ 离线嵌入；cache/ 可重建特征缓存
├── 05_splits/     训练、验证、冷启动及其他划分
└── 06_external/   CSAR、Yamanishi、PDBbind 等外部资源
```

服务器上的大型数据不会由本地重构自动移动。迁移前应按
`REFACTOR_MIGRATION_20260724.md` 检查并显式复制，避免覆盖已有数据。

## 数据处理顺序

```text
data_process/
├── 01_download/
├── 02_prepare/
├── 03_community/
├── 04_unified/
├── 05_validation/
├── 06_pipeline/
├── 07_split_builders/
└── configs/
```

## 低资源验证

```bash
source scripts/project_env.sh
python -m compileall -q model data_process analysis
python -m pytest -q
./scripts/run_step7_train_smoke.sh \
  --device cpu --epochs 1 --samples 12 --batch-size 4 \
  --d-model 32 --heads 4 --layers 1 --latent-graph-dim 8 \
  --num-lora-experts 2 --output-dir tmp/bio_ilora_smoke
```

旧 checkpoint 缺少 `architecture_version=3` 时默认拒绝恢复或评估。
旧结果不能用来验证修复后的 latent graph。

当前 pair graph 必须声明 `pair_graph_schema_version=2`。该版本把论文中的
`TopK_b` 严格实现为“对每个 ligand community 分别选择 protein
communities”，旧的全矩阵 global-top-k 图会被 loader 拒绝。
