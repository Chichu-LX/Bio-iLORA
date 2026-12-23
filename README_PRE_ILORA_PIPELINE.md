# Pre-iLORA Pipeline: Steps 0-6

本流程覆盖 `整体设计框架.md` 中 iLORA 变体融合模块之前的内容：

```text
0 数据统一与标签对齐
1 输入数据清洗
2 配体/蛋白子图构建
3 配体/蛋白特征提取
4 Leiden 小社区划分
5 社区关系图与宏社区
6 small/macro 跨分子图
```

不包含第 7 步：

```text
iLORA 变体融合模块
```

## 目录规范

```text
configs/
  pre_ilora_pipeline.json

data_process/
  01_download/
  02_prepare/
  03_community/
  04_unified/
  05_validation/
  06_pipeline/
  07_split_builders/
  configs/

scripts/
  run_pre_ilora_pipeline.sh
```

数据与结果统一写入服务器：

```text
data/01_raw/
data/03_processed/source/
data/03_processed/communities/
data/03_processed/unified/
data/04_features/
data/05_splits/
data/06_external/
```

本地不需要同步 `data/`、`logs/`、`results/`、`checkpoints/`。

## 推荐命令

在服务器运行完整流程：

```bash
cd /root/dti-dta
./scripts/run_pre_ilora_pipeline.sh --steps all --overwrite
```

跳过下载，从已有数据开始：

```bash
cd /root/dti-dta
./scripts/run_pre_ilora_pipeline.sh --steps all --skip-download --overwrite
```

只跑统一数据和多尺度社区：

```bash
cd /root/dti-dta
./scripts/run_pre_ilora_pipeline.sh --steps unified,validate --overwrite
```

小样本 smoke test：

```bash
cd /root/dti-dta
./scripts/run_pre_ilora_pipeline.sh --steps unified,validate --smoke --overwrite
```

打印 nohup 命令：

```bash
cd /root/dti-dta
./scripts/run_pre_ilora_pipeline.sh --steps all --skip-download --overwrite --nohup
```

实际 nohup 推荐：

```bash
cd /root/dti-dta
nohup ./scripts/run_pre_ilora_pipeline.sh --steps all --skip-download --overwrite \
  > logs/pre_ilora_pipeline_$(date +%Y%m%d_%H%M%S).log 2>&1 &
echo $! > logs/pre_ilora_pipeline.pid
```

## 输出文件

```text
data/03_processed/unified/unified_dta_pairs.csv.gz
data/03_processed/unified/unified_dta_pairs.valid_rdkit.csv.gz
data/03_processed/unified/enhanced_entity_summaries.jsonl.gz
data/03_processed/unified/enhanced_pair_multiscale_cross_graphs.jsonl.gz
data/03_processed/unified/entity_cache.sqlite
data/03_processed/unified/enhanced_unified_summary.json
data/03_processed/unified/PRE_ILORA_VALIDATION_REPORT.json
```

## 验证规则

验证器检查：

```text
必需文件存在且非空
valid DTA rows == pair cross graph rows
entity JSONL rows == SQLite entity rows
forced-zero rule 必须同时满足 DTI=0、affinity_label=0
有定量测量的 DTI negative row 保留 affinity，不能被强制清零
所有 affinity rule 必须属于明确的 measured/unmeasured provenance 集合
pair graph schema 必须为 version 2（per-ligand-community top-k）
summary 计数与文件行数一致
```

快速验证：

```bash
cd /root/dti-dta
/root/anaconda3/envs/dti_dta/bin/python \
  data_process/06_pipeline/validate_pre_ilora_outputs.py \
  --output-dir data/03_processed/unified \
  --mode quick
```

完整验证：

```bash
cd /root/dti-dta
/root/anaconda3/envs/dti_dta/bin/python \
  data_process/06_pipeline/validate_pre_ilora_outputs.py \
  --output-dir data/03_processed/unified \
  --mode full
```
