# 方案 A 实验手册

主问题是在固定社区、骨干和注意力后，显式配对的社区特征能否改善未见药物的 DTI 排序。主终点是 cold-drug 验证集的 Average Precision（AP），cold-protein 为次终点。第一轮只训练分类。数据划分、训练和评估走独立入口，V4 及旧划分脚本保留用于历史分析。

## 1. 训练输入

从仓库根目录运行。按[数据说明](data.md)和[预处理手册](README_PRE_ILORA_PIPELINE.md)准备合法取得的源数据。准备与原始实体 ID 精确匹配的冻结嵌入。药物 NPZ 包含 drug_ids、embeddings，蛋白 NPZ 包含 target_ids、embeddings。模型把每个向量投影到 32 维并逐行标准化。记录编码器版本和取向量的方法。仅使用可信的本地缓存。

下列命令假设使用新的输出目录。依赖包安装在当前 Python 环境中。社区方法使用固定随机种子 42。超过默认长度上限的序列分块。检查构图汇总中的实际方法分布。

```bash
python3 -m pip install -r requirements-test.txt
python3 -m pip install igraph==0.11.8 leidenalg==0.10.2
u=data/03_processed/plan_a_v1
s=data/05_splits/plan_a_v1
./scripts/run_build_unified_enhanced.sh --output-dir "$u" --require-leiden
python3 data_process/07_split_builders/build_plan_a_splits.py \
  --inputs "$u/enhanced_pair_multiscale_cross_graphs.jsonl.gz" \
  --output-dir "$s" --seed 42
```

主池默认包括 BindingDB、PDBbind、Davis、KIBA。为所有监督来源一次性传入图文件。禁止叠加重复分片、全量文件或多个重复的 Yamanishi 划分。若扩展来源，需同时补齐社区摘要和两套前缀。CSAR 外测保留独立。外部数据单独留出不能保证实体隔离。

- 数据构建保留原始 ID、标签规则、原始测量类型与独立任务掩码。缺失 DTI 的实测亲和力可用于回归。人工强制置零值不能进入 V5 回归。旧图缺少规范键时要在新目录重建。
- 划分器对 RDKit 规范异构 SMILES 与去空白大写完整蛋白序列分别取摘要。保留盐、手性和电荷。没有归并互变异构体和同源蛋白。相同实体对必须同折。warm 只隔离实体对，未保证两端都见过。
- 依据分组键和种子确定约 8/1/1 的训练、验证和测试集合。先排除与已知阳性重叠的标记采样负例。观测标签冲突同折保留，在 conflicts.jsonl.gz 中记录。manifest.json 包含分来源计数、输入与输出摘要、跨集合重叠组数。精确冷启动和低相似度外推须分开评价。
- 磁盘空间需容纳临时 SQLite 和各个分折的压缩图。输出目录已存在时中止。默认每侧最多保留 64 个小社区和 32 个宏社区。严格模式要求原始 10 维社区向量，核对数量、缺失及非有限值，拒绝哈希补位或旧的预填充缓存。

## 2. 配对开发实验

将两个 NPZ 路径替换为实际的离线特征文件。该命令默认运行两个划分、五个实验组和三个训练种子。A–H 为方案 A 内部的对照编号。

```bash
./scripts/run_plan_a.sh --splits "$s" \
  --summary "$u/enhanced_entity_summaries.jsonl.gz" \
  --drug data/04_features/embeddings/drug.npz \
  --target data/04_features/embeddings/target.npz \
  --output results/plan_a_dev --seeds 41 42 43 --steps 1000
source scripts/project_env.sh
python3 -m bio_ilora.paired_ap results/plan_a_dev --repetitions 2000
```

| 组 | 路由模式 | 检验内容 |
| --- | --- | --- |
| A | none | 固定输入前缀，无适配器，融合骨干可训练 |
| B | static | 静态 LoRA |
| C | stats | token 均值和四个图统计量 |
| D | marginal | 额外加入边权行列边际下的端点均值乘积 |
| E | paired | 额外加入边权下端点乘积的均值 |
| F | swap | 仅在路由输入中交换一对不共享端点的边的等量权重 |
| G | paired | 单独关闭观测注意力偏置 |
| H | marginal | 单独关闭观测注意力偏置 |

加 `--arms ABCDEFGH` 运行完整消融，加 `--standardize-endpoints` 对 D–H 的投影通道在每图每侧每尺度独立标准化。单节点侧保留原投影。标准化属于另一个实验条件，输出到新目录。F 在每个尺度选择最重边和最重的不相交边，转移较小的权重，平局按索引选择。检查 route_swap_changed 的均值，未换边样本计为 0。F 是重新训练的确定性扰动。G、H 需要至少两层注意力，首层的 CLS 行没有直接社区边。

模型名为 `v5_edge_routing_ilora`。保留架构检查点格式 3。所有组均关闭潜在图。直接训练入口支持 `--route-mode`、`--disable-observed-attention`、`--disable-degree-features` 和 `--source-blind`，最后一项屏蔽来源特征及来源、测量类型嵌入。数据集的其他属性仍可能间接暴露来源。历史 no_bias 同时改变度特征，不能替代 G、H。

## 3. 判读

每个尺度只对截断后保留的药物到蛋白边计算一次。W 使用现有非负、缩放截断的观测偏置，在该尺度内归一到总和 1。设 U、V 为各自投影。E 计算 Σᵢⱼ Wᵢⱼ Uᵢ⊙Vⱼ，D 计算 (Σᵢ Wᵢ· Uᵢ)⊙(Σⱼ W·ⱼ Vⱼ)。两者之差是逐通道加权协方差。无边图输出零向量并带缺边标记。对固定特征的等权二乘二图，交换对角和反对角得到的差为 (U₁−U₂)⊙(V₁−V₂)/2。这只说明具备区分能力。

- 开发入口检查训练和验证的内容摘要及特征覆盖。使用固定预算末步和 0.5 分类阈值，跳过未知 DTI 行训练。验证保留原行顺序，预测中的未知分类值为 −1、dti_weight 为 0。分类指标以 num_dti_samples 为分母。单类别靶点不参与宏平均 AP，单独计数。DTI-only 的回归输出没有训练意义。
- protocol.json 记录代码版本、分折、输入摘要和配置。每组保存检查点、验证逐行预测和指标。paired_valid.json 报告每个训练种子的 AP 及 E−D、E−C，扩展实验另报 E−F 与 (E−D)−(G−H)。A、B、C 的参数数量和初始化路径会改变，核心同容量对照是 E−D。
- paired_intervals.json 按留出的规范实体成组有放回抽样，所有模型、训练种子共用一组权重。先逐种子重算 AP 差值，再取均值。单类重采样跳过并计数。区间只描述当前划分和训练种子的验证差异。要判断稳定性还需独立划分、完整预训练前缀及同协议外部基线。
- 本入口只评估验证集。确定模型和预算之前不使用测试集。若主比较没有稳定增益，保留反例，暂缓扩大训练。DTA 联合实验另行定义测量终点和训练集标准化，避免合并不同标尺的误差。
