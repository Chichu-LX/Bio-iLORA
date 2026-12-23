# Bio-iLORA 逐文件代码审查

覆盖当前仓库的 84 个 Python 文件、23 个 Bash 入口、4 个 PyMOL 脚本、6 个 JSON 配置和 4 个 TOML 文件。每一行链接到对应文件。审查基于源码、配置、历史结果的只读核对及局部运行，未执行全量数据处理、GPU 训练或分布式作业。第三方源码、历史工程、原始数据、论文和权重均不在此仓库。

## 结论与验证

1. **优先保护结果口径。** 汇总缺失、非有限分数、回归掩码、最佳步和末步混用都会改变结果。新增检查让这些情况更容易发现。当前实验仍需核对训练与测试的真实实体交集。
2. **减少不必要的分配。** 路由从先生成每个专家的输出改为先对低秩激活加权。对批量 B、长度 T、专家数 E、秩 R、输出维度 D，省去一个 B×T×E×D 的显式中间张量，新增 B×T×E×R 的加权张量。该对比只描述张量形状，未测完整 GPU 峰值。LLM 有限采样由全量保留提示词改为有上限的蓄水池。
3. **保护研究可复现性。** 训练存档原子替换，划分复用检查输入与参数，缓存合并不再静默覆盖重复键。文件时间与大小只能发现部分输入变化。
4. **验证范围。** 55 项 pytest 用例通过，包含两种路由的双精度输出与反向梯度、空数据流、CSAR 训练侧 PCA、样本配对及失效清单。CPU 合成样本训练和预处理 dry-run 通过。历史汇总在临时目录读到 48 行 DTI 评估，缺少逐样本 CSAR NPZ，无法据此复建回归子集表。

## 如何阅读

P0 表示会影响研究结论或评估边界，P1 表示可靠性、效率和复现问题，P2 表示维护性改善。已改表示已处理所述问题的至少一部分，已测表示本轮补充了测试，保留表示暂不改动，待办表示仍需处理。最后一列包含验证方法或后续任务，不代表都已完成。

## 本轮之后的优先顺序

- 先处理第 16、20 项的数据隔离问题，并完成第 63 项的独立选参。对重叠组和独立组分别报告测试表现。
- 再统一第 76、86、87 项的旧基线标签语义。固定一套测量掩码，用同一批 ID 比较不同方法。
- 最后在相同硬件、批量和种子下记录训练步耗时与峰值内存。变更抽样算法或预处理后需重新生成对应对照。



## 分析、汇总与报告

| 编号 | 文件 | 级别与状态 | 观察与改动 | 验证或下一步 |
|---:|---|---|---|---|
| 1 | [aggregate_fair_unified_ablation.py](../analysis/aggregate_fair_unified_ablation.py) | P0 · 已改 | Exp05 曾把缺少评估的目录计作有效种子。现核对种子、版本、样本数和回归子集，单种子的标准差留空。 | 将缺一组的实验放入临时目录应拒绝汇总。下一步校验各组实际 ID 集合。 |
| 2 | [aggregate_publication_required_experiments.py](../analysis/aggregate_publication_required_experiments.py) | P1 · 待办 | 多项实验共用 flatten_eval，来源不同的历史文件可落入同一张表。 | 沿用 Exp05 的版本和子集标记，拒绝跨版本合并。 |
| 3 | [build_community_feature_cache.py](../analysis/build_community_feature_cache.py) | P1 · 待办 | 社区缓存同时记录 needed 和 found 计数，但下游需要知道具体哪些实体缺失。 | 输出按实体类别分组的缺失计数和输入摘要，检查重复 ID。 |
| 4 | [build_complete_experiment_package.py](../analysis/build_complete_experiment_package.py) | P1 · 待办 | 论文打包器按既定目录收集大量表格，文件存在无法保证来自同一次训练。 | 为每个引用的表保存运行标识，混用旧表时停止发布。 |
| 5 | [build_final_publication_summary.py](../analysis/build_final_publication_summary.py) | P1 · 待办 | 最终摘要通过 top 选择指标，按单项极值筛选可能拼出不同运行的表现。 | 为每行保留 model、seed 和 split，预先指定选择指标。 |
| 6 | [build_scaffold_split_ids.py](../analysis/build_scaffold_split_ids.py) | P0 · 已改 | RDKit 不可用或分子无效时曾退回按 ID 划分。现在拒绝缺依赖、非法桶和空集合。 | 检查无环样本的完整分子回退比例，报告训练与留出骨架交集。 |
| 7 | [experiment_runner.py](../analysis/experiment_runner.py) | P1 · 待办 | 单一 runner 同时扫描数据、计算指标、写报告和 SVG，失败时很难定位哪一步被复用。 | 先抽离指标读取和绘图，用小表验证重复执行产物一致。 |
| 8 | [render_structure_cases.py](../analysis/render_structure_cases.py) | P2 · 待办 | PyMOL 和 fallback_render 是两种渲染路径，视觉细节不可等同。 | 图注记录渲染器及缺失结构，禁止沿用上次生成的图片。 |
| 9 | [run_overlap_only_ablation.py](../analysis/run_overlap_only_ablation.py) | P1 · 待办 | 重叠子集分析单独实现排名和阈值搜索。 | 用含并列分数、单类别和空交集的用例对照主评估器，标明阈值选择集。 |
| 10 | [test_reporting.py](../analysis/tests/test_reporting.py) | P1 · 已测 | 新增汇总及配对回归测试，覆盖漏行、标签冲突、掩码和重复种子。 | 后续加入无有效 DTA 的整套图表导出测试。 |
| 11 | [update_bio_ilora_prediction_outputs.py](../analysis/update_bio_ilora_prediction_outputs.py) | P1 · 待办 | 校准和案例复用固定的历史预测目录 PRED_DIR。 | 改为显式传运行目录，按 dta_weight 过滤未测量行，并校验版本。 |

## 数据处理、划分及测试

| 编号 | 文件 | 级别与状态 | 观察与改动 | 验证或下一步 |
|---:|---|---|---|---|
| 12 | [server_download_datasets.py](../data_process/01_download/server_download_datasets.py) | P1 · 待办 | 下载及 ZIP 提取根据文件存在判断复用，部分写入会留下同名目标。 | 写临时文件并验证预期长度、压缩包完整性后替换。 |
| 13 | [prepare_bindingdb_pdbbind.py](../data_process/02_prepare/prepare_bindingdb_pdbbind.py) | P1 · 待办 | BindingDB 用 SQLite 聚合减少常驻内存，单个配对可能仍积累很长的测量列表。 | 统计每组最大长度与临时磁盘峰值，对重复记录检验聚合结果。 |
| 14 | [summarize_final_datasets.py](../data_process/02_prepare/summarize_final_datasets.py) | P2 · 待办 | 汇总表计数依赖各数据源的列和路径。 | 分别显示缺文件、空文件、解析错误和有效零行，避免误读为同一状态。 |
| 15 | [build_multiscale_communities.py](../data_process/03_community/build_multiscale_communities.py) | P1 · 待办 | 社区构建的后备路径会改变分区定义，且多进程间可能重复传输大对象。 | 输出按方法的计数和耗时，固定种子比较不同 worker 数的划分。 |
| 16 | [build_unified_enhanced_dataset.py](../data_process/04_unified/build_unified_enhanced_dataset.py) | P0 · 待办 | 统一表的 unified_pair_id 包含来源。相同 drug_id、target_id 在不同来源可能获得不同划分键。 | 先量化跨来源重复，增加可选的实体对分组协议并保留旧划分标识。 |
| 17 | [validate_datasets_and_communities.py](../data_process/05_validation/validate_datasets_and_communities.py) | P1 · 待办 | 原始数据和社区检查与流水线末端检查分开维护。 | 共享字段和空值规则，构造同一条坏记录验证两个入口都失败。 |
| 18 | [run_pre_ilora_pipeline.py](../data_process/06_pipeline/run_pre_ilora_pipeline.py) | P1 · 已改 | 流水线使用当前解释器，nohup 命令保留自定义配置并引用含空格路径。 | 已 dry-run，实际服务器运行前复核输出目录和磁盘容量。 |
| 19 | [validate_pre_ilora_outputs.py](../data_process/06_pipeline/validate_pre_ilora_outputs.py) | P1 · 待办 | quick 模式适合快速检查，样本检查无法证明整个图文件通过验证。 | 将检查范围、实际扫描比例写到报告，正式汇总要求 full 标记。 |
| 20 | [build_step7_external_tests.py](../data_process/07_split_builders/build_step7_external_tests.py) | P0 · 待办 | 外部数据的药物冷启动和蛋白冷启动在各自数据集内分折。 | 与实际合并训练集逐实体求交，报告交集数量与丢弃样本数。 |
| 21 | [build_step7_splits.py](../data_process/07_split_builders/build_step7_splits.py) | P0 · 已改 | 旧版存在训练和验证文件就直接复用。新增输入路径、大小、修改时间、种子、比例和 schema 清单。 | 改种子或缺少清单时必须显式重建。文件属性不能替代内容校验。 |
| 22 | [write_step7_report.py](../data_process/07_split_builders/write_step7_report.py) | P1 · 已改 | 旧报告固定写 0.5 且把旧版正例口径标成实测。现输出实际阈值、搜索阈值和子集名。 | 缺少任一预期评估时停止。额外协议应单独生成报告。 |
| 23 | [pre_ilora_pipeline.json](../data_process/configs/pre_ilora_pipeline.json) | P1 · 已改 | 移除绑定特定服务器的解释器和项目根路径，保留数据与资源选项。 | 用非默认解释器执行 dry-run，检查子命令一致。 |
| 24 | [test_bindingdb_disk_aggregation.py](../data_process/tests/test_bindingdb_disk_aggregation.py) | P2 · 保留 | 磁盘聚合夹具可验证多条测量的归并。 | 增加乱序输入及中途中断重启，比较行数、标签和唯一键。 |
| 25 | [test_pair_graph_topk.py](../data_process/tests/test_pair_graph_topk.py) | P1 · 保留 | 逐社区 top-k 测试保护了局部选边语义。 | 补齐并列权重、空一侧、候选不足 k 时的确定性检查。 |
| 26 | [test_split_manifest.py](../data_process/tests/test_split_manifest.py) | P1 · 已测 | 新增临时压缩文件测试，覆盖旧划分复用、参数变化和显式重建。 | 增加单个输出被截断时的校验。 |
| 27 | [test_unified_deepdta_axes.py](../data_process/tests/test_unified_deepdta_axes.py) | P1 · 保留 | DeepDTA 矩阵轴测试保护 JSON 插入顺序与数据行列的关系。 | 增加形状相同但轴交换的方阵哨兵样本。 |

## 实验脚本和作图

| 编号 | 文件 | 级别与状态 | 观察与改动 | 验证或下一步 |
|---:|---|---|---|---|
| 28 | [2f01_community_pocket.pml](../experiments/08_3d_pocket_structure/pymol/2f01_community_pocket.pml) | P2 · 待办 | 2F01 渲染脚本将外部数据和输出写为服务器绝对路径。 | 从模板按当前项目根目录生成，核对输出文件名含 2f01。 |
| 29 | [2h5d_community_pocket.pml](../experiments/08_3d_pocket_structure/pymol/2h5d_community_pocket.pml) | P2 · 待办 | 2H5D 口袋选择半径固定为 6 Å。 | 让图注与渲染共享半径配置，保留该案例选择的残基数。 |
| 30 | [2wfj_community_pocket.pml](../experiments/08_3d_pocket_structure/pymol/2wfj_community_pocket.pml) | P2 · 待办 | 2WFJ 渲染直接加载三份结构文件。 | 执行前逐一确认输入存在，输出单独的 2wfj 状态。 |
| 31 | [build_calibration_figure.py](../experiments/09_calibration_uncertainty/build_calibration_figure.py) | P2 · 待办 | 校准图从已生成的分箱表读取数值。 | 检查分箱端点、样本总数和模型标识，缺分箱时显式标注。 |
| 32 | [run_supplement_analysis.py](../experiments/12_missing_experiment_supplement/scripts/run_supplement_analysis.py) | P0 · 已改 | 原配对只做内连接，可能遗漏行。现验证键集合、标签和权重，回归只取实测行，旧文件另标 legacy_all。 | 同一 ID 重排应通过，缺行应拒绝。重采样比例不作为跨种子显著性证明。 |
| 33 | [pymol_community_render.pml](../experiments/common/templates/pymol_community_render.pml) | P2 · 待办 | 通用 PyMOL 模板依靠手动替换占位符。 | 渲染前检查未替换字段和路径引号，防止空选择输出空白图。 |
| 34 | [draw_bio_ilora_architecture.py](../for-submission-AAAI/AAAI-2026-Latex-Unified-main/figures/draw_bio_ilora_architecture.py) | P2 · 待办 | 架构图的组件与箭头由脚本独立维护。 | 用配置生成图例中的模型变体和版本，新增模块时核对图文一致。 |

## 主模型、配置与测试

| 编号 | 文件 | 级别与状态 | 观察与改动 | 验证或下一步 |
|---:|---|---|---|---|
| 35 | [step13_v2_prefix_frozen.json](../model/01_bio_ilora/configs/step13_v2_prefix_frozen.json) | P1 · 待办 | V2 定义冻结前缀缓存及训练路径，但运行入口也有一套参数默认值。 | 保存运行时展开的缓存路径和覆盖率，核对缺失时没有退回哈希。 |
| 36 | [step13_v3_latent_ilora.json](../model/01_bio_ilora/configs/step13_v3_latent_ilora.json) | P1 · 待办 | V3 训练参数嵌在 recommended，结构与 V2 不同。 | 统一配置 schema，逐项比对 CLI 实际采用的图正则参数。 |
| 37 | [step13_v4_routing_ilora.json](../model/01_bio_ilora/configs/step13_v4_routing_ilora.json) | P1 · 待办 | V4 推荐步数与通用变体脚本的默认步数不同。 | 在日志中写出实际步数和专家数，基线对照使用同一预算。 |
| 38 | [step7_model_assets.json](../model/01_bio_ilora/configs/step7_model_assets.json) | P1 · 待办 | 模型清单含必需和可选资源，仓库名本身无法定位唯一快照。 | 记录资源 revision、下载完成状态和许可来源。 |
| 39 | [step8_v1_baseline.json](../model/01_bio_ilora/configs/step8_v1_baseline.json) | P1 · 待办 | V1 作为无前缀对照，训练路径没有描述重复采样次数。 | 在比较表中记录实际输入次数与样本预算。 |
| 40 | [01_bio_ilora/pyproject.toml](../model/01_bio_ilora/pyproject.toml) | P2 · 待办 | 主包元数据仅声明 torch，真实评估还依赖 NumPy 等。 | 分离训练、评估和下载依赖，在干净环境做导入测试。 |
| 41 | [bio_ilora/__init__.py](../model/01_bio_ilora/src/bio_ilora/__init__.py) | P2 · 保留 | 主模型包入口仅有说明，不会在导入时初始化模型。 | 保留轻量入口，集中说明包版本和架构版本的区别。 |
| 42 | [dataset.py](../model/01_bio_ilora/src/bio_ilora/dataset.py) | P1 · 已改 | 读取缓存后关闭 NPZ，拒绝空 ID 数组。重复流整轮无可用数据时停止，防止无限循环。 | 进一步按文件分片，减少各 worker 重复解压全量文件的开销。 |
| 43 | [download_assets.py](../model/01_bio_ilora/src/bio_ilora/download_assets.py) | P2 · 待办 | 下载器提供 dry-run 和本地模式，resume 开关默认真。 | 提供可显式关闭的恢复选项，并在清单中保存解析后的具体版本。 |
| 44 | [dynamic_lora.py](../model/01_bio_ilora/src/bio_ilora/dynamic_lora.py) | P1 · 已改 | 路由层原先展开每个专家的完整输出。现在先给低秩激活加权再投影。 | 双精度前向与梯度已对照，下一步测 GPU 峰值、吞吐及混合精度误差。 |
| 45 | [evaluate_step7.py](../model/01_bio_ilora/src/bio_ilora/evaluate_step7.py) | P0 · 已改 | NaN 会让并列分数循环无法前进。现拒绝非法排名输入，避免裁剪影响 ECE 和 Brier，并输出训练种子和模型。 | 真实测试仅使用验证集确定的阈值，保留搜索最优值供诊断。 |
| 46 | [model.py](../model/01_bio_ilora/src/bio_ilora/model.py) | P1 · 待办 | GraphConditionEncoder 将 token 均值与四个偏置统计量拼接，不同连边可具有同样的统计值。 | 固定潜在图和路由结构，比较仅改路由条件和仅改注意力的结果。 |
| 47 | [train_step7.py](../model/01_bio_ilora/src/bio_ilora/train_step7.py) | P1 · 已改 | 训练存档先写同目录临时文件，再替换目标，避免序列化失败损坏已保存的 checkpoint。 | 历史文件和模型仍分别发布，恢复时尚未重放各 worker 的读取位置。 |
| 48 | [test_bio_ilora_core.py](../model/01_bio_ilora/tests/test_bio_ilora_core.py) | P1 · 已测 | 新增非有限指标、存档失败和两种路由的非零参数前向反向等价检查。 | 未覆盖 GPU 半精度与分布式同步。 |
| 49 | [test_iterable_limits.py](../model/01_bio_ilora/tests/test_iterable_limits.py) | P1 · 已测 | 除多 worker 的样本限额外，新增过滤后空流测试。 | 使用不均衡来源检查某一 worker 提前耗尽时的总有效样本量。 |

## LLM 控制实验

| 编号 | 文件 | 级别与状态 | 观察与改动 | 验证或下一步 |
|---:|---|---|---|---|
| 50 | [02_llm_bio_lora/pyproject.toml](../model/02_llm_bio_lora/pyproject.toml) | P2 · 待办 | LLM 包未声明模型运行所需的 Transformers 等依赖。 | 按 CPU 单元测试和完整模型运行分组，记录验证过的版本。 |
| 51 | [llm_bio_lora/__init__.py](../model/02_llm_bio_lora/src/llm_bio_lora/__init__.py) | P2 · 保留 | LLM 控制组包入口没有隐式加载权重。 | 在包文档给出最小依赖，保持数据集工具可独立导入。 |
| 52 | [aggregate_results.py](../model/02_llm_bio_lora/src/llm_bio_lora/aggregate_results.py) | P1 · 待办 | is_formal 根据名称前缀和排除词决定正式实验。 | 改读运行清单的骨干、模式、种子、步数，缺对照时标为未配对。 |
| 53 | [custom_bio_lora.py](../model/02_llm_bio_lora/src/llm_bio_lora/custom_bio_lora.py) | P1 · 已改 | LLM 专家混合改成低秩空间先加权，避免为每个专家保留全输出维度。 | 已在小张量上比较输出及梯度，分设备条件传递仍需实际验证。 |
| 54 | [dataset.py](../model/02_llm_bio_lora/src/llm_bio_lora/dataset.py) | P1 · 已改 | 原先先为全表构造提示词再取样。现在按上限做蓄水池抽样，均衡模式分两类独立采样。 | 同一种子在新实现内可复现，旧版本抽中的具体样本可能改变。 |
| 55 | [plot_results.py](../model/02_llm_bio_lora/src/llm_bio_lora/plot_results.py) | P2 · 待办 | 绘图模块依赖聚合结果及模式名。 | 图例区分骨干与配置，缺少一组时保留空位。 |
| 56 | [train_eval.py](../model/02_llm_bio_lora/src/llm_bio_lora/train_eval.py) | P1 · 已改 | 评估刷新最佳模型时同步保存 predictions_valid_best，原末步文件继续保留。数据清单增加抽样方式。 | 使用相同检查点口径做配对分析，完整大模型尚未验证。 |
| 57 | [test_dataset.py](../model/02_llm_bio_lora/tests/test_dataset.py) | P1 · 已测 | 增加两种抽样方式的数量、均衡、唯一性和确定性检查。 | 补充稀有类别少于额度及大输入的峰值内存测试。 |

## 传统基线及诊断

| 编号 | 文件 | 级别与状态 | 观察与改动 | 验证或下一步 |
|---:|---|---|---|---|
| 58 | [03_strong_baselines/pyproject.toml](../model/03_strong_baselines/pyproject.toml) | P2 · 待办 | 强基线包未区分通用指标、特征提取和树模型依赖。 | 将 RDKit、LightGBM、Transformers 分成可选安装组。 |
| 59 | [strong_baselines/__init__.py](../model/03_strong_baselines/src/strong_baselines/__init__.py) | P2 · 保留 | 包说明只提非神经基线，目录还包含 ID 嵌入模型。 | 文档列出各基线的包入口与必需缓存。 |
| 60 | [csar_pdbbind_index_overlap.py](../model/03_strong_baselines/src/strong_baselines/csar_pdbbind_index_overlap.py) | P0 · 待办 | 精确 PDB 编号查表与回退预测可在同一指标里出现。 | 按已匹配和未匹配分别输出误差与数量，禁止将查表指标称作独立外测。 |
| 61 | [csar_pdbbind_structure_baseline.py](../model/03_strong_baselines/src/strong_baselines/csar_pdbbind_structure_baseline.py) | P1 · 已改 | 删除过时的 sklearn 实验开关。结构特征依赖多种输入格式。 | 抽样校验结构解析失败率，按训练重叠情况分开评分。 |
| 62 | [csar_pocket_shell_esm_baseline.py](../model/03_strong_baselines/src/strong_baselines/csar_pocket_shell_esm_baseline.py) | P0 · 已改 | 过去曾取整份 ESM 缓存的均值填补缺失。改为只拟合唯一训练实体，缺失投影置零，检查大小写重复键。 | 修改测试向量不应影响训练矩阵，已用回归测试验证。 |
| 63 | [csar_structure_knn.py](../model/03_strong_baselines/src/strong_baselines/csar_structure_knn.py) | P0 · 已改 | best_knn 用 CSAR 自身 RMSE 从多套参数中选优。输出已标记为探索性估计。 | 仍须在训练侧独立验证集冻结配置后才可报告外测表现。 |
| 64 | [current_best_dti.py](../model/03_strong_baselines/src/strong_baselines/current_best_dti.py) | P1 · 已改 | 来源补丁在长度相同但行序错误时可能静默错配。现检查分数、形状、来源及可用标签。 | 同标签行互换仍可能漏检，下一版 NPZ 应携带稳定样本 ID。 |
| 65 | [dta_reliability_predictor.py](../model/03_strong_baselines/src/strong_baselines/dta_reliability_predictor.py) | P0 · 待办 | 可靠性预测器合并索引锚点和结构回退，覆盖率影响总体指标。 | 将依赖匹配标签的行与模型直接预测行分开，并核对未覆盖部分。 |
| 66 | [dti_source_ensemble.py](../model/03_strong_baselines/src/strong_baselines/dti_source_ensemble.py) | P1 · 待办 | 多来源融合含排名归一化，排序值不具有校准概率语义。 | 核对行 ID 和并列分数，单独报告概率校准与排名指标。 |
| 67 | [dti_utils.py](../model/03_strong_baselines/src/strong_baselines/dti_utils.py) | P1 · 待办 | 公共 infer_dti 支持明确标签及回退推断，其他脚本存在本地版本。 | 统一标签解析入口，统计实际回退次数，限制缺失标签的使用范围。 |
| 68 | [entity_feature_lgbm.py](../model/03_strong_baselines/src/strong_baselines/entity_feature_lgbm.py) | P1 · 待办 | 实体特征支持 SQLite 和 JSONL 两条读取路径。 | 同一小样本对比两条路径的 ID、缺失率和列顺序。 |
| 69 | [graph_svd_dti.py](../model/03_strong_baselines/src/strong_baselines/graph_svd_dti.py) | P1 · 待办 | 图矩阵分解的映射与评分受未知药物或蛋白影响。 | 单独报告双已见、单侧未知、双未知的分数和回退数量。 |
| 70 | [hashed_dti_fast.py](../model/03_strong_baselines/src/strong_baselines/hashed_dti_fast.py) | P2 · 待办 | 快速哈希特征采取分块转换，桶冲突和峰值内存随输入变化。 | 用同一数据的两个块大小验证行序与输出一致。 |
| 71 | [hashed_dti_sgd.py](../model/03_strong_baselines/src/strong_baselines/hashed_dti_sgd.py) | P1 · 待办 | 增量 SGD 使用运行统计，文件排序可能改变前序特征。 | 在多个固定排序下量化波动，保证验证记录不更新计数器。 |
| 72 | [id_embedding_dti.py](../model/03_strong_baselines/src/strong_baselines/id_embedding_dti.py) | P1 · 待办 | ID 嵌入可利用实体复现，未知 ID 的处理决定冷启动表现。 | 记录桶冲突与未见比例，用实体隔离划分单列指标。 |
| 73 | [lgbm_add_target_community_features.py](../model/03_strong_baselines/src/strong_baselines/lgbm_add_target_community_features.py) | P1 · 待办 | 目标社区向量按目标 ID 拼接，空向量容易与真实零值混淆。 | 输出缺失掩码，验证训练和验证矩阵行数与目标顺序。 |

## 离线表征

| 编号 | 文件 | 级别与状态 | 观察与改动 | 验证或下一步 |
|---:|---|---|---|---|
| 74 | [offline_embeddings/__init__.py](../model/03_strong_baselines/src/strong_baselines/offline_embeddings/__init__.py) | P2 · 保留 | 离线特征子包入口只作说明。 | 保持轻量导入，文档明确可信缓存要求。 |
| 75 | [collect_target_sequences.py](../model/03_strong_baselines/src/strong_baselines/offline_embeddings/collect_target_sequences.py) | P1 · 待办 | 抽取序列依赖目标 ID 到序列的映射。 | 若一个 ID 对应多条序列，记录冲突和最终选择依据。 |
| 76 | [diagnose_split_overlap.py](../model/03_strong_baselines/src/strong_baselines/offline_embeddings/diagnose_split_overlap.py) | P1 · 待办 | 重叠诊断仍用 affinity 大于零回退推断标签。 | 切换到公共 infer_dti，实测零值和负值应与主流程一致。 |
| 77 | [embedding_io.py](../model/03_strong_baselines/src/strong_baselines/offline_embeddings/embedding_io.py) | P1 · 已改 | 缓存读取器新增非空一维 ID、空白键和列维度检查，避免不必要的 float32 复制。 | 兼容历史对象数组仍需要可信来源，新文件优先使用字符串数组。 |
| 78 | [embedding_pca.py](../model/03_strong_baselines/src/strong_baselines/offline_embeddings/embedding_pca.py) | P1 · 保留 | 训练实体去重后拟合标准化及 PCA，缺失值用投影零向量。 | 已由 CSAR 复用，追加近常量特征和极端尺度测试。 |
| 79 | [extract_ligand_chemberta_embeddings.py](../model/03_strong_baselines/src/strong_baselines/offline_embeddings/extract_ligand_chemberta_embeddings.py) | P1 · 待办 | 配体抽取产物名称指出是校准或验证范围，无法据此证明训练覆盖。 | 输出所需 ID 与实际 ID 的差集，限制局部缓存进入完整训练。 |
| 80 | [extract_pdb_esm_embeddings.py](../model/03_strong_baselines/src/strong_baselines/offline_embeddings/extract_pdb_esm_embeddings.py) | P1 · 待办 | PDB 序列表示按 keys 导出。 | 写入版本、池化与截断参数，检查规范化后的键重复问题。 |
| 81 | [extract_target_esm_embeddings.py](../model/03_strong_baselines/src/strong_baselines/offline_embeddings/extract_target_esm_embeddings.py) | P1 · 已改 | 序列抽取恢复时先排除已完成 ID，避免最后一条已缓存导致遗漏尾批写入。新增分片范围和有限性检查。 | 恢复前仍应核验模型快照和最大长度是否一致。 |
| 82 | [merge_esm_embedding_shards.py](../model/03_strong_baselines/src/strong_baselines/offline_embeddings/merge_esm_embedding_shards.py) | P1 · 已改 | 旧版跨分片重名会覆盖。现在拒绝重复、维度不符、半精度溢出和输入输出重名。 | 已验证乱序分片按 ID 排列，后续增加缺分片清单。 |
| 83 | [oof_multifp_esm_lgbm.py](../model/03_strong_baselines/src/strong_baselines/offline_embeddings/oof_multifp_esm_lgbm.py) | P1 · 待办 | 折外邻居特征为关键基线。旧缓存文件名未体现全部输入与配置。 | 缓存键包含训练划分、折数、特征版本及投影维度，输出样本 ID。 |
| 84 | [target_feature_join.py](../model/03_strong_baselines/src/strong_baselines/offline_embeddings/target_feature_join.py) | P2 · 保留 | 拼接目标社区和 ESM 时调用只拟合训练实体的 PCA。 | 拼接前检查目标列表长度和矩阵行数，记录缺失比例。 |

## 表格与邻居基线及测试

| 编号 | 文件 | 级别与状态 | 观察与改动 | 验证或下一步 |
|---:|---|---|---|---|
| 85 | [pair_lgbm_baseline.py](../model/03_strong_baselines/src/strong_baselines/pair_lgbm_baseline.py) | P1 · 待办 | 基线先构建统计，再将特征矩阵交给 LightGBM。 | 检查构建统计和限制训练行数的作用域，避免使用训练子样本之外的标签。 |
| 86 | [pair_memory_lgbm.py](../model/03_strong_baselines/src/strong_baselines/pair_memory_lgbm.py) | P0 · 待办 | 历史记忆基线用 aff 大于零决定回归资格，可能排除真实零值。 | 迁移到明确测量来源的掩码，报告排除行数并重算历史对照。 |
| 87 | [pair_tabular_baseline.py](../model/03_strong_baselines/src/strong_baselines/pair_tabular_baseline.py) | P0 · 待办 | 表格基线保留本地标签推断和统计实现，容易与主模型口径分叉。 | 与公共规则跑同一批实测零、未测负例和纯二分类样本，比较有效行。 |
| 88 | [source_embedding_patch_dti.py](../model/03_strong_baselines/src/strong_baselines/source_embedding_patch_dti.py) | P1 · 待办 | 来源嵌入补丁单独构建词表和先验。 | 校验词表拟合范围，按未登录实体比例分解融合收益。 |
| 89 | [source_oof_svd_lgbm.py](../model/03_strong_baselines/src/strong_baselines/source_oof_svd_lgbm.py) | P1 · 待办 | 来源 SVD 补丁文件保存 source_y 和 source_pred，标签一致不足以证明唯一对齐。 | 保存来源内 ID，打乱同标签行时下游必须拒绝。 |
| 90 | [target_morgan_calibrated_dti.py](../model/03_strong_baselines/src/strong_baselines/target_morgan_calibrated_dti.py) | P1 · 待办 | Morgan 校准依赖参考集与校准集的分离。 | 输出两者的 ID 交集和类别比例，用固定阈值评估测试集。 |
| 91 | [target_morgan_knn_dti.py](../model/03_strong_baselines/src/strong_baselines/target_morgan_knn_dti.py) | P2 · 待办 | 指纹近邻对大候选集逐一计算相似度。 | 按目标缓存重复查询，比较优化前后最大相似度及并列邻居。 |
| 92 | [target_morgan_topk_calibrated_dti.py](../model/03_strong_baselines/src/strong_baselines/target_morgan_topk_calibrated_dti.py) | P2 · 待办 | Top-k 特征使用多个 k，对小参考集可能重复描述同一批邻居。 | 导出实际邻居数并测试 k 大于候选数量的情形。 |
| 93 | [target_multifp_topk_calibrated_dti.py](../model/03_strong_baselines/src/strong_baselines/target_multifp_topk_calibrated_dti.py) | P1 · 待办 | 多指纹特征同时包含相似度与邻居亲和力统计。 | 按折验证当前样本未进入参考库，核对缺失测量是否被当作零。 |
| 94 | [test_artifacts.py](../model/03_strong_baselines/tests/test_artifacts.py) | P1 · 已测 | 新增分片顺序、重复 ID、维度、溢出、非法分数和错标补丁测试。 | 补充来源相同且标签相同的错序场景，依赖上游输出 ID。 |
| 95 | [test_dti_utils.py](../model/03_strong_baselines/tests/test_dti_utils.py) | P2 · 保留 | 现有测试检查实测来源和非法二分类标签。 | 补测显式负标签与实测正亲和力并存时的优先级。 |
| 96 | [test_embedding_pca.py](../model/03_strong_baselines/tests/test_embedding_pca.py) | P1 · 已测 | 新增 CSAR 路径中测试向量扰动与训练投影不变性测试。 | 补测 PDB 大小写键冲突以及缺失全部训练向量。 |

## 运行环境与脚本

| 编号 | 文件 | 级别与状态 | 观察与改动 | 验证或下一步 |
|---:|---|---|---|---|
| 97 | [/pyproject.toml](../pyproject.toml) | P2 · 已改 | pytest 加入 analysis/tests 和项目根目录，保证分析器可导入。 | 从只包含 Git 文件的副本执行，防止测试隐式依赖本地数据。 |
| 98 | [run_experiments_sequential.sh](../scripts/analysis/run_experiments_sequential.sh) | P2 · 已改 | 实验批处理按脚本位置定位项目并共享解释器。 | 增加按实验编号恢复选项，遇到失败保留日志和退出码。 |
| 99 | [build_opening_report_slides_3_5.py](../scripts/build_opening_report_slides_3_5.py) | P2 · 已改 | 移除演示文稿脚本中的个人绝对路径，将创建输出目录延迟到真正生成时。 | 可进一步参数化输入文稿、字体和输出目录。 |
| 100 | [aggregate_qwen_llama_custom_bio_lora.sh](../scripts/llm_bio_lora/aggregate_qwen_llama_custom_bio_lora.sh) | P2 · 已改 | LLM 汇总脚本复用项目路径和解释器选择。 | 无匹配结果时应提示预期文件与输入目录。 |
| 101 | [nohup_qwen_llama_custom_bio_lora.sh](../scripts/llm_bio_lora/nohup_qwen_llama_custom_bio_lora.sh) | P2 · 已改 | 后台启动按相对位置定位项目。 | 增加 PID 存活检查和独立日志名，避免并发任务互相覆盖。 |
| 102 | [run_qwen_llama_custom_bio_lora.sh](../scripts/llm_bio_lora/run_qwen_llama_custom_bio_lora.sh) | P1 · 已改 | LLM 批跑默认单卡编号改为 0，保留 GPU、ROOT 和 PY 覆盖。 | 先核对模型标识与结果目录名称，加入可训练静态适配器控制组。 |
| 103 | [project_env.sh](../scripts/project_env.sh) | P2 · 已改 | 共享环境统一选择显式 PYTHON、已有服务器解释器或 python3。 | 用带空格目录和外部工作目录检查各入口。 |
| 104 | [run_build_communities.sh](../scripts/run_build_communities.sh) | P2 · 已改 | 社区构建入口改用共享解释器。 | 将社区方法与回退计数随任务保存。 |
| 105 | [run_build_unified_enhanced.sh](../scripts/run_build_unified_enhanced.sh) | P2 · 已改 | 统一表构建入口去除专用解释器依赖。 | 建议打印分片数量与预期输出目录，记录是否覆盖旧缓存。 |
| 106 | [run_current_best_csar_overlap.sh](../scripts/run_current_best_csar_overlap.sh) | P1 · 已改 | CSAR 重叠脚本统一项目路径和解释器。 | 校验回退 CSV 的 pair_id 完整性和预测字段，保留查表标记。 |
| 107 | [run_current_best_dti_base.sh](../scripts/run_current_best_dti_base.sh) | P1 · 已改 | 折外基线从脚本目录启动，输出 current_best_dti_base。 | 通过最小样本确认后续补丁读取同一次运行。 |
| 108 | [run_current_best_dti_combine.sh](../scripts/run_current_best_dti_combine.sh) | P1 · 已改 | 合并默认路径与当前基线和两个来源补丁输出对齐。 | 保留环境变量覆盖旧路径，正式运行还应检查统一的划分指纹。 |
| 109 | [run_current_best_dti_davis_patch.sh](../scripts/run_current_best_dti_davis_patch.sh) | P1 · 已改 | Davis 补丁默认引用新基线输出。 | 检查来源子集行数与输出分数维度，记录树模型配置。 |
| 110 | [run_current_best_dti_kiba_patch.sh](../scripts/run_current_best_dti_kiba_patch.sh) | P1 · 已改 | KIBA 补丁默认引用新基线输出。 | 校验训练折数与目标矩阵对齐，记录混合权重。 |
| 111 | [run_download_datasets.sh](../scripts/run_download_datasets.sh) | P2 · 已改 | 下载入口使用当前环境，仍透传参数。 | 测试离线和下载中断行为，避免复用残缺资源。 |
| 112 | [run_pre_ilora_pipeline.sh](../scripts/run_pre_ilora_pipeline.sh) | P2 · 已改 | 流水线启动器复用解释器查找逻辑。 | 已 dry-run 验证子命令，未实际下载。 |
| 113 | [run_prepare_datasets.sh](../scripts/run_prepare_datasets.sh) | P2 · 已改 | 清洗脚本入口统一 Python。 | 检查桌面与服务器的临时目录权限、磁盘预算。 |
| 114 | [run_step7_download_assets.sh](../scripts/run_step7_download_assets.sh) | P2 · 已改 | 资产下载入口共享环境。 | 先做清单解析，核对 required 和 optional 项的失败策略。 |
| 115 | [run_step7_eval.sh](../scripts/run_step7_eval.sh) | P1 · 已改 | 评估入口使用共享解释器并透传 CLI。 | 在评估日志中保留验证集阈值来源及是否启用归一化。 |
| 116 | [run_step7_reliable_experiment.sh](../scripts/run_step7_reliable_experiment.sh) | P1 · 已改 | 可靠训练入口总是检查划分清单，新增 CSAR 逐对预测导出。 | 已有旧划分需要显式重建，外部数据应增加对应清单。 |
| 117 | [run_step7_train_real_ddp.sh](../scripts/run_step7_train_real_ddp.sh) | P1 · 已改 | 分布式入口共享解释器，按 GPU 列表推导进程数。 | 启动前拒绝重复卡号和不匹配的 NPROC_PER_NODE。 |
| 118 | [run_step7_train_smoke.sh](../scripts/run_step7_train_smoke.sh) | P2 · 已改 | 小样本训练入口复用环境。 | 已执行 12 条合成数据的一轮 CPU 训练，用于验证链路。 |
| 119 | [run_step8_13_variant_experiment.sh](../scripts/run_step8_13_variant_experiment.sh) | P1 · 已改 | 变体入口透传 SEED 并保存 CSAR 逐对预测。 | 为不同种子设置不同 RESULT_DIR，处置默认路径覆盖风险。 |
| 120 | [run_summarize_datasets.sh](../scripts/run_summarize_datasets.sh) | P2 · 已改 | 数据摘要入口使用共享解释器。 | 检查空目录报告是否明确缺文件，避免让下游误读。 |
| 121 | [run_validate_data.sh](../scripts/run_validate_data.sh) | P2 · 已改 | 数据验证入口共享解释器。 | 将非零退出码连接到后续任务执行条件，保留失败报告。 |
