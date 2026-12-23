# Data Layout

数据生命周期固定为：

`01_raw → 02_interim → 03_processed → 04_features → 05_splits`

外部只读数据放入 `06_external`。代码禁止在原始数据目录上原地覆盖。
大型服务器数据需按迁移清单人工确认后再迁移；本地重构只移动了两个
很小的 CSAR 子集。

`04_features/embeddings` 保存冻结 embedding，`04_features/cache` 保存
可重建缓存。所有 scaler/PCA 只能在训练实体上拟合。
