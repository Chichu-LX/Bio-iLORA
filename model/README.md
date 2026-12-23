# Model Packages

模型按研究顺序隔离为三个 src-layout 包：

1. `01_bio_ilora`：主模型及六个受支持的消融变体。
2. `02_llm_bio_lora`：独立的 LLM Bio-LoRA 控制实验。
3. `03_strong_baselines`：传统模型、离线嵌入和结构基线。

旧 PI-KAG-Net 与被删除的 graph-required / edge-contrast 模型不在当前
执行路径中，统一归档于 `old_code/model/`。
