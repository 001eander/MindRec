# 笔记 03：模型选型调研——Kaggle FT-GPT / FT-Transformer 评估与 Bi-Encoder + LoRA 路线

本文记录针对 Kaggle Playground 近期热门的表格 Transformer / GPT 方案的调研结论，评估其在本任务中的适用性，并明确利用预训练模型与集群 GPU 算力的正确落地路线。

---

## 1. Kaggle Playground 的 “FT-GPT” / FT-Transformer 是什么？

调研 Kaggle Playground（特别是 Season 6 的 S6E10、S6E11 等前排与冠军方案）后，相关思路主要分为两类：

1. **GPT-FT / Tabular GPT（Row-as-Text，俗称 Detective / Storyteller / Target-First GPT）**：
   - 将表格的每一行序列化成自然语言句子（如 `col1 is val1, col2 is val2...`），直接微调 GPT-2 等因果语言模型；
   - **Detective** 把目标标签放句尾预测 $P(y \mid x)$；**Storyteller / Target-First** 把标签放句首，结合随机打乱列顺序与贝叶斯规则反推概率；
   - 在 Kaggle Playground 上常作为 GBDT 之外的正交多样性基模型用于 Stacking。
2. **FT-Transformer / Q-FT（Feature Tokenizer + Transformer）**：
   - 为表格的每一列数值/类别特征分别构造一个 Feature Tokenizer，映射为固定维度向量（token），再通过多头自注意力捕捉列间高阶交互。

---

## 2. 为什么不适合直接照搬到 MIND-small 新闻排序？

| 维度 | Kaggle Playground 表格场景 | 本项目 MIND-small 新闻排序场景 |
| :--- | :--- | :--- |
| **数据形态** | 十几～几十列低维异构表格，且多为深度学习生成器产生的**合成数据** | **384 维稠密语义向量 + 变长历史新闻序列（1～386 篇）+ 变长候选集合（2～295 篇）**的真实用户行为 |
| **Token 化合理性** | 每列独立有语义，列数少，Self-Attention 复杂度 $O(C^2)$ 可控 | 若把 384/786 维单个标量坐标当 token，复杂度高达 $O(786^2)$ 且单维坐标无独立语义 |
| **Row-as-Text 开销** | 单行文本短、用于一次性打榜集成 | 训练集有 68.8 万条候选，且 Problem 2 & 3 需跑 **15～30 组**严格对照与 15%/35%/100% 重训；将几十篇历史标题 + 候选标题拼成 Cross-Encoder 长文本既慢又会爆上下文窗口，且绕开了老师提供的 384 维向量 |
| **高维统计与小样本** | 侧重极致集成冲榜 | 课程要求**可量化的高维约束**与**小样本（15%，仅 2,898 次展示）下的过拟合分析**；黑盒重参数模型在 15% 数据上极易过拟合且难以清晰解释 |

---

## 3. 正确的预训练微调与注意力落地路线

### 3.1 架构选择：Bi-Encoder + LoRA，而非 Cross-Encoder

如果希望**真正微调预训练语言模型 / 小型 LLM**，正确方式是 **Bi-Encoder（独立新闻编码器）+ LoRA 低秩微调**：

- **计算优势**：新闻编码器只编码**单篇新闻**（`[category] [subcategory] title [SEP] abstract`）。整个训练集去重后仅约 **2 万篇新闻**（而非 68.8 万条重复文本对）；每个 batch 内对出现的历史与候选新闻**去重编码**，速度比 Cross-Encoder 快一个数量级，且轻松支持上百篇完整历史。
- **底座选择建议**：
  1. **核心控制变量底座：`sentence-transformers/all-MiniLM-L6-v2`（22M）+ LoRA**——老师给的 `news_embedding.npy` 正是它冻结生成的，因此 `LoRA rank r = 0` 严格等价于冻结原始向量，能极其干净地验证“同一预训练底座：冻结 vs 低秩微调”的真实增益；
  2. **强预训练 LLM / 编码器升级对照**：如 **`Qwen2.5-0.5B` / `Qwen3-Embedding-0.6B` / `DeBERTa-v3-small/base` / `BGE-base`** + LoRA，用来分离“底座升级红利”与“任务微调红利”。

### 3.2 注意力机制加在哪里？

不是加在“特征列”上，而是加在**“读者历史新闻序列”**上：

- **Candidate-Aware Target Attention（类似 DIN）**：把读者历史每篇新闻的表征当作 Key/Value，用**当前候选新闻表征作为 Query** 动态加权聚合历史，解决多兴趣被均值抹平的痛点，且天然适配 `full` 与 `last-5` 两种历史设置；
- **Multi-Head Self-Attention（类似 NRMS）**：可选作为对照或 Problem 4 经典论文复现目标。

---

## 4. 集群 GPU 算力条件与工程约束

根据本地 LSF 集群配置（`gpu` 队列，最长运行 150 小时）：

- **可用主力卡型**：
  - **V100S 32G**（`gpu01–06`, `gpu11–12`，每节点 4 卡）—— 精度使用 **`fp16`**（V100S 不支持原生 `bf16`）；
  - **L20 48G**（`gpu14–18`，每节点 5–8 卡）—— 原生支持 **`bf16`**，显存大，非常适合 LoRA 微调小型 LLM；
  - **A100 40G**（`gpu13`，4 卡）—— 同样支持 `bf16`。
- **算力结论**：在 V100S 32G / L20 48G 上运行 Bi-Encoder + LoRA + 多模态图谱融合架构，完全支撑 Problem 2 & 3 的全套消融实验、多秩扫描与多随机种子 15%/35%/100% 重训。
- **使用规范**：所有环境验证、试跑与正式训练均通过 `bsub` 提交至 `gpu` 队列执行，不在登录节点跑计算；提前核实本地或共享目录的模型权重缓存情况（避免计算节点无外网导致下载失败）。
