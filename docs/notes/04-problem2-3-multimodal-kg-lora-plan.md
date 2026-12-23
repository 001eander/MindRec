# 笔记 04：Problem 2 & 3 全模态方案设计——LoRA 微调与实体/关系知识图谱融合

本文整理针对 Problem 2 与 Problem 3 的完整算法方案，目标是在**充分吃透仓库全部数据**（文本、类别/子类、384 维语义向量、100 维实体向量、100 维关系向量、完整历史与展示结构）的同时，**利用预训练模型 LoRA 微调**，并紧扣《高维数据分析》的可量化约束与小样本稳定性主线。

---

## 1. 全模态统一架构总览

```text
[单篇新闻输入]
 ├── 文本 (title + abstract + cat/subcat) ──▶ 预训练语言模型 + LoRA (秩 r 约束) ──▶ e_text
 ├── 结构化类别 (category 17 + subcat 264) ──▶ Embedding ──────────────────────────▶ e_cat
 └── 知识图谱实体 (entity_embedding.vec) ────▶ 置信度加权聚合 + 门控融合 ──────────▶ e_ent
                                                        │
                     ┌──────────────────────────────────┴───────────────────────────┐
                     ▼                                                              ▼
     [多模态融合新闻表征 e_news]                                       [显式图谱交互分支]
     (文本 + 类别 + 门控实体)                                     ├── 精确 WikidataId 实体重合
                     │                                            ├── 实体向量 Target Attention / Max
                     ▼                                            └── TransE 隐式 1-hop 关系匹配
     [候选引导历史注意力 Target Attention]                            (利用 relation_embedding.vec)
     用候选 e_news 当 Query 去 attend 历史序列                                      │
     (天然支持 full 与 last-5，不抹平多兴趣)                                        │
                     │                                                              │
                     └──────────────────────────┬───────────────────────────────────┘
                                                ▼
                                   [融合打分头 → 展示内排序分数]
                                   训练损失：展示内 Listwise Loss (InfoNCE / Cross-Entropy)
```

---

## 2. 知识图谱实体向量（`entity_embedding.vec`）接入设计

`entity_embedding.vec` 提供 100 维 TransE 实体向量，覆盖 `train/news.tsv` 中 **86.32%** 的新闻，但有 **13.68%** 的新闻不含任何带向量的实体。

### 2.1 新闻级实体聚合与缺失处理
1. 从 `title_entities` 与 `abstract_entities` 提取 `WikidataId` 及 `Confidence`；
2. 查出对应的 100 维 TransE 向量，按置信度加权平均（可对标题实体赋予更高权重，如标题 ×1.0、摘要 ×0.5，或使用轻量 Attention Pooling）；
3. 原始 TransE 向量非单位向量（L2 范数 0.25–1.00），聚合后做 L2 单位化或 `LayerNorm`；
4. 保留二值掩码 `has_ent` $\in \{0, 1\}$，无实体时向量置零。

### 2.2 双通道融合（防止被 384 维文本稀释）
- **通道 1：新闻级门控融合（Gated Fusion）**
  $$e_{\text{news}} = \text{LayerNorm}\Big(W_t e_{\text{text}} + \text{has\_ent} \cdot g \odot (W_e e_{\text{ent}}) + e_{\text{cat}} + e_{\text{subcat}}\Big)$$
  其中门控 $g = \sigma(W_g [e_{\text{text}}; e_{\text{ent}}])$。当 `has_ent = 0` 时实体分支自动关闭，不污染无实体新闻。
- **通道 2：显式“历史实体 ↔ 候选实体”直接匹配**
  1. **连续实体空间匹配**：用候选实体向量对历史实体序列算注意力加权均值与最大值（Max 相似度可敏锐抓住用户历史中哪怕单篇强相关的实体）；
  2. **离散精确 `WikidataId` 重合**：候选新闻与用户历史命中同一 `WikidataId` 的个数、占比、以及是否在末 5 条历史中出现——不依赖 `user_id`，在纯冷启动测试集 `E2` 上完全泛化。

---

## 3. 知识图谱关系向量（`relation_embedding.vec`）的无三元组利用方案

MIND-small 提供了 1,091 个 100 维关系向量 $R \in \mathbb{R}^{1091 \times 100}$，但未附带 `(h, r, t)` 三元组文件。利用 TransE 的核心几何性质：

$$\mathbf{h} + \mathbf{r}_k \approx \mathbf{t} \quad \Longleftrightarrow \quad \mathbf{t} - \mathbf{h} \approx \mathbf{r}_k$$

设计**隐式 1-hop 关系匹配模块（Implicit TransE Relation Matching）**，专门捕捉实体余弦相似度抓不住的**跨类型关联**（如“球员 → 球队”、“演员 → 参演电影”）：

1. **构造实体位移**：对用户历史实体向量 $\mathbf{e}_h$ 和候选实体向量 $\mathbf{e}_c$，计算正反双向位移 $\Delta_+ = \mathbf{e}_c - \mathbf{e}_h$、$\Delta_- = \mathbf{e}_h - \mathbf{e}_c$（为减少多实体均值模糊，可优先取每篇新闻高置信度 top-$m$ 实体对匹配后取 max，或与新闻级均值版本做对照）；
2. **关系词典注意力（Relation Memory Bank Attention）**：将 $R \in \mathbb{R}^{1091 \times 100}$ 作为关系词典，计算位移与全部关系的软匹配：
   $$w = \text{softmax}\left(\frac{\Delta \cdot R^\top}{\tau}\right) \in \mathbb{R}^{1091}, \qquad \mathbf{r}_{\text{inferred}} = w R \in \mathbb{R}^{100}$$
3. **输出 3 路信号送入打分头**（无实体对时用掩码置零）：
   - **最大 1-hop 关系契合度**：$\max_k \cos(\Delta, \mathbf{r}_k)$；
   - **最小 TransE 重构残差**：$-\min_k \|\mathbf{e}_h + \mathbf{r}_k - \mathbf{e}_c\|_2$；
   - **推断关系表征 $\mathbf{r}_{\text{inferred}}$** 的低维投影（让模型学习哪类隐含关系转移更容易引发点击）。

> **科学检验原则**：TransE 属于近似空间，无三元组隐式推断可能存在噪声，因此在 Problem 2 中必须将 `relation_embedding` 作为**独立消融项**（`+ Entity` vs `+ Entity + Relation`）客观检验——若有效则是强创新点，若收益微弱或在小样本下增大方差，则如实报告边界结论并按验证证据决定最终方案取舍。

---

## 4. Problem 2 实验设计（围绕可量化约束与替代解释）

### 4.1 拟学习/修改的对象与可量化约束
- **拟学习/修改的对象**：预训练语言模型的新闻表征空间（任务适配微调）、多源知识融合（子类 + 实体 + 隐式关系）、候选引导历史注意力聚合（Target Attention）与展示内 Listwise 排序目标。
- **可量化高维约束**：
  - **LoRA 低秩约束**：$r \in \{0\text{ (冻结)}, 2, 4, 8, 16, 32\}$（精确对应低秩更新维度与可训练参数量）；
  - **权重正则化约束**：Weight Decay $\lambda$（以及融合头/关系投影的 L2 惩罚与 Dropout）。

### 4.2 递进消融与替代解释对照表

| 模型编号 | 配置 | 用于区分的科学问题 / 替代解释 |
| :--- | :--- | :--- |
| **`M0`** | 冻结 MiniLM + 历史均值 + BCE（Baseline 口径） | 初始参照基准 |
| **`M1`** | 冻结 MiniLM + Target Attention + Listwise Loss | 剥离**历史注意力聚合与展示内排序损失**的纯结构收益 |
| **`M2`** | `M1` + `subcategory` + `entity_embedding`（门控 + 实体匹配） | 检验**细粒度类别与知识图谱实体**的边际增益 |
| **`M3`** | `M2` + `relation_embedding`（TransE 隐式 1-hop 关系匹配） | 独立检验**无三元组隐式关系匹配**的真实效果与噪声边界 |
| **`M4-adapter`** | 冻结 MiniLM + 与 LoRA 同参数量的特征适配器（Adapter）+ `M3` | **关键替代解释对照**：排除“变好只是因为参数变多/加了非线性”，验证微调是否真的从原文中提炼了新点击语义 |
| **`M4-lora(r)`** | **LoRA 微调 `all-MiniLM-L6-v2`**（扫 $r \in \{2, 4, 8, 16, 32\}$）+ `M3` | 在完全控制底座的前提下，系统考察低秩约束 $r$ 对偏差-方差的权衡 |
| **`M5-llm`** | **换更强预训练 LLM 底座**（如 `Qwen2.5-0.5B` / `DeBERTa-v3`）+ LoRA + `M3` | 考察更强预训练先验在新闻排序中的上限与算力/过拟合代价 |

### 4.3 Problem 2.2 必须报告的维度
- **历史长度对比**：完整历史（`full`） vs 仅末 5 条历史（`last-5`，取 `history[-5:]`）；
- **读者分层对比**：训练期出现过的读者（seen） vs 未出现过的读者（unseen），同时报告按读者聚类 Bootstrap 的 95% 不确定性区间；
- **较晚数据检验**：冻结模型选择后，在未参与调参的 **2019-11-14（6,049 次展示）** 上执行一次性时间外推检验。

---

## 5. Problem 3 实验设计（15% / 35% / 100% 训练样本量分析）

- **实验协议**：固定 Problem 2 的 11/13 验证集；在 11/09–11/12 训练集上以**一次展示为单位**按嵌套方式随机保留 **15%（2,898 次）、35%（6,762 次）、100%（19,321 次）**，建议跑多组随机种子（如 3 个种子）以量化抽样不确定性；每个子集重新拟合全部可学习参数与预处理统计量。
- **核心分析假设（高维统计主线）**：
  1. 当训练展示降至 35% 与 15% 时，高秩 LoRA（如 $r=16/32$）微调语言模型更容易过拟合训练期新闻分布，导致验证集掉点；
  2. **方法调整与对比**：随样本量减小，**收缩 LoRA 秩 $r$（如 $r=16 \to r=2$ 甚至退回冻结底座 $r=0$ + 强正则化低秩适配）并加大 Weight Decay**，对比调整前后的性能变化，验证“小样本下最优模型复杂度左移”；
  3. 同时观察外部预训练知识图谱分支（Entity + Relation）在 15% 小样本下究竟起到**注入先验抗过拟合**的作用，还是**增加参数方差**的作用。

---

## 6. 落地前检查与工程避坑清单

1. **与 Problem 1 队友对齐叙事**：Problem 2 要求“围绕第 1 题的问题”展开，需与 Problem 1 队友确认其结尾提出的模型选择问题能够自然引出“冻结语义表征任务适配 + 历史注意力聚合与多源图谱融合”。
2. **数据解析避坑**：
   - `news.tsv` 必须设置 `quoting=csv.QUOTE_NONE` 和 `keep_default_na=False`（防双引号吞列与空摘要变 `NaN`）；
   - `entity_embedding.vec` 与 `relation_embedding.vec` 每行末尾多一个 `\t`，必须先 `.strip()` 再 `.split('\t')`；
   - 开发与验证全程**严禁读取 `dev/` 下的任何标签或 `dev/entity_embedding.vec`**，仅在最终方案冻结后评估 `E1` 与 `E2`。
3. **下一步落地顺序**：先查集群空卡与本地/共享预训练权重缓存 → 写事前预期文档（Preregistered Expectations）→ 搭建统一 PyTorch 数据管线与评测脚本 → 按 `M0 → M5` 顺序提交 `bsub` 作业推进实验。
