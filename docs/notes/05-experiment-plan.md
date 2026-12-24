# 笔记 05：Problem 2 & 3 开发与渐进式消融实验计划

本计划遵循**“先完成统一模块化开发与验证 → 再按配置开关逐项加模块做严格单变量消融 → 最后执行 Problem 3 小样本分析与最终冻结评测”**的工程原则，确保所有对照共享同一套数据切分、随机种子、评测口径与统计检验管道，杜绝数据泄露与口径漂移。

---

## 总览路线图

```text
Phase 0: 集群/环境核查 & 事前预期冻结
   │
   ▼
Phase 1: 统一模块化框架开发 + 单元测试 + 单卡 Smoke Test（全部模块开关就绪）
   │
   ▼
Phase 2: Problem 2 渐进式加模块与消融（11/13 val）
   ├── Step 2.1 结构升级：M0(基线) → M1(+Listwise) → M2(+Target Attention)
   ├── Step 2.2 多源图谱：M2 → M3(+Subcategory) → M4(+Entity) → M5(+Relation)
   ├── Step 2.3 预训练微调：M6-lora(r扫描) vs M6-adapter(替代解释) → M7-llm(强底座对照)
   └── Step 2.4 full vs last-5 / seen vs unseen 分层检验 → 11/14 test 一次性确认
   │
   ▼
Phase 3: Problem 3 训练样本量缩减（15% / 35% / 100% × 3 随机种子，固定 11/13 验证集）
   ├── 沿用 Problem 2 模型（未调整）观察退化曲线与方差
   └── 小样本针对性调整（收缩 LoRA 秩 r / 退回冻结 / 强正则 / 图谱开关）前后对比
   │
   ▼
Phase 4: 彻底冻结方案 → 一次性评测 E1 & E2 → 导出图表与报告代码附录
```

---

## Phase 0：环境核查与事前预期冻结

1. **集群资源与依赖核查**
   - 在登录节点只读查询 LSF 空卡与配额（`busers`、`gpu-usage --free`）；
   - 通过 `bsub` 提交一个 5 分钟轻量探测作业，确认 GPU 节点上的 Python/PyTorch/CUDA/`transformers`/`peft` 环境，以及本地或共享目录已缓存的预训练权重（`all-MiniLM-L6-v2`、可选 `Qwen2.5-0.5B` / `DeBERTa-v3-small`），确认计算节点外网或离线加载方式。
2. **切分清单固化（严守数据纪律）**
   - 仅从 `sample_split.csv` 提取 `source=train, split=development`（31,697 次展示），固化三份 manifest（并与 `archive/baseline/audit/` 断言 100% ID 一致）：
     - `train`：2019-11-09 ~ 11-12（19,321 次展示）
     - `val`：2019-11-13（6,327 次展示）
     - `test`：2019-11-14（6,049 次展示，Phase 2.4 锁定前严禁读取其标签）
   - 生成并落盘 Problem 3 的嵌套整展示子集索引（`15%` = 2,898 次、`35%` = 6,762 次、`100%` = 19,321 次，固定 3 个随机种子 `20261208/20261209/20261210`，保证同种子下 $15\% \subset 35\% \subset 100\%$，并与 `archive/baseline/` 断言一致）。
   - **全程严禁打开 `data/MINDsmall/dev/` 下的行为标签或实体向量**，直到 Phase 4（仅用于最终评估集 `E1` 与 `E2`）。
3. **事前预期文档（Preregistration）**
   - 在跑第一组 Problem 2 验证实验之前，将对各模块增益、LoRA 秩 $r$ 曲线、`full` vs `last-5`、seen/unseen 分层以及 15%/35%/100% 退化与调整的预期书面记录并提交 git，满足 Problem 2.1“事先记录预期”要求。

---

## Phase 1：统一模块化代码框架开发（先开发完！）

在开展正式消融前，先完成一套**配置驱动（Config-driven）**的训练与评测代码库，所有实验仅通过 YAML / CLI 开关控制，不复制魔改脚本。

### 1.1 建议代码模块结构

```text
src/
├── data/
│   ├── loaders.py          # 严格解析 behaviors.tsv / news.tsv(QUOTE_NONE) / .npy / .vec(.strip)
│   ├── splits.py           # development 日切分与 Problem 3 嵌套整展示子集生成
│   ├── kg_features.py      # 实体聚合(Confidence加权 + has_ent掩码)、精确WikidataId重合、TransE关系词典准备
│   └── dataset.py          # Bi-Encoder 展示级 Dataset 与 batch 内去重新闻 CollateFn
├── models/
│   ├── text_encoder.py     # 支持 frozen_minilm / frozen_adapter(r) / lora_minilm(r) / lora_llm(r)
│   ├── news_fusion.py      # 文本 + category/subcategory + 门控实体融合
│   ├── reader_encoder.py   # 支持 mean 池化 vs Candidate-Aware Target Attention
│   ├── kg_matcher.py       # 实体连续相似度/Max + 精确实体重合 + TransE 隐式 1-hop 关系注意力
│   └── ranker.py           # 统一组合模型 + BCE / 全候选多正例软目标交叉熵 Loss（ADR-0002）
├── eval/
│   ├── metrics.py          # AUC(同分半分) / 多点击MRR / nDCG@5 / nDCG@10 / 确定性哈希破平
│   └── stats.py            # 分层统计(seen/unseen × 历史桶) + 按读者聚类 2000 次配对 Bootstrap CI
├── train.py                # 统一训练入口（支持 L20 bf16 / V100S fp16、离线全新闻缓存快速验证、断点保存）
└── evaluate.py             # 统一重载权重验证、导出预测与案例分析脚本
tests/
└── test_pipeline.py        # 单元测试（数据无泄露、截断方向、.vec维度、掩码清零、指标与baseline一致）
scripts/
└── run_job.sh              # 标准 LSF bsub 模板（支持按配置文件名提交）
```

### 1.2 核心配置开关清单（一处配置控制全部消融）

| 配置项 | 可选值 | 作用 |
| :--- | :--- | :--- |
| `scorer_type` | `linear_interaction` / `neural_biencoder` | 线性交互（`M0`/`M1` 对齐基线）vs 神经双塔（`M2+`） |
| `backbone` | `frozen_minilm` / `adapter_minilm` / `lora_minilm` / `lora_llm` | 控制文本编码器模式（LoRA 严格复用纯 `title + " " + abstract`，见 ADR-0001） |
| `lora_rank` | `0, 2, 4, 8, 16, 32` | 可量化低秩约束 $r$（Q/V 挂载；`adapter_minilm` 自动对齐等参数瓶颈维数） |
| `weight_decay` | `1e-4, 1e-3, 1e-2, 5e-2` | L2 权重衰减约束 $\lambda$（仅作用于非 bias/LN 参数） |
| `loss_type` | `bce` / `listwise` | 逐候选分类损失 vs 全候选多正例软目标交叉熵（见 ADR-0002） |
| `train_max_negatives` | `null` / `int` | 默认 `null` 全量候选；仅作大模型微调显存安全阀 |
| `history_agg` | `mean` / `target_attention` | 简单均值 vs 4 头缩放点积 Target Attention |
| `history_mode` | `full` / `last5` | 完整历史（默认不截断，可选 `train_max_history_len`）vs 末 5 条 `history[-5:]` |
| `use_subcat` | `false` / `true` | 是否启用 264 个细粒度子类别 |
| `use_entity` | `false` / `true` | 是否启用 `entity_embedding.vec` 门控融合 + 实体匹配 + 全量 `WikidataId` 精确重合 |
| `use_relation` | `false` / `true` | 是否启用 `relation_embedding.vec` Top-$m$（默认 $m=2$）TransE 隐式 1-hop 关系匹配 |
| `train_fraction` | `1.0` / `0.35` / `0.15` | Problem 3 整展示训练保留比例 |
| `subset_seed` | `20261208` / `20261209` / `20261210` | Problem 3 随机抽样种子 |

### 1.3 Phase 1 验收门槛（全部通过才进入 Phase 2）
- [x] **评测一致性检验**：用 `src/eval/metrics.py` 重算 `archive/baseline/runs/full384/validation_predictions.csv.gz`，4 项指标与已交付结果误差 `< 1e-12`；
- [x] **防泄露与边界单元测试**：验证 `val` / `test` 新闻不参与任何标准化或词表拟合、`train.py` 禁读 `test`/`E1`/`E2`、`evaluate.py` 需显式护栏参数、切分与 Problem 3 子集与 baseline 100% ID 一致、`history[-5:]` 截取右端、`.vec` 精确 100 维、`has_ent=0` 时实体/关系输出严格归零、`lora_minilm(r=0)` 与 `frozen_minilm` 等价；
- [x] **GPU Smoke Test**：提交 1 次 `bsub` 单卡小作业（10% 数据跑 1 epoch），确认 L20（`bf16`）或 V100S（`fp16`）显存、训练吞吐与离线全新闻缓存验证速度正常，日志与 checkpoint 落盘无误（已完成 `frozen_minilm + full KG` 作业 `453944` 与 `lora_minilm` 作业 `453945`）。

---

## Phase 2：Problem 2 渐进式加模块与消融实验

所有模型均在 **11/09–11/12 训练**、在 **11/13 验证集**上以 **nDCG@10 为主选模指标**（同时报告 AUC / MRR / nDCG@5 及按读者聚类的 95% 配对 Bootstrap 区间）。**每次只打开一个新模块**，确保每一点涨跌都归因清晰。

### Step 2.1：结构升级消融（底座保持冻结 MiniLM，速度极快）

| 实验 ID | 变更内容（相对上一行） | 关键开关 | 验证目标 |
| :---: | :--- | :--- | :--- |
| **`M0`** | 线性框架复现基线 | `linear_interaction`, `frozen_minilm`, `mean`, `bce`, 仅大类+标题长 | 对齐 baseline（nDCG@10 ~0.393），验证框架无 bug |
| **`M1`** | `+ Listwise Loss` | `linear_interaction`, `loss_type=listwise` | 严格单变量检验“展示内排序、展示等权”目标的纯收益 |
| **`M2`** | `+ Neural Bi-Encoder & Target Attention` | `neural_biencoder`, `history_agg=target_attention` | 检验神经融合与候选引导多头注意力缓解“多兴趣均值抹平”的收益（可辅以 `M2-mean` 拆解） |

### Step 2.2：多源数据与知识图谱逐步叠加（底座保持冻结 MiniLM）

| 实验 ID | 变更内容（相对上一行） | 关键开关 | 验证目标与准入规则 |
| :---: | :--- | :--- | :--- |
| **`M3`** | `+ Subcategory` | `use_subcat=true` | 检验 264 个细粒度子类别的边际增益 |
| **`M4`** | `+ Entity KG` | `use_entity=true` | 检验 `entity_embedding.vec` 门控融合 + 实体相似度 + 精确 `WikidataId` 重合的增益 |
| **`M5`** | `+ Relation KG` | `use_relation=true` | **独立检验** `relation_embedding.vec` TransE 隐式 1-hop 关系匹配的真实增益；若验证集配对 95% 区间未显著为正或增加噪声，则诚实记录该负/边界发现，后续主线以 `M4` 为准（记最佳静态特征组合为 **`M_static*`**） |

### Step 2.3：预训练语言模型 LoRA 低秩微调与替代解释检验

在 **`M_static*`** 基础上进入预训练微调核心实验：

| 实验 ID | 模型设置 | 可量化约束扫描 | 验证目标 |
| :---: | :--- | :--- | :--- |
| **`M6-lora`** | **LoRA 微调 `all-MiniLM-L6-v2`** | $r \in \{2, 4, 8, 16, 32\}$ × $\lambda$ 网格 | 考察同底座从冻结（$r=0$）到低秩微调的偏差-方差权衡曲线，定位最优秩 $r^*$ |
| **`M6-adapter`** | **冻结 MiniLM + 同等参数量特征 Adapter** | 与 `M6-lora(r*)` 参数量/瓶颈维数严格匹配 | **核心替代解释检验**：排除“性能提升仅来自参数增多/非线性增强”，验证 LoRA 是否真从原文提炼了新的点击语义 |
| **`M7-llm`** | **换强预训练 LLM 底座**（优先 `Qwen3-Embedding-0.6B`，次选 `Qwen2.5-0.5B`）+ LoRA | 扫描代表性秩（如 $r \in \{4, 8, 16\}$） | 考察更强预训练先验的天花板与微调性价比 |

### Step 2.4：历史长度、读者分层与 11/14 `test` 检验（完成 Problem 2.2 & 2.3）

1. **`full` vs `last-5` 系统对比**：选取 4–5 个关键里程碑模型（`M0`、`M2`、`M_static*`、`M6-lora(r*)`、`M7-llm`），在完全相同的训练协议下跑 `history_mode=last5`，对比完整历史与末 5 条历史在不同架构下的差异（检验 Target Attention 是否放大了完整历史的多兴趣优势）。
2. **读者分层与不确定性报告**：按 **训练见过读者（seen） vs 未见读者（unseen）** 及历史长度桶（空 / 1–5 / ≥6）分别报告 4 项指标与按读者聚类 Bootstrap 95% 区间，重点排查 LoRA/LLM 微调是否对未见读者产生过拟合。
3. **锁定最终方案 + 11/14 `test` 一次性检验**：基于 11/13 `val` 与分层泛化表现综合定型最终方案，在未参与调参的 **2019-11-14 `test`（6,049 次展示）** 上执行一次性时间外推检验，同时抽取典型成功/失败案例（特别是实体/关系模块发挥作用的案例）。

---

## Phase 3：Problem 3 训练样本量缩减实验（15% / 35% / 100%）

固定 **11/13 `val`**，使用 Phase 0 固化的 **3 组嵌套整展示随机种子**，对每个子集重新拟合全部模型与统计量：

1. **第一轮：不调整方法（检验原模型选择在小样本下是否依然合理）**
   - 在 `15%`（2,898 次）、`35%`（6,762 次）、`100%`（19,321 次）上重跑：
     - Problem 2 选出的最终方案（如 `M6-lora(r*)` / `M7-llm`）；
     - 主要静态参照（`M_static*` 冻结底座、`M0` 简单基线）。
   - 汇总 3 个随机种子的均值与波动范围，画 **Sample Fraction → nDCG@10 / AUC 学习曲线**，检查高复杂度微调模型在 15% 数据下是否被冻结/低维模型反超或方差剧增。
2. **第二轮：针对小样本调整方法（前后对比）**
   - 在 15% 与 35% 数据上系统测试以下可量化收缩调整：
     - **秩收缩**：将 LoRA 秩 $r^*$ 下调（如 $r=16 \to r=2/4$，或退回 $r=0$ 冻结 + 低秩适配）；
     - **正则加强**：提高 Weight Decay $\lambda$ 与 Dropout；
     - **图谱先验检验**：对比 15% 数据下保留 vs 关闭 `entity`/`relation` 模块，回答外部知识图谱在极小样本下是“提供先验降方差”还是“增加参数过拟合”。
   - 对比“未调整（沿用 100% 最优配置）”与“小样本调整后”在 15% / 35% 上的配对指标提升，形成 Problem 3 最终结论。

---

## Phase 4：最终冻结评测（E1 / E2）与交付归档

1. **一次性评测 `E1` 与 `E2`**：在 Problem 1–3 全部结论、模型结构与超参数彻底冻结后，首次加载 `dev/` 数据包（`dev/behaviors.tsv`、`dev/news.tsv`、`dev/entity_embedding.vec`、`dev/relation_embedding.vec`），分别评测：
   - **`E1`**（14,749 次展示，含 11.91% 开发期 Seen Reader + 88.09% Unseen Reader）；
   - **`E2`**（14,528 次展示，100% 纯冷启动 Unseen Reader）。
2. **与事前预期对照**：检验 `E1` 与 `E2` 的差距是否符合我们在 Problem 2.3 中对跨读者泛化的预测。
3. **产物与复现归档**：整理所有消融总表、分层表、学习曲线图、案例表以及完整可复制粘贴的代码附录，确保报告符合 20 页上限与评分规范。
