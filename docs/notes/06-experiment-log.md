# 笔记 06：Phase 2–4 实验执行日志与结果追踪

本文件持续记录 [05-experiment-plan.md](./05-experiment-plan.md) 中 **Phase 2（渐进式消融）**、**Phase 3（Nested Impression Subset 小样本缩减）** 与 **Phase 4（最终冻结评测 `E1` / `E2`）** 的作业编号、配置、验证指标、按 **Reader** 聚类 95% 配对 Bootstrap 区间及模型选择决策。

- **对应分支**：`feat/phase2-4-experiments`（Draft PR #3）
- **事前预期基线**：[docs/preregistration.md](../preregistration.md)
- **数据隔离红线**：
  - **Development Test Split (`test`)**（2019-11-14）在 Step 2.4 方案锁定前严禁读取或评测；
  - **Mixed Holdout (`E1`)** 与 **Cold-Start Holdout (`E2`)**（`data/MINDsmall/dev/`）在 Phase 4 彻底冻结前严禁读取任何文件。

---

## 阶段总览清单

- [x] **Phase 2 — Step 2.1**：结构升级消融（`M0` → `M1` → `M2-mean` / `M2-target_attn`，固定冻结 MiniLM，评测于 **Validation Split (`val`)**）
- [x] **Phase 2 — Step 2.2**：多源特征与知识图谱叠加（`M3` → `M4` → `M5` 及无 `subcat` 实体消融，按事前准入规则锁定 **`M_static*`**）
- [ ] **Phase 2 — Step 2.3**：预训练低秩微调与替代解释对照（`M6-lora` 秩 $r$ / 权重衰减 $\lambda$ 扫描、`M6-adapter` 等参数量对照、`M7-llm` 强底座对照）
- [ ] **Phase 2 — Step 2.4**：`full` vs `last5` 对比、**Seen Reader** / **Unseen Reader** 与 **Reading History** 长度桶分层、锁定最终方案并执行 **Development Test Split (`test`)** 一次性时间外推确认
- [ ] **Phase 3**：**Nested Impression Subset**（`15%` / `35%` / `100%` × 3 随机种子 `20261208/20261209/20261210`）未调整退化曲线与小样本针对性收缩调整前后对比
- [ ] **Phase 4**：冻结最终方案，首次一次性评测 **Mixed Holdout (`E1`)** 与 **Cold-Start Holdout (`E2`)**，对照事前预期并归档报告图表与代码附录

---

## 关键工程诊断记录

1. **`NewsFusion` 初始化尺度修复（`73b3ad2`）**：首轮试跑发现 `cat_emb`、`subcat_emb` 默认 `N(0, 1)`（行范数 ~15）与 `title_len_proj`（`std ≈ 0.58`）初始幅值远大于单位范数文本经 `text_proj` 后的输出（行范数 ~0.5），导致叠加 265 维 `subcat_emb` 后淹没文本语义（`M3` 异常跌至 `0.3897`）。将辅助嵌入与标题长度投影初始化对齐至 `std=0.02`、文本/实体投影对齐至 `1/sqrt(d_model)` 后，`M3`/`M4` 立即恢复至 `0.399–0.407`。
2. **`M1` 线性 Listwise 学习率稳定（`73b3ad2`）**：`lr_head=5e-3` 在线性 Listwise 下第 2 轮震荡过冲；调至 `1e-3` 后平稳收敛并显著超越 `M0` 的 AUC（`+0.0092`）。
3. **CLI 科学计数法浮点解析修复（`cecbfa4`）**：修复 PyYAML 1.1 将 `--override lr_head=5e-4` 误判为字符串的问题。

---

## Phase 2：Problem 2 渐进式单变量消融（Validation Split `val`）

> 全部运行均在 **Train Split (`train`)**（2019-11-09 ~ 11-12，19,321 次 **Impression**）拟合，在 **Validation Split (`val`)**（2019-11-13，6,327 次 **Impression**）上以展示等权 **nDCG@10** 为主选模指标，配对区间为 2,000 次按 **Reader** 聚类 Bootstrap 95% 区间。

### Step 2.1：结构升级（`M0` → `M1` → `M2`）

| 实验 ID | LSF Job | 可训练参数 | AUC | MRR | nDCG@5 | nDCG@10 | ΔnDCG@10（vs 参照，95% CI） | 说明 |
| :--- | :---: | ---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `baseline` (`ridge_interaction`) | — | — | 0.6578 | 0.3102 | 0.3338 | 0.3933 | — | Problem 1 归档基线 |
| `M0` (`m0_linear_bce`) | `453960` | 788 | 0.6448 | 0.3082 | 0.3341 | 0.3889 | `-0.0044 [-0.0087, -0.0003]` vs ridge | 线性 BCE 复现 |
| `M1` (`m1_linear_listwise`) | `453967` | 788 | 0.6540 | 0.3111 | 0.3348 | 0.3921 | `+0.0031 [-0.0019, +0.0084]` vs `M0`（AUC 显著 `+0.0092 [+0.0038, +0.0148]`） | Listwise 稳健正收益 |
| **`M2-mean` (`m2_neural_mean`)** | `453973` | **136,961** | **0.6778** | **0.3240** | **0.3508** | **0.4081** | **`+0.0161 [+0.0101, +0.0223]` vs `M1`** | 神经双塔 + 均值池化大幅领跑 |
| `M2` (`m2_target_attn`) | `453968` | 399,105 | 0.6686 | 0.3168 | 0.3422 | 0.4000 | `-0.0081 [-0.0138, -0.0026]` vs `M2-mean` | 262K 无残差注意力参数过拟合 |
| `M2-reg` (`m2_target_attn_reg`) | `453976` | 399,105 | 0.6695 | 0.3175 | 0.3440 | 0.4025 | `+0.0025` vs `M2`（仍弱于 `M2-mean`） | 强正则（`dropout=0.25, wd=0.05, lr=5e-4`）缓解但未反超 |

- **Step 2.1 实证检验结论（对照 H1）**：
  - **H1.1 证实**：切换为全候选多正例软目标 Listwise 交叉熵（`M1` vs `M0`）显著提升 AUC（`+0.0092`）并改善全部 4 项指标；
  - **H1.2 证伪并揭示机制**：无残差 4 头 Target Attention 新引入 262K 自由投影参数（占总参数 66%），在 19,321 次展示规模下迅速过拟合训练新闻分布，无论默认正则（`0.4000`）还是强正则（`0.4025`）均显著弱于共享语义空间、零额外聚合参数的 `M2-mean`（`0.4081`）。

### Step 2.2：多源特征与知识图谱叠加（`M3` → `M4` → `M5`）

| 实验 ID | LSF Job | 聚合 / 正则 | 可训练参数 | AUC | MRR | nDCG@5 | nDCG@10 | 关键配对检验（95% CI） |
| :--- | :---: | :--- | ---: | :---: | :---: | :---: | :---: | :--- |
| `M3` (`m3_subcat_reg`) | `453977` | `target_attn` + 强正则 | 459,777 | 0.6724 | 0.3233 | 0.3497 | 0.4066 | vs `M2-reg`: nDCG@10 `+0.0041 [-0.0008, +0.0092]`，MRR 显著 `+0.0058 [+0.0005, +0.0109]` |
| `M4` (`m4_entity_reg`) | `453978` | `target_attn` + 强正则 | 609,798 | 0.6701 | 0.3204 | 0.3467 | 0.4031 | vs `M3-reg`: `-0.0035 [-0.0083, +0.0015]` |
| `M5` (`m5_relation_reg`) | `453985` | `target_attn` + 强正则 | 611,416 | 0.6701 | 0.3210 | 0.3476 | 0.4035 | vs `M4-reg`: `+0.0004 [-0.0005, +0.0014]`（不显著） |
| `M2-mean-reg` | `453981` | `mean` + 强正则 | 136,961 | 0.6764 | 0.3227 | 0.3490 | 0.4062 | 统一强正则对照 |
| `M3-mean-reg` (`+subcat`) | `453982` | `mean` + 强正则 | 197,633 | 0.6625 | 0.3174 | 0.3439 | 0.4020 | 265 维冷门子类别嵌入在 `mean` 上过拟合 |
| `M4-mean-reg` (`+subcat+ent`) | `453983` | `mean` + 强正则 | 347,654 | 0.6659 | 0.3216 | 0.3460 | 0.4044 | 在 `M3-mean-reg` 上回升 `+0.0024` |
| `M5-mean-reg` (`+rel`) | `453984` | `mean` + 强正则 | 349,272 | 0.6687 | 0.3224 | 0.3476 | 0.4037 | vs `M4-mean-reg`: `-0.0007 [-0.0044, +0.0030]`（不显著） |
| **`M_static*` (`m2_mean_entity_only`)** | `453986` | `mean` + **Entity KG（无 subcat）** | **286,982** | **0.6751** | **0.3283** | **0.3530** | **0.4118** | **vs `M2-mean-reg`: nDCG@10 显著 `+0.0056 [+0.0008, +0.0105]`, MRR 显著 `+0.0056 [+0.0007, +0.0106]`；vs `ridge_interaction`: `+0.0185 [+0.0124, +0.0243]`** |
| `m2_mean_entity_rel_only` | `453989` | `M_static*` + Relation | 288,600 | 0.6750 | 0.3277 | 0.3535 | 0.4114 | vs `M_static*`: `-0.0004 [-0.0013, +0.0005]`（不显著） |

- **`M_static*` 锁定结论（严格遵循 H2.2 事前准入规则）**：
  1. 去除从零训练易过拟合冷启动新闻的 265 维 `subcat_emb`，保留预训练外部先验 **Entity KG**（`entity_embedding.vec` 门控融合 + 实体相似度 + 全量 `WikidataId` 精确重合）在 `mean` 双塔上取得最高验证表现 **`val_ndcg10 = 0.4118`**（`MRR = 0.3283`, `nDCG@5 = 0.3530`），较 `M2-mean-reg` 与 Problem 1 基线均达到 95% 统计显著；
  2. **Implicit 1-Hop Relation** 在全部三组独立对照（`+0.0004` / `-0.0007` / `-0.0004`）中 95% CI 均跨零，严格按事前准入规则排除，锁定 **`M_static* = m2_mean_entity_only`** 进入 Step 2.3。

### Step 2.3：预训练语言模型微调与替代解释检验（`M6` / `M7`）

| 实验 ID | LSF Job | 底座 / 约束（$r$, $\lambda$） | 可训练参数 | AUC | MRR | nDCG@5 | nDCG@10 | ΔnDCG@10（vs `M_static*`，95% CI） | 状态 |
| :--- | :---: | :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `M6-adapter` (`m6_adapter_ent_r8`) | `453991` | 冻结 MiniLM + 等参 Adapter (`r=8`, `M_static*`) | 360,710 | 0.6722 | 0.3251 | 0.3506 | 0.4083 | `-0.0035 [-0.0083, +0.0012]` | 已完成 |
| `M6-lora` (`m6_lora_r4`) | `453987` | MiniLM LoRA `r=4` (`M2-mean`) | 173,825 | — | — | — | — | — | 运行中（ep1: 0.3957） |
| `M6-lora` (`m6_lora_r8`) | `453988` | MiniLM LoRA `r=8` (`M2-mean`) | 210,689 | — | — | — | — | — | 运行中（ep1: 0.4033） |
| `M6-lora` (`m6_lora_ent_r8`) | `453990` | MiniLM LoRA `r=8` (`M_static*`) | 360,710 | — | — | — | — | — | 运行中（ep1: 0.3975） |
| `M6-lora` (`m6_lora_ent_r16`) | `453993` | MiniLM LoRA `r=16` (`M_static*`) | 434,438 | — | — | — | — | — | 运行中 |
| `M7-llm` (`m7_qwen3_emb_ent_r8`) | `453992` | `Qwen3-Embedding-0.6B` LoRA `r=8` (`M_static*`) | — | — | — | — | — | — | 运行中 |

### Step 2.4：`full` vs `last5`、分层检验与 Development Test Split (`test`)

- 待 Step 2.3 完成后执行。

---

## Phase 3：Problem 3 训练样本量缩减（Nested Impression Subset）

- 待 Phase 2 完成后在 `train_fraction ∈ {0.15, 0.35, 1.0}` × 3 随机种子上执行。

---

## Phase 4：最终冻结评测（Mixed Holdout `E1` / Cold-Start Holdout `E2`）

- 待 Phase 2–3 全部结论与超参数彻底冻结后执行。
