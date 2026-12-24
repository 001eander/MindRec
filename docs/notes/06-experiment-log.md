# 笔记 06：Phase 2–4 实验执行日志与结果追踪

本文件用于持续记录 [docs/notes/05-experiment-plan.md](../notes/05-experiment-plan.md) 中 **Phase 2（渐进式消融）**、**Phase 3（Nested Impression Subset 小样本缩减）** 与 **Phase 4（最终冻结评测 `E1` / `E2`）** 的运行编号、配置、验证指标、按 **Reader** 聚类 95% 配对 Bootstrap 区间及关键模型选择决策。

- **对应分支**：`feat/phase2-4-experiments`
- **事前预期基线**：[docs/preregistration.md](../preregistration.md)
- **数据隔离红线**：
  - **Development Test Split (`test`)**（2019-11-14）在 Step 2.4 方案锁定前严禁读取或评测；
  - **Mixed Holdout (`E1`)** 与 **Cold-Start Holdout (`E2`)**（`data/MINDsmall/dev/`）在 Phase 4 彻底冻结前严禁读取任何文件。

---

## 阶段总览清单

- [ ] **Phase 2 — Step 2.1**：结构升级消融（`M0` → `M1` → `M2`，固定冻结 MiniLM，评测于 **Validation Split (`val`)**）
- [ ] **Phase 2 — Step 2.2**：多源特征与知识图谱叠加（`M3` → `M4` → `M5`，按事前准入规则锁定 **`M_static*`**）
- [ ] **Phase 2 — Step 2.3**：预训练低秩微调与替代解释对照（`M6-lora` 秩 $r$ / 权重衰减 $\lambda$ 扫描、`M6-adapter` 等参数量对照、`M7-llm` 强底座对照）
- [ ] **Phase 2 — Step 2.4**：`full` vs `last5` 对比、**Seen Reader** / **Unseen Reader** 与 **Reading History** 长度桶分层、锁定最终方案并执行 **Development Test Split (`test`)** 一次性时间外推确认
- [ ] **Phase 3**：**Nested Impression Subset**（`15%` / `35%` / `100%` × 3 随机种子 `20261208/20261209/20261210`）未调整退化曲线与小样本针对性收缩调整前后对比
- [ ] **Phase 4**：冻结最终方案，首次一次性评测 **Mixed Holdout (`E1`)** 与 **Cold-Start Holdout (`E2`)**，对照事前预期并归档报告图表与代码附录

---

## Phase 2：Problem 2 渐进式单变量消融（Validation Split `val`）

> 全部运行均在 **Train Split (`train`)**（2019-11-09 ~ 11-12，19,321 次 **Impression**）拟合，在 **Validation Split (`val`)**（2019-11-13，6,327 次 **Impression**）上以展示等权 **nDCG@10** 为主选模指标。

### Step 2.1：结构升级（`M0` → `M1` → `M2`）

| 实验 ID | LSF Job | 配置文件 | AUC | MRR | nDCG@5 | nDCG@10 | ΔnDCG@10（vs 上一步，95% CI） | 状态 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline` (`ridge_interaction`) | — | 归档基线 | 0.6194 | 0.2899 | 0.3177 | 0.3933 | — | 参考基准 |
| `M0` | — | `configs/m0_baseline.yaml` | — | — | — | — | — | 待运行 |
| `M1` | — | `configs/m1_listwise.yaml` | — | — | — | — | — | 待运行 |
| `M2` | — | `configs/m2_target_attn.yaml` | — | — | — | — | — | 待运行 |

### Step 2.2：多源特征与知识图谱叠加（`M3` → `M4` → `M5`）

| 实验 ID | LSF Job | 配置文件 | AUC | MRR | nDCG@5 | nDCG@10 | ΔnDCG@10（vs 上一步，95% CI） | 状态 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `M3` (`+Subcategory`) | — | `configs/m3_subcat.yaml` | — | — | — | — | — | 待运行 |
| `M4` (`+Entity KG`) | — | `configs/m4_entity.yaml` | — | — | — | — | — | 待运行 |
| `M5` (`+Implicit 1-Hop Relation`) | — | `configs/m5_relation.yaml` | — | — | — | — | — | 待运行 |

- **`M_static*` 锁定结论**：待 Step 2.2 完成后按 [docs/preregistration.md](../preregistration.md) 准入规则记录。

### Step 2.3：预训练语言模型微调与替代解释检验（`M6` / `M7`）

| 实验 ID | LSF Job | 底座 / 约束（$r$, $\lambda$） | AUC | MRR | nDCG@5 | nDCG@10 | ΔnDCG@10（vs `M_static*`，95% CI） | 状态 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `M6-lora` | — | `all-MiniLM-L6-v2` LoRA 扫描 | — | — | — | — | — | 待运行 |
| `M6-adapter` | — | 冻结 MiniLM + 等参 Adapter | — | — | — | — | — | 待运行 |
| `M7-llm` | — | `Qwen3-Embedding-0.6B` LoRA 扫描 | — | — | — | — | — | 待运行 |

### Step 2.4：`full` vs `last5`、分层检验与 Development Test Split (`test`)

- **`full` vs `last5` 对比**：待完成（覆盖 `M0`、`M2`、`M_static*`、`M6-lora(r*)`、`M7-llm`）。
- **Seen Reader / Unseen Reader × Reading History 长度桶分层**：待完成。
- **Development Test Split (`test`) 一次性确认**：待选模冻结后执行。

---

## Phase 3：Problem 3 训练样本量缩减（Nested Impression Subset）

> 固定 **Validation Split (`val`)**，在 `train_fraction ∈ {0.15, 0.35, 1.0}` × `subset_seed ∈ {20261208, 20261209, 20261210}` 上评估未调整模型与小样本针对性收缩调整后的对比。

- **第一轮（未调整模型退化曲线）**：待运行。
- **第二轮（小样本针对性收缩调整：秩收缩 / 强正则 / 图谱开关）**：待运行。

---

## Phase 4：最终冻结评测（Mixed Holdout `E1` / Cold-Start Holdout `E2`）

> 严格禁止在 Problem 1–3 全部结论与超参数冻结前触碰 `data/MINDsmall/dev/`。

- **冻结方案配置与 Checkpoint**：待 Phase 2–3 完成后锁定。
- **Mixed Holdout (`E1`)（14,749 次 Impression）**：待评测。
- **Cold-Start Holdout (`E2`)（14,528 次 Impression）**：待评测。
