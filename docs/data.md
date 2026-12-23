# MIND-small 数据说明、划分方式、嵌入与 EDA

本文档面向《高维数据分析》2026 秋季期末项目，系统记录本地 `data/` 目录的数据结构、逐列数据字典、两类预训练嵌入（384 维语义向量与 100 维知识图谱向量）、官方样本划分机制、`development` 开发集 EDA 发现以及 Python 读取避坑指南。

> **数据纪律声明**：本文档所有行为与点击统计**仅基于 `development` 开发集（`source=train, split=development`）**；对 `dev` 包及 `E1`、`E2` 仅核验文件结构、时间范围与用户重合度，**未读取或探索任何 `E1`/`E2` 点击标签**。

---

## 1. 目录结构与文件总览

```text
data/
├── MINDsmall/
│   ├── train/                      # 2019-11-09 ~ 2019-11-14（6 天）
│   │   ├── behaviors.tsv           # 156,965 次展示，50,000 名读者（88 MB）
│   │   ├── news.tsv                # 51,282 篇新闻（39 MB）
│   │   ├── entity_embedding.vec    # 26,904 个 100 维 WikiData 实体向量（25 MB）
│   │   └── relation_embedding.vec  # 1,091 个 100 维 WikiData 关系向量（1.0 MB）
│   ├── dev/                        # 2019-11-15（次日，1 天）
│   │   ├── behaviors.tsv           # 73,152 次展示，50,000 名读者（41 MB）
│   │   ├── news.tsv                # 42,416 篇新闻（32 MB）
│   │   ├── entity_embedding.vec    # 22,893 个 100 维实体向量（21 MB）
│   │   └── relation_embedding.vec  # 1,091 个 100 维关系向量（1.0 MB）
│   └── sample_split.csv            # 老师指定的 60,974 条展示划分（1.2 MB）
└── embedding/
    ├── news_embedding.npy          # (65238, 384) float32 单位语义向量（96 MB）
    ├── news_embedding_index.tsv    # row ↔ news_id ↔ text_sha256 映射（4.8 MB）
    └── embedding_metadata.json     # 语义向量生成配置与 SHA-256 校验（929 B）
```

### 文件主键关联关系

```text
sample_split.csv ──(source, impression_id)──▶ behaviors.tsv
                                                   │
                              ┌────────────────────┴────────────────────┐
                              ▼                                         ▼
                 history 中的 news_id                      impressions 中的候选 news_id
                              └────────────────────┬────────────────────┘
                                                   │ (news_id)
                              ┌────────────────────┴────────────────────┐
                              ▼                                         ▼
                          news.tsv                          news_embedding_index.tsv
                   (类别 / 标题 / 摘要 / 实体)                    (news_id → row)
                              │                                         │
                  (JSON 中的 WikidataId)                              (row)
                              ▼                                         ▼
                     entity_embedding.vec                      news_embedding.npy
                      (100 维 TransE 实体向量)                 (384 维 MiniLM 文本向量)
```

完整性校验：`train/news.tsv`、`dev/news.tsv`、`news_embedding.npy`、`news_embedding_index.tsv` 的本地 SHA-256 与 `embedding_metadata.json` **100% 一致**；`train`（51,282 篇）与 `dev`（42,416 篇）新闻有 28,460 篇重叠，并集恰好 **65,238 篇**，与语义向量矩阵完全一一对应（0 缺失）。

---

## 2. 数据字典（逐文件、逐列）

### 2.1 `behaviors.tsv`（曝光与点击日志）

- **格式**：无表头，Tab（`\t`）分隔，共 5 列；**每行代表一次新闻页面展示（Impression）**。

| 列序 | 建议列名 | 示例 | 说明 |
| :---: | :--- | :--- | :--- |
| 1 | `impression_id` | `1`、`5` | 展示编号。**仅在单个 `train` 或 `dev` 内唯一**（两边均从 1 开始编号），匹配 `sample_split.csv` 时必须使用 `(source, impression_id)` 联合主键 |
| 2 | `user_id` | `U13740` | 匿名读者 ID |
| 3 | `time` | `11/11/2019 9:05:58 AM` | 展示时间戳，美式格式 `%m/%d/%Y %I:%M:%S %p`（按原始存储时间解释，不做本地时区转换） |
| 4 | `history` | `N55189 N42782 ...` | 空格分隔的历史点击 `news_id` 列表。官方说明按时间顺序排列（右端为最近）；可能为空字符串，且可能含重复 `news_id` |
| 5 | `impressions` | `N55689-1 N35729-0` | 空格分隔的本次展示候选新闻及标签：`news_id-1` 表示点击，`news_id-0` 表示曝光未点击。任务目标是对该列表内的候选重新排序，使点击新闻排在前面 |

### 2.2 `news.tsv`（新闻元数据与实体链接）

- **格式**：无表头，Tab（`\t`）分隔，共 8 列；**每行代表一篇新闻**。

| 列序 | 建议列名 | 示例 | 说明 |
| :---: | :--- | :--- | :--- |
| 1 | `news_id` | `N55528` | 新闻唯一 ID |
| 2 | `category` | `lifestyle` | 新闻一级类别（`train` 共 17 类） |
| 3 | `subcategory` | `lifestyleroyals` | 新闻二级子类别（`train` 共 264 类） |
| 4 | `title` | `The Brands Queen Elizabeth...` | 英文新闻标题 |
| 5 | `abstract` | `Shop the notebooks...` | 英文新闻摘要（约 5.20% 为空字符串） |
| 6 | `url` | `https://assets.msn.com/...` | 新闻原始链接（通常不入模） |
| 7 | `title_entities` | `[{"Label": ..., "WikidataId": ...}]` | 标题中识别出的 WikiData 实体（JSON 数组，无实体为 `[]`） |
| 8 | `abstract_entities` | `[{"Label": ..., "WikidataId": ...}]` | 摘要中识别出的 WikiData 实体（JSON 数组，无实体为 `[]`） |

`title_entities` 与 `abstract_entities` 数组中，**每个实体对象包含 6 个键**：
- `Label`：WikiData 标准实体名称（如 `"Elizabeth II"`）
- `Type`：实体类型单字母代码（如 `P` 人物、`O` 机构、`G` 地缘政治、`C` 概念等）
- `WikidataId`：WikiData 唯一编号（如 `"Q9682"`），用于关联 `entity_embedding.vec`
- `Confidence`：实体链接置信度（`[0, 1]`）
- `OccurrenceOffsets`：实体在标题/摘要中出现的字符起始偏移列表
- `SurfaceForms`：原文中出现的表面文本形式列表（如 `["Queen Elizabeth"]`）

### 2.3 `entity_embedding.vec` 与 `relation_embedding.vec`

- **格式**：无表头，Tab（`\t`）分隔，**每行末尾多一个尾随 `\t`**（需先 `.strip()` 再 `.split('\t')`，共 101 列）。

| 文件 | 第 1 列 | 第 2 ~ 101 列 | 说明 |
| :--- | :--- | :--- | :--- |
| `entity_embedding.vec` | WikiData 实体 ID（如 `Q41`） | 100 个 `float` | TransE 实体向量，非单位向量（L2 范数均值 0.622，范围 0.250–1.000） |
| `relation_embedding.vec` | WikiData 关系 ID（如 `P31`） | 100 个 `float` | TransE 关系向量（L2 范数均值 0.638）；因未附带三元组文件，通常不单独使用 |

### 2.4 `sample_split.csv`（课程指定样本划分）

- **格式**：带表头，逗号分隔，共 60,974 行、3 列。

| 列名 | 取值 | 说明 |
| :--- | :--- | :--- |
| `source` | `train` / `dev` | 指向 `MINDsmall/train/behaviors.tsv` 或 `MINDsmall/dev/behaviors.tsv` |
| `split` | `development` / `E1` / `E2` | 用途标记：`development` 用于开发，训练与选模；`E1`、`E2` 仅在最终方案确定后分别评价 |
| `impression_id` | 字符串编号 | 对应 `behaviors.tsv` 第 1 列 |

### 2.5 `embedding/` 目录（课程提供的 384 维新闻语义向量）

| 文件 | 结构与字段 | 说明 |
| :--- | :--- | :--- |
| `news_embedding.npy` | NumPy 数组，形状 `(65238, 384)`，`float32` | 覆盖 `train ∪ dev` 全部新闻，**每行已 L2 单位化**（范数 = 1.0，无 NaN），两向量点积即余弦相似度 |
| `news_embedding_index.tsv` | 3 列：`row`、`news_id`、`text_sha256` | `row`（`0..65237`）对应 `news_embedding.npy` 行号；`text_sha256` 为拼接文本的校验哈希 |
| `embedding_metadata.json` | JSON 对象 | 记录编码模型（`sentence-transformers/all-MiniLM-L6-v2`）、`max_seq_length=256`、文本拼接规则（`stripped title + " " + stripped abstract`，整体再 strip）、文件 SHA-256 及生成耗时 |

---

## 3. 两类嵌入的原理与特征对比

### 3.1 384 维新闻文本语义向量（`news_embedding.npy`）
- **生成方式**：使用预训练句子向量模型 `all-MiniLM-L6-v2` 将每篇新闻的标题与摘要编码为 384 维单位向量。
- **高维谱结构**（基于 `development` 涉及的 30,514 篇新闻做 PCA）：

| 保留主成分数 $d$ | 8 | 16 | 32 | 64 | 128 | 192 | 256 | 320 | 384 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **累积方差解释率** | 16.7% | 25.9% | 38.8% | 56.6% | 77.8% | 89.9% | 96.7% | 99.3% | 100.0% |

- **有效秩（Participation Ratio）**：`123.4 / 384`。说明该表征既不是极低秩（压至 32 维会损失超过 60% 的文本方差），尾部也存在明显冗余（后 128 维仅贡献 3.3% 方差）。
- **特点与局限**：覆盖率 100%，支持完全未见的新闻冷启动打分；但属于通用文本表征，并非针对新闻点击任务微调，单维坐标缺乏显式语义，且不包含发布时间与时效性信息。

### 3.2 100 维知识图谱实体向量（`entity_embedding.vec`）
- **什么是知识图谱嵌入（KGE / TransE）**：知识图谱将世界知识表示为三元组 `(头实体 h, 关系 r, 尾实体 t)`（如 `(勒布朗·詹姆斯, 效力于, 洛杉矶湖人)`）。TransE 算法把每个实体与关系映射到 100 维空间，优化目标为使真实三元组满足 $\mathbf{h} + \mathbf{r} \approx \mathbf{t}$，从而在向量空间中保留实体的关联结构。
- **覆盖率统计（`train/news.tsv`）**：
  - 73.01% 的新闻含至少 1 个标题实体，73.04% 含至少 1 个摘要实体；
  - 27,761 个唯一实体中 **96.91%**（按出现频次计 **98.87%**）可在 `entity_embedding.vec` 中找到向量；
  - **86.32%** 的新闻至少拥有 1 个带向量的实体。
- **作用**：可作为 384 维文本向量的补充信号，捕捉纯字面不重合但背景知识相近的细粒度实体关联（人物、球队、机构、地点）。

---

## 4. 样本划分方式（`sample_split.csv` 与开发期切分）

### 4.1 老师给定的三份划分：按读者整用户抽样

检查用户集合关系后可以确认：`development`、`E1`、`E2` **均以 `user_id` 为抽样单位**——被抽中的读者，其在该数据源中的**全部展示记录均被完整保留**。

| Split | 数据源与时间范围 | 展示数 | 独立读者数 | 与 `development` 的读者重合度 | 与原始全量 `train` 读者重合度 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`development`** | `train`（2019-11-09 ~ 11-14） | 31,697 | 10,024（约 20%） | — | 100% |
| **`E1`** | `dev`（2019-11-15） | 14,749 | 10,059 | **1,198（11.91%）** | 1,198（11.91%） |
| **`E2`** | `dev`（2019-11-15） | 14,528 | 9,902 | **0（0.00%）** | 1,131（11.42%） |

**设计意图解读**：
1. `E1` 与 `E2` 之间读者**完全不重合（0 人）**，时间均为次日 11/15；
2. **`E1` = 混合评估集**：包含约 11.9% 的开发期已见读者 + 88.1% 新读者（且 `E1` 中所有出现在原始大 `train` 里的读者都已包含在 `development` 中），反映常规线上流量；
3. **`E2` = 纯冷启动读者评估集**：虽然原始大 `train` 里有 1,131 名 `E2` 读者，但 `development` 特意排除了他们，使 `E2` 相对于开发集是 **100% 未见读者**。因此任何过度依赖记忆 `user_id` 参数的模型在 `E2` 上都会失效，必须依靠内容表征与阅读历史交互实现跨读者泛化。

### 4.2 开发集（`development`）内部建议的时间切分

为避免未来信息泄露并兼顾 Problem 2“较晚数据独立检验”的要求，按自然日划分三段（参考周内流量规律）：
- **训练集（2019-11-09 ~ 11-12，周六至周二）**：19,321 次展示（61.0%），8,081 位读者，688,350 条候选；
- **验证集（2019-11-13，周三）**：6,327 次展示（20.0%），4,220 位读者，249,408 条候选，用于调参与模型选择；
- **较晚检验集（2019-11-14，周四）**：6,049 次展示（19.1%），4,024 位读者，243,379 条候选，冻结方案后做一次确认性时间外推检验。

---

## 5. `development` 开发集 EDA 核心发现

`development` 总计 **31,697 次展示**、**10,024 名读者**、**1,181,137 条候选记录**、**48,066 次点击**（总体 CTR **4.07%**），涉及 14,002 篇去重候选新闻、30,514 篇去重候选或历史新闻。

### 5.1 日度流量：周末与工作日差距超过 2 倍

| 日期 | 星期 | 展示数 | 独立读者数 | 候选总数 | 点击数 | 平均候选数 | 空历史数 | CTR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 2019-11-09 | 周六 | 2,790 | 2,037 | 107,606 | 4,130 | 38.6 | 40 | 3.84% |
| 2019-11-10 | 周日 | 2,983 | 2,115 | 104,206 | 4,430 | 34.9 | 55 | 4.25% |
| 2019-11-11 | 周一 | 6,712 | 4,305 | 237,002 | 9,865 | 35.3 | 130 | 4.16% |
| 2019-11-12 | 周二 | 6,836 | 4,441 | 239,536 | 10,529 | 35.0 | 169 | 4.40% |
| 2019-11-13 | 周三 | 6,327 | 4,220 | 249,408 | 9,618 | 39.4 | 159 | 3.86% |
| 2019-11-14 | 周四 | 6,049 | 4,024 | 243,379 | 9,494 | 40.2 | 155 | 3.90% |

最终测试日 11/15 为周五，流量特征更接近 11/11–11/14 的工作日。

### 5.2 用户与阅读历史特征

- **单用户展示次数**：P25 = 1，中位数 = 2，P75 = 4，P90 = 6，P95 = 9，最大 = 44。
- **静态历史快照特性（重要）**：在 `development`（11/09–11/14）内，**100% 的同一读者在多次展示中的 `history` 字符串完全相同**。即 `train` 中的 `history` 是 11/09 之前的静态历史快照，不会随着 11/09–11/14 期间的点击动态追加。
- **历史长度分布**：
  - 空历史：708 次（**2.23%**）；
  - 分位数：P05 = 2，P10 = 4，P25 = 8，中位数 = 19，P75 = 42，P90 = 80，P95 = 117，P99 = 205，最大 = 386；
  - **重复点击**：22.35% 的展示中 `history` 含有重复的 `news_id`。

### 5.3 候选列表长度、多点击与位置偏置检验

- **每次展示候选数**：最小 2，P10 = 4，P25 = 10，中位数 = 25，P75 = 51，P90 = 91，P95 = 117，P99 = 163，最大 295。
  - **建模提示**：候选数跨度近 150 倍。若使用逐候选等权损失（如标准 BCE），长展示对梯度的贡献远大于短展示，而排序评价指标（AUC/MRR/nDCG）是对每次展示等权平均的。
- **单次展示点击数**：1 次点击占 72.52%（22,987 次），**多点击（≥2 次）占 27.48%**（2 次 5,115、3 次 1,871、4 次 811、≥5 次 913）；所有有效展示均同时包含正负例（无单类别展示）。
- **位置偏置检验（避免辛普森悖论）**：
  - 混合所有展示长度直接看位置 CTR，pos 0 高达 11.17%、pos 9 仅 5.01%——这是因为仅含 2 条候选的短展示必有点击（CTR ≥ 50%）且只出现在前 2 位；
  - **控制展示长度 ≥ 30 条候选**（13,735 次展示）后，pos 0 到 pos 29 的 CTR 稳定在 **3.0%–3.5%** 之间无单调衰减。因此 **MIND-small 候选列表顺序已基本打乱，不存在显著位置偏置**，不应把候选位置序号作为特征。

### 5.4 新闻内容与日更冷启动率

- **类别与文本长度（`train/news.tsv`）**：共 17 个大类、264 个子类，其中 `news`（15,774）与 `sports`（14,510）占近 60%；标题中位数 10 词（P10 = 7，P90 = 15，最大 48）；摘要有 **5.20%**（2,666 篇）为空，非空摘要中位数 25 词。
- **每日候选新闻冷启动率（相对于此前所有开发日）**：

| 日期 | 当日去重候选新闻数 | 此前未见新闻占比（按去重篇数） | 此前未见新闻占比（按候选曝光量） |
| :--- | :---: | :---: | :---: |
| 2019-11-10 | 2,802 | 53.35% | 37.13% |
| 2019-11-11 | 4,118 | 63.62% | 44.08% |
| 2019-11-12 | 3,911 | 61.03% | 38.29% |
| 2019-11-13 | 3,991 | 59.73% | 44.43% |
| 2019-11-14 | 3,974 | 59.03% | 43.25% |

每天有 **约 60% 的新闻、约 40%–44% 的曝光** 属于新出现的候选新闻，纯新闻 ID 热度/协同过滤难以覆盖这部分冷启动曝光，凸显内容语义特征的核心价值。

### 5.5 历史长度截断与近因性预探索

在历史长度 ≥ 10 条的 22,327 次 `development` 展示中，比较不同历史截取方式下，单次展示内 `mean(点击候选余弦相似度) - mean(未点击候选余弦相似度)` 的均值：

| 历史截取方式 | 展示内相似度均值差 | 标准误（SE） |
| :--- | :---: | :---: |
| **完整历史（`full`）** | **+0.05959** | 0.00076 |
| 前 5 条（`hist[:5]`） | +0.04062 | 0.00071 |
| 末 5 条（`hist[-5:]`） | +0.03937 | 0.00072 |
| 末 1 条（`hist[-1:]`） | +0.01977 | 0.00070 |

**启示**：仅保留末 5 条会使语义匹配区分度下降约三分之一，且 `last5` 并不优于 `first5`。在 `train` 静态历史快照设定下，聚合完整历史带来的均值降噪收益明显大于仅取末端的时效假设——这一现象为 Problem 2 对比“完整历史 vs 末 5 条历史”提供了重要先验观察。

---

## 6. Python 读取模板与避坑清单

### 常见避坑点
1. **`news.tsv` 引号吞列坑**：标题/摘要含未转义的英文双引号 `"`，使用默认 `csv.reader` 或 `pd.read_csv(..., sep="\t")` 会导致 `train/news.tsv` 有 4 行列数错位。**必须设置 `quoting=csv.QUOTE_NONE`**，或逐行 `line.rstrip("\r\n").split("\t")`。
2. **`.vec` 行末尾随 Tab**：`entity_embedding.vec` 与 `relation_embedding.vec` 每行末尾多一个 `\t`，必须先 `.strip()` 再 `.split("\t")` 才能得到精确的 `1 + 100` 列。
3. **`impression_id` 非全局唯一**：`train` 和 `dev` 的 `impression_id` 各自独立编号，过滤 `sample_split.csv` 时必须同时限定 `source`。
4. **避免读取空字符串成 `NaN`**：`behaviors.tsv` 的空 `history` 与 `news.tsv` 的空 `abstract` 建议配合 `keep_default_na=False` 读取为空字符串 `""`。

### 标准加载示例

```python
import csv
import json
from pathlib import Path
import numpy as np
import pandas as pd

DATA = Path("data")

# 1. 样本划分
splits = pd.read_csv(DATA / "MINDsmall/sample_split.csv", dtype={"impression_id": str})
dev_ids = set(splits.loc[(splits.source == "train") & (splits.split == "development"), "impression_id"])

# 2. 新闻表（务必关闭引号解析）
NEWS_COLS = [
    "news_id", "category", "subcategory", "title", "abstract",
    "url", "title_entities", "abstract_entities",
]
news_df = pd.read_csv(
    DATA / "MINDsmall/train/news.tsv",
    sep="\t", header=None, names=NEWS_COLS,
    quoting=csv.QUOTE_NONE, keep_default_na=False,
)

# 3. 384 维语义向量（已 L2 单位化，float32）
emb_idx = pd.read_csv(DATA / "embedding/news_embedding_index.tsv", sep="\t")
news2row = dict(zip(emb_idx["news_id"], emb_idx["row"]))
news_emb = np.load(DATA / "embedding/news_embedding.npy")  # (65238, 384)

# 4. 行为日志（仅加载 development）
BEH_COLS = ["impression_id", "user_id", "time", "history", "impressions"]
beh_df = pd.read_csv(
    DATA / "MINDsmall/train/behaviors.tsv",
    sep="\t", header=None, names=BEH_COLS,
    dtype={"impression_id": str}, keep_default_na=False,
)
beh_df = beh_df[beh_df["impression_id"].isin(dev_ids)].copy()
beh_df["time"] = pd.to_datetime(beh_df["time"], format="%m/%d/%Y %I:%M:%S %p")

# 5. 100 维 TransE 实体向量（可选）
entity_emb = {}
with open(DATA / "MINDsmall/train/entity_embedding.vec", encoding="utf-8") as f:
    for line in f:
        parts = line.strip().split("\t")  # strip 去掉行末尾随 \t
        entity_emb[parts[0]] = np.asarray(parts[1:], dtype=np.float32)

# 示例：提取某篇新闻的标题实体 WikidataId
# qids = [e["WikidataId"] for e in json.loads(news_df.iloc[0]["title_entities"])]
```
