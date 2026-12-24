# Environment & Data Discipline

本文件记录本仓库无法从代码或配置中直接读出的环境约定、数据隔离红线与集群踩坑指南。

## 1. 数据隔离红线（Phase 4 冻结前）

- 全部开发期探索、训练、调参与选模仅允许读取 `data/MINDsmall/train/` 与 `data/embedding/`。
- `data/MINDsmall/dev/` 对应次日最终评估集 **`E1`** 与 **`E2`**；在 Problem 1–3 方案彻底冻结进入 Phase 4 前，严禁读取、统计或打开该目录下任何文件（含 `behaviors.tsv`、`news.tsv`、`entity_embedding.vec`、`relation_embedding.vec`）。
- 11/14 的 **Development Test Split (`test`)** 仅在选模冻结后通过 `evaluate.py --split test --allow-test-eval` 执行一次性时间外推确认。

## 2. 依赖安装、国内镜像与离线权重（绕过 7897 代理）

登录节点默认存在 `http_proxy`/`https_proxy`/`all_proxy=http://127.0.0.1:7897`。下载 PyPI 依赖或国内镜像模型权重时**取消代理环境变量**，优先走国内直连镜像：

```bash
# uv 依赖同步（清华 PyPI 镜像）
env -u http_proxy -u https_proxy -u all_proxy -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY \
  UV_DEFAULT_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple uv sync

# HuggingFace 镜像（禁用 hf-xet 避免绕过镜像站）
env -u http_proxy -u https_proxy -u all_proxy -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY \
  HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_XET=1 ...
```

- `hf-mirror.com` 遇到 429 限流时（如 Qwen 系列），直接从 ModelScope（`https://www.modelscope.cn/models/<repo>`）拉取至 `models_cache/`。
- **已缓存的离线预训练权重**：
  - `sentence-transformers/all-MiniLM-L6-v2`（revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`）：位于 `~/.cache/huggingface/hub/`；
  - `Qwen/Qwen3-Embedding-0.6B`：位于仓库根目录下 `models_cache/Qwen3-Embedding-0.6B`（gitignored）。
- 计算节点默认无外网，提交 `bsub` 作业时强制设置 `UV_NO_SYNC=1 UV_OFFLINE=1 HF_HUB_OFFLINE=1`。

## 3. 集群硬件与 Shell 避坑

- **PyTorch / CUDA 版本锁定**：保持 `torch>=2.6.0,<2.7.0`（CUDA 12.4），以同时兼容集群的 V100S（`sm_70`、`fp16`）、A100（`sm_80`、`bf16`）与 L20（`sm_89`、`bf16`）；勿随意升级至移除 Volta `sm_70` 支持的版本。
- **避免 `ls -l` 触发 NIS 卡顿**：NFS 节点执行 `ls -l` 会尝试 NIS 解析 UID/GID（报 `yp_bind_client_create_v3` 并阻塞数秒），改用 `ls -n`、`ls` 或 `find`。
- **本地检查与测试分层**：
  - 快测（日常 TDD，约 2–3 秒）：`.venv/bin/pytest -m "not slow"`
  - 全量检查（提交前）：`scripts/check.sh`

## 4. 子代理协作约束

- 派发只读研究子代理时保持单一聚焦主题（每次聚焦 ≤5 个相关文件），避免宽泛大提示词导致思考超时。
- 代码审查子代理优先审阅 diff、接口契约与轻量张量校验，避免在审查子代理内重复拉起完整大模型 CPU 推理。
