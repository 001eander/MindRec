# Coding Standards (Review Reference)

本文件供 `/code-review` 审查阶段对照使用，只收录需要跨文件或语义判断的规范；格式与基础语法检查已交由 `ruff`、`mypy` 与 CI 强制执行。

## 1. 领域词汇边界（与 `GLOSSARY.md` 对齐）

- **外部数据源与既有基线兼容列**：读取 MIND 原始 TSV 或输出与 `archive/baseline/` 对齐的 CSV 时，保持原始列名（如 `user_id`、`seen_user_train`、`phase`）。
- **新增代码、测试与结构化输出**：新模块名、类名、公共函数参数、测试函数名与 JSON 键名统一采用 `GLOSSARY.md` 中的规范术语（如 `Reader` / `reader_encoder` / `seen_train_readers` / `reader_clustered`，避免漂移回 `User`、`Item`、`Old user` 等 `_Avoid_` 同义词）。

## 2. 实验严谨性与 PyTorch 防坑

- **跨 Split 只读外部表禁止持久化入权重**：依赖当前数据切分的外部查找表（如 `KGMatcher` 中的 TransE 关系矩阵 `rel_mat`）必须注册为 `persistent=False` buffer，防止重载 `best.pt` 评测 `E1`/`E2` 时静默覆盖 `dev/` 向量。
- **混合精度索引与损失数值安全**：
  - 涉及序列位置排序或 `topk` 的索引张量统一用 `torch.float32`（`bf16` 仅能精确表示到 256，而 MIND 历史最长 386）；
  - 排序损失（`compute_ranking_loss`）与指标聚合在 `float32` 下计算，屏蔽位在 `log_softmax` 后置零再乘目标权重，杜绝 `NaN`。
- **PEFT + Gradient Checkpointing 配对**：对 LoRA 底座启用 `gradient_checkpointing` 时，必须同时设置 `base_model.config.use_cache = False` 并调用 `base_model.enable_input_require_grads()`，确保 LoRA 参数正常回传梯度。
- **配置反序列化严格拒绝未知键**：配置 dataclass 的 `from_dict` 必须校验并拒绝未识别键名（仅放行显式白名单元数据如 `runtime`），避免 `--override` 拼写或层级错误导致消融静默退回默认值。
- **配对统计合并使用联合主键**：跨模型对比逐展示指标时，必须按 `(source, impression_id)` 联合主键合并并断言匹配行数与当前评测集完全一致。
- **严格隔离护栏**：任何路径守卫（如拦截 `dev/*.vec`）先 `.resolve()` 再判断；`train.py` 禁止接触 `test`/`E1`/`E2`，`evaluate.py` 访问受保护切分必须依赖显式 CLI 开关。
