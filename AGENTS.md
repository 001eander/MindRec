## Agent skills

### Issue tracker

Issues 存于本仓库的 GitHub Issues，使用 `gh` CLI。详见 `docs/agents/issue-tracker.md`。

### Triage labels

使用默认的五角色词汇：`needs-triage`、`needs-info`、`ready-for-agent`、`ready-for-human`、`wontfix`。详见 `docs/agents/triage-labels.md`。

### Domain docs

单上下文（single-context）布局：仓库根目录下的 `GLOSSARY.md` 与 `docs/adr/`。详见 `docs/agents/domain.md`。

### Environment & Data Discipline

涉及数据读取、依赖安装、预训练权重下载、集群 `bsub` 或子代理派发前，先读 `docs/agents/environment.md`（含 `E1`/`E2` 禁读纪律、去 7897 代理国内镜像命令与离线缓存路径）。

## 语言与提交规范

- **Commit**：使用中文 Conventional Commits 格式，例如 `feat: 添加数据加载脚本`、`fix: 修复开发集划分泄露`。
- **Pull Request**：标题与正文统一使用中文，使用 `GLOSSARY.md` 领域词汇。
