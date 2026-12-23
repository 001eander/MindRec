# Issue tracker：GitHub

本仓库的 issue 与 spec 以 GitHub issue 的形式存放于 `001eander/MindRec`。所有操作使用 `gh` CLI。

## 约定

- **创建 issue**：`gh issue create --title "..." --body "..."`。多行正文使用 heredoc。
- **读取 issue**：`gh issue view <number> --json number,title,body,labels,comments`。
- **列出 issue**：`gh issue list --state open --json number,title,body,labels,comments --jq '[.[] | {number, title, body, labels: [.labels[].name], comments: [.comments[].body]}]'`，可配合 `--label`、`--state` 过滤。
- **把 issue 设为父 issue 的子 issue**：`gh issue create --parent <parent> ...`，或之后执行 `gh issue edit <parent> --add-sub-issue <child>`（`gh` 2.94+）。更旧的 `gh`：`gh api --method POST repos/<owner>/<repo>/issues/<parent>/sub_issues -F sub_issue_id=<child-db-id>`（数据库 id，见 **Blocking**）。不支持 sub-issue 时，在子 issue 正文顶部写 `Part of #<parent>`。
- **评论 issue**：`gh issue comment <number> --body "..."`
- **添加 / 移除标签**：`gh issue edit <number> --add-label "..."` / `--remove-label "..."`
- **关闭**：`gh issue close <number> --comment "..."`

在仓库克隆目录内运行时，`gh` 会根据 `git remote -v` 自动推断仓库。

## 以 PR 作为 triage 入口

**PRs as a request surface: no.**（若本仓库把外部 PR 视为功能请求，改成 `yes`；`/triage` 会读取此标志。）

设为 `yes` 时，PR 与 issue 使用相同的标签与状态流转，命令改用 `gh pr` 对应版本：

- **读取 PR**：`gh pr view <number> --comments`，diff 用 `gh pr diff <number>`。
- **列出待 triage 的外部 PR**：`gh api --paginate 'repos/{owner}/{repo}/pulls?state=open' --jq '.[] | select(.author_association | IN("OWNER","MEMBER","COLLABORATOR") | not) | {number, title, author: .user.login, author_association, labels: [.labels[].name]}'`。
- **评论 / 打标签 / 关闭**：`gh pr comment`、`gh pr edit --add-label`/`--remove-label`、`gh pr close`。

GitHub 的 issue 与 PR 共用编号空间，裸 `#42` 可能是两者之一：用 `gh pr view 42` 解析，失败再回退到 `gh issue view 42`。

## 当技能说「publish to the issue tracker」

创建一条 GitHub issue。

## 当技能说「fetch the relevant ticket」

按上方 **读取 issue** 执行。

## Wayfinding 操作

供 `/wayfinder` 使用。**地图（map）** 是一个 issue，其**子 issue** 是各 ticket。

- **Map**：带 `wayfinder:map` 标签的单个 issue，正文存放 Notes / Decisions-so-far / Fog。`gh issue create --label wayfinder:map`。
- **Child ticket**：通过 sub-issue 关联到 map 的 issue（见 **把 issue 设为父 issue 的子 issue**）。不支持 sub-issue 时，把子 issue 加入 map 正文的任务列表，并在子 issue 正文顶部写 `Part of #<map>`。标签：`wayfinder:<type>`（`research`/`prototype`/`grilling`/`task`）。认领后 assign 给执行的开发者。
- **Blocking**：GitHub 原生 issue 依赖，是规范且 UI 可见的表达。用 `gh api --method POST repos/<owner>/<repo>/issues/<child>/dependencies/blocked_by -F issue_id=<blocker-db-id>` 添加边，其中 `<blocker-db-id>` 是阻塞者的数字**数据库 id**（`gh api repos/<owner>/<repo>/issues/<n> --jq .id`，不是 `#number` 或 `node_id`）。GitHub 通过 `issue_dependencies_summary.blocked_by` 报告未关闭的阻塞项（实时门控）。依赖功能不可用时，回退为在子 issue 正文顶部写 `Blocked by: #<n>, #<n>`。所有阻塞者关闭后，该 ticket 才算解除阻塞。
- **Frontier query**：列出 map 下未关闭的子 issue（`gh issue list --state open`，限定在 map 的 sub-issue / 任务列表内），剔除仍有未关闭阻塞项（`issue_dependencies_summary.blocked_by > 0`，或 `Blocked by` 行中有未关闭 issue）或已有 assignee 的 issue；按 map 顺序第一个胜出。
- **Claim**：`gh issue edit <n> --add-assignee @me`，即本次会话的第一次写入。
- **Resolve**：`gh issue comment <n> --body "<answer>"`，然后 `gh issue close <n>`，最后把上下文指针（要点 + 链接）追加到 map 的 Decisions-so-far。
