## 关联任务
- Closes `#<component-issue-number>`
- 组件：`<branch>/<role>` | 动作：`<reuse|modify|implement>`
- 角色：**Implementer**

## 1. 代码版本 (Revisions)
- Engine Base Commit: `<40-char sha>`
- PR Head Commit: `<sha>`
- Patch SHA-256: `<sha256>`

## 2. 改动摘要与复用说明
- **复用范围**：`<直接复用了引擎哪部分实现>`
- **最小改动点**：`<在首次行为分歧点做了哪些改动>`
- **修改文件列表**：
  - `<path>`

## 3. Python 参考源码依据 (`python_basis`)
| 文件路径 | 行号 | 原文 | 决定的行为 |
|---|---|---|---|
| `<path>` | `<line>` | `` `<code>` `` | `<behavior>` |

## 4. 本地自检与交接 (Self-Check & Handoff)
- **本地构建检查**：`passed / failed / skipped`（目标：`llama` / `mtmd`）
- **给 Verifier 的验证建议**：`<需重点核对的边界输入与张量维度>`
- **给下游组件的接口交接**：`<张量布局、状态生命周期或待接入项>`

---
*本 PR 须通过 CI 构建及 **Verifier** 独立差分/边界测试 Review 后，方可由 **Orchestrator** 合并至 `adapt/<model>`。*
