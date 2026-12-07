---
name: Component Adaptation Task
about: Planner / Orchestrator 派发的单个组件适配任务
title: "[Component] <model>: <branch>/<role> (<kind>)"
labels: ["component", "status:pending"]
---

## 关联总需求
- Tracking Issue: `#<number>`
- 组件标识：`branch=<branch>`, `role=<role>`, `action=<reuse|modify|implement|verify>`
- 前置依赖：`#<issue_id> 或 无`

## 1. 输入约束 (Input Constraints)
- **继承人类约束**：精度 / 输入尺寸 / 外部依赖要求
- **模块接口契约**：
  - 输入张量与布局：
  - 输出张量与布局：
  - 状态所有权（KV Cache / positions / mask）：
  - 约定函数或注册入口：
- **复用边界与首次分歧点**：
  - 候选引擎实现：
  - 已确认相符行为：
  - 已确认差异 / 禁止错误复用项：

## 2. 代码版本 (Revisions)
- Reference Source: `<path / commit>`
- Engine Base Commit (`adapt/<model>`): `<40-char sha>`
- Source Pointers:
  - Reference: `<file:start-end>`
  - Engine: `<file:start-end>`

## 3. 验收标准与结果 (Verification Result)
- **构建目标**：`llama` / `mtmd`
- **差分与边界测试要求**：`<例如：多 patch 投影数量与顺序 / 动作块内双向可见性 / 数值容差>`
- **最新验收结论**：`pending`

## 4. 失败原因与预算日志 (Failure & Budget Log)
- 失败原因：`<无>`
- 重试轮次：`0`
- 资源消耗：`<agent_calls / tokens / wall_time_s>`
- 人工介入：`0`
