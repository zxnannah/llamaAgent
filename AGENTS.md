# Multi-Agent Collaboration Protocol (`llamaAgent`)

本文档定义 `llamaAgent` 仓库中多智能体协作完成端侧推理引擎架构适配的角色分工、分支规范、Issue/PR 协议与门禁规则。

## 1. 角色定义与权限边界

1. **Human（需求定义者与关键决策者）**
   - 发起新架构适配总 Issue（`model-request`），明确约束（精度容差、是否允许限制输入尺寸、是否禁止新增外部依赖等）。
   - 日常实现、编译修复与回归测试由自动流程完成；仅在触及 `needs-human-decision` 时介入拍板。
   - 流程稳定后用于对照测试“无人干预模式”，统计端到端成功率与人工介入次数。

2. **Orchestrator（确定性调度器，非 LLM 程序）**
   - 负责任务分发、依赖排序（整模 `integration` 排在所有前置组件之后）、状态流转、重试上限控制与预算记录。
   - 负责创建/更新 GitHub Issue、维护 `adapt/<model>` 集成分支、仅在门禁通过后合并 PR。

3. **Planner（分析与规划 Agent）**
   - 输入：参考 Python 源码、目标引擎基线版本与总 Issue 约束。
   - 职责：识别架构分支与连接、分析可复用组件与首次行为分歧点、**确定跨组件模块接口契约**（张量形状/布局、dtype、KV Cache/positions/mask 所有权、函数签名）。
   - 权限：只读代码，产出组件子 Issue，不直接修改引擎源码。

4. **Implementer（实现 Agent）**
   - 输入：单个 Component Issue（含输入约束、接口契约、源码定位指针）。
   - 职责：在独立 `feat/<model>/<component>` 分支上迁移模块、适配接口、尽量复用引擎已有代码并做最小增量改动；在收到 CI 或 Verifier 的 `changes-requested` 反馈后修复构建与运行错误。
   - 权限：仅允许修改当前组件分支代码，必须附带可回读校验的 `python_basis` 源码依据，无权合并集成分支。

5. **Verifier（验证 Agent）**
   - 输入：原始 Python 实现、已应用 PR 补丁的独立干净引擎副本、组件接口契约。
   - 职责：独立从 Python 原程序提取参考行为，构造**差分测试（数值一致性）与边界测试（拦截错误复用）**，运行后在 PR 下发表结构化 Review（`Approve` 或 `Request Changes`）并精确指出不一致位置。
   - 权限：只读实现代码 + 独立执行验证，保持审计独立性。

6. **Optimizer（优化 Agent，二期预留）**
   - 在功能与数值验证通过后，依据目标端侧设备实测性能指标提出优化 PR，并交回 Verifier 重验。

---

## 2. 分支与工作流

```text
main (llama.cpp@171527522610996f5f0acf12334e185156ca8f44)
 └── adapt/<model>                       # Orchestrator 维护的整模适配集成分支
      ├── feat/<model>/<component-1>     # Implementer 提 PR -> CI + Verifier Review -> Merge
      ├── feat/<model>/<component-2>     # 基于最新 adapt/<model> 继续
      └── feat/<model>/integration       # 所有前置组件合入后再派发
```

### 标准流转
1. **立项**：Human 使用 `Model Request` 模板创建总 Issue。
2. **规划**：Planner 分析架构与模块接口契约；Orchestrator 创建 `adapt/<model>` 分支与各 Component Issue。
3. **实现**：Implementer 拉出 `feat/<model>/<component>` 分支完成改动并提 PR。
4. **验收**：GitHub Actions 执行组件目标构建（`llama` / `mtmd`），Verifier 独立执行差分测试与边界测试并发表 Review。
5. **裁决**：
   - `approved` → Orchestrator 合并 PR 至 `adapt/<model>`，解锁下一任务；
   - `changes-requested` 且未超重试上限 → 自动派发 Implementer 返修；
   - 触发边界策略冲突、外部数据缺失或超出重试上限 → 标记 `needs-human-decision`，等待 Human 决策。

---

## 3. 推荐标签（Labels）

- 阶段与归属：`model-request`、`component`、`planner`、`implementer`、`verifier`、`optimizer`
- 状态门禁：`status:pending`、`status:in-progress`、`status:changes-requested`、`status:approved`、`status:deferred`、`needs-human-decision`

---

## 4. 任务四要素（强制可复现记录）

每个 Component Issue / PR 必须保留并持续更新以下四项：
1. **输入约束**：人类约束、模块接口契约、复用边界与已知差异。
2. **代码版本**：参考源码路径与提交/快照哈希、引擎基线 commit、PR HEAD commit、补丁 SHA-256。
3. **验收结果**：构建目标结果、差分/边界测试 fixture SHA-256、输出形状与 `max_abs_error` / `atol` / `rtol`。
4. **失败原因与预算日志**：失败分类与根因、重试次数、Agent 调用次数、Token/耗时与人工介入记录（用于同预算下与单 Agent 基线对照实验）。
