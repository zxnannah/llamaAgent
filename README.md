# llamaAgent

面向端侧推理引擎的多智能体大模型架构适配协作仓库（毕业设计实验平台）。

本仓库以 [`llama.cpp@171527522610996f5f0acf12334e185156ca8f44`](https://github.com/ggml-org/llama.cpp/commit/171527522610996f5f0acf12334e185156ca8f44) 为受保护的 `main` 基线，用于承载多智能体通过 **GitHub Issue、分支、Pull Request 与 CI** 协作完成新架构（尤其是多模态与具身 VLA 复合架构）的复用分析、模块移植与差分验证。

> 上游引擎原说明保留在 [`README.llama.cpp.md`](./README.llama.cpp.md)，许可证保留在 [`LICENSE`](./LICENSE)（MIT License）。

---

## 角色与分工

完整协议见 [`AGENTS.md`](./AGENTS.md)。

| 角色 | 类型 | 核心职责 |
|---|---|---|
| **Human**（需求定义与决策者） | 人工 | 发起新模型适配总 Issue，设定精度、输入尺寸与依赖约束，并对超边界关键决策拍板。 |
| **Orchestrator**（调度器） | 确定性程序 | 替代初期 PM：负责任务分发、状态跟踪、重试上限管理、资源预算统计及 PR 合入。 |
| **Planner**（分析与规划 Agent） | LLM Agent | 识别模型分支、应用边界、依赖与可复用/可特化条件，**确定模块接口契约**，拆分组件 Issue。 |
| **Implementer**（实现 Agent） | Coding Agent | 在组件分支迁移模块、适配接口、修复构建与运行错误，提交带源码溯源（`python_basis`）的 PR。 |
| **Verifier**（验证 Agent） | LLM + 执行器 | 从原始 Python 提取参考行为，构造**差分测试与边界测试**，独立审查 PR 并定位不一致。 |
| **Optimizer**（优化 Agent，二期预留） | LLM + 性能测试 | 根据目标设备实测指标提出优化 PR，并交回 Verifier 复验。 |

---

## 分支约定

- `main`：固定引擎基线（只读，不直接提交）。
- `adapt/<model>`：某目标架构的集成分支（如 `adapt/pi05`），由 Orchestrator 维护。
- `feat/<model>/<component>`：单个组件的开发分支（如 `feat/pi05/vision-encoder`），由 Implementer 创建并向 `adapt/<model>` 提 PR。

---

## 可复现记录规范

每个组件任务（Issue / PR）均须完整记录四要素：
1. **输入约束**（人类边界策略、模块接口契约、复用边界）
2. **代码版本**（参考源码版本、引擎基线 commit、PR HEAD 与补丁 SHA-256）
3. **验收结果**（构建检查、差分测试与边界测试误差及结论）
4. **失败原因与预算日志**（失败分类、定位信息、重试轮次、调用/Token 消耗与人工介入次数）
