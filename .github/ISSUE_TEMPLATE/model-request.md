---
name: Model Support Request
about: Human 发起一个新模型架构的适配总需求与边界约束
title: "[Model] Support <Architecture Name>"
labels: ["model-request"]
---

## 1. 目标架构与代码版本
- **目标架构与变体**：`<e.g., π0.5 (pi05=True)>`
- **参考 Python 源码来源与版本**：`<repo / commit / snapshot>`
- **目标引擎基线 Commit**：`171527522610996f5f0acf12334e185156ca8f44`
- **适配集成分支**：`adapt/<model>`

## 2. 人类边界约束（Human Policy）
- **数值精度要求**：`<e.g., 允许 FP32 计算路径 / 须匹配 BF16 / 容差 atol=1e-3, rtol=1e-3>`
- **输入尺寸约束**：`<e.g., 是否允许固定图像分辨率或固定 horizon>`
- **外部依赖约束**：`<e.g., 禁止引入新的第三方依赖>`
- **其他非功能要求**：`<e.g., 仅修改 llama/mtmd，不破坏现有模型构建>`

## 3. 整模验收目标
- [ ] Planner 完成分支拆解、复用边界分析与模块接口契约
- [ ] 所有组件 PR 通过构建与 Verifier 差分/边界测试并合入 `adapt/<model>`
- [ ] 整模集成 PR 通过端到端推理与参考实现一致性验证

## 4. 人工介入记录
- 介入次数：`0`
- 决策记录：`<无>`
