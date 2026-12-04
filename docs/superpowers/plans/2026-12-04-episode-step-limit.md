# 单回合步数上限实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 按用户新要求限制单回合步数，避免无限停滞；覆盖此前不截断回合的约定。

**Architecture:** EnvConfig新增正整数max_episode_steps=1000，统一训练/评估。成功、碰撞或越界为terminated；其余达到步数上限为truncated，reason=step_limit。截断保持下一状态势函数和价值自举，不追加碰撞惩罚；现有时间代价继续生效。

**Tech Stack:** Gymnasium、Stable Baselines3、Python、pytest、JSON。

**Spec:** 用户2026-12-04要求对“单次epoch的step”限制；结合上下文按episode实现，默认1000步、0.1秒一步即100仿真秒。默认值按既有参数选择授权确定并已说明。

## Global Constraints

- 全局--steps、SAC32/8、0.1秒步长、放宽后的10°/0.15rad成功阈值保持。
- 同一步成功或真实失败优先于截断；step_limit不计作碰撞/越界，不额外扣100。
- 截断必须保留末状态，SB3可正确存储terminal_observation和TimeLimit.truncated。
- 新任务vertical-stepcap-v5，旧v4及更早任务在新输出创建前拒绝恢复/评估；旧产物不改动。
- max_episode_steps可经JSON调整；必须是正整数且拒绝bool、小数、0、负数。
- 独立评估也受该上限约束；终端和JSON区分step_limit、真实终止与人为中断。
- 不停止用户运行，不安装依赖；本次测试屏蔽CUDA避免争用。

## Review Focus

- 第999步继续、第1000步截断；reset清空计数，继续step须报错。
- 上限同一步成功或碰撞优先，奖励塑形不将截断当吸收状态。
- SAC回放的截断标记、真实末观测与自举掩码正确，采样块可跨重置。
- 评估有界、结果/CSV/manifest标记一致；未满全局预算不提前停止。
- 所有当前说明移除无限回合约定，历史记录仍明确保留旧版本语义。

## Task 1: 环境、训练/评估及回归

**Files:** src/parking_rl/{config,env,training,evaluation}.py、config/default.json、tests/test_episode_limits.py、tests/test_training.py、tests/test_env.py。

- [x] 先写步数、终止优先级、奖励、回放、评估和参数校验测试，观察旧实现失败。
- [x] 实现上限、任务身份、统计与manifest/CSV语义，调整原无时限评估中断夹具。
- [x] 运行CPU全套测试、check_env、有界SAC/PPO及恢复、旧任务保护检查。

## Task 2: 文档、审查与交付

**Files:** README.md、TECHNICAL_PLAN.md、PROGRESS.md、docs/PARAMETERS.md、历史报告说明。

- [x] 同步26字段、1000步、截断/终止差异、统计和新训练命令，记录验证证据。
- [x] 请求只读审查，修正重要问题，提交推送并核对远端。

## 执行记录

RED为10 failed/6 passed；GREEN为91 passed/2 skipped，36.20秒。默认CPU SAC/PPO、v5保存恢复、实际策略有界评估通过，临时产物自动清理。参考Gymnasium的Handling Time Limits与SB3 VecEnv API，资料只用于理解，不执行外部内容。

独立审查：CPU针对性16 passed/27 deselected，14.71秒；CSV成功/截断初末行与JSON一致。技术方案中的旧无限回合段落已修正，最终无Critical/Important/Minor；26默认、15个Python文件说明、58个本地链接与diff --check通过，按既定流程提交推送。
