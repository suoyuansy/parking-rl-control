# 放宽泊车角度默认阈值实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 按用户要求放宽航向和前轮转角成功阈值，说明目标车位与理想车身细框的区别。

**Architecture:** 仅调整EnvConfig及默认JSON的可配置成功阈值；沿用既有成功判据、任务身份和配置快照保护。成功区域仍为Scene.target，渲染中理想车身细框不参与包含判定。

**Tech Stack:** Python、Gymnasium、Shapely、pytest、JSON。

**Spec:** 用户2026-12-04要求放宽航向、前轮转角，并解释整车入位是否苛刻。按既有参数选择授权，航向取10°（pi/18），前轮转角取0.15 rad（约8.59°）；已在本轮说明。

## Global Constraints

- 位置容差0.15m、速度容差0.05m/s、连续保持5步及整车入位不变。
- 车位2.8×5.8m；车身1.8×4.4m；理想车身细框只是姿态参考。
- 不修改车辆物理转角上限0.6rad、奖励、观测、初值、32/8调度或0.1秒步长。
- 不修改用户运行或模型；已运行进程和恢复来源配置仍保留旧阈值，新训练显式加载新默认JSON。
- 配置参数调整沿用vertical-feasible-v4；恢复一致性检查不放宽，评估配置变化仍须显式标记。

## Review Focus

- 新阈值允许合法车位内偏转6°、前轮0.1rad的静止姿态连续5步成功。
- 超过10°或0.15rad仍不计成功，测试姿态需先验证车身在车位内以隔离角度条件。
- 车身可超出理想细框而仍成功；车角超出真实车位仍不能成功，即使数值阈值满足。
- 运行中的旧配置不被覆写；测试进程屏蔽CUDA，避免与用户GPU训练竞争。
- README、参数手册、技术方案和进度区分新默认与历史实验阈值。

## Task 1: 默认阈值、几何解释及验证

**Files:** src/parking_rl/config.py、config/default.json、tests/test_env.py、README.md、TECHNICAL_PLAN.md、PROGRESS.md、docs/PARAMETERS.md。

**Interfaces:** 配置字段和Env.step接口不变，不增加环境字段或命令行参数。

- [x] 写成功边界和两个矩形区别的行为测试，先观察新接受姿态在旧默认下失败。
- [x] 修改两项默认值，同步JSON；运行CPU全套测试及环境检查，核对25字段一致。
- [x] 更新四份正式文档，说明新参数、角度与整车包含的耦合、旧配置恢复行为及新训练命令。
- [x] 独立只读审查、修复重要问题，提交推送并核对远端。

## 执行记录

已观察RED：1 failed、4 passed；实现后CPU全套78 passed、2 skipped in48.51s。用户检查时正在运行sac-feasible-fresh-001，未中断或修改其产物。本轮测试进程屏蔽CUDA，不与用户GPU训练竞争。

独立审查：无Critical/Important，8项针对性测试通过；历史记录时态Minor已修正。环境接口、25字段默认一致性、55个本地链接检查通过；按已授权流程提交推送并核对远端。
