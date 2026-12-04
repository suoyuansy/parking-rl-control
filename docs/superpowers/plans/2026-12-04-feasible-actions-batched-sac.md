# 可执行动作映射与 SAC 分批更新实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 消除边界裁剪产生的大片无效动作区，将 SAC 调度改为采集32步、集中训练8轮。

**Architecture:** 保持现有两维归一化动作接口，先由当前车速、转角、0.1秒步长求出物理输入可执行区间，再线性映射整个动作区间。沿用 SB3 的回放与训练循环，仅修改 SAC 默认调度；奖励、观测、初值和回合终止条件不变。

**Tech Stack:** Python、NumPy、Gymnasium、Stable Baselines3、PyTorch、pytest。

**Spec:** 用户2026-12-04明确要求实现此前讨论的两项方案：优先修改动作映射，以及采32步、集中训练8轮。以下记录已授权的小改动设计，不再次要求批准。

## Global Constraints

- 两个控制量仍为加速度与前轮转角速度，物理约束和唯一0.1秒步长保持不变。
- 对每个分量使用 `u=low+(clip(q,-1,1)+1)/2*(high-low)`；q=0表示可执行区间中点。
- SAC默认 learning_starts=5000、train_freq=32、gradient_steps=8、batch_size=128；PPO超参数不变，共用新环境动作映射。
- 新任务标识为 `vertical-feasible-v4`；v3及更旧模型不得直接续训或评估，文件全部保留。
- 不增设时间/步数/停滞回合截断，不引入同步验证，不安装依赖。
- 在用户指定现有项目中修改，使用已配置Conda环境；诊断输出到终端，临时模型使用自动清理目录。

## Review Focus

- 速度、转角位于上下边界时，每个非退化区间内部动作均可执行，下一状态保持物理边界。
- q=0不再总是零物理输入；驻车成功、无限静止回合与评估中断夹具采用正确保持动作。
- 收集阶段权重固定但动作仍按当前观测随机生成；不等待回合结束，训练从整个回放抽样。
- SB3按完整32步采样块结束，训练预算可超出最多31步；文档和manifest实际步数一致。
- 任务身份保护必须在创建新输出前拒绝v3，当前v4检查点应正常保存恢复。

## Task 1: 实现并验证两项变更

**Files:**
- Modify: `src/parking_rl/dynamics.py`、`config.py`、`training.py`。
- Modify: `tests/test_dynamics_geometry.py`、`tests/test_env.py`、`tests/test_training.py`。
- Create: `tests/test_sac_schedule.py`。
- Modify: `README.md`、`TECHNICAL_PLAN.md`、`PROGRESS.md`、`docs/PARAMETERS.md`及历史报告版本说明。

**Interfaces:** `physical_action(state,action,config)`仍返回两维实际物理输入；`build_model()`和CLI签名不变。

- [x] 运行基线全套测试，记录当前结果。
- [x] 写失败回归：旧停滞状态q=[.5,-.5]应产生[-.25,.125]，内部动作无裁剪平台；可执行端点及下一状态边界。
- [x] 写真实SAC调度回归：32步收集前无更新、后执行8轮；固定收集期间权重不变，回放数据与权重实际改变；5000步暖启动和实际预算取整。
- [x] 扩展旧任务拒绝测试覆盖v3，先观察上述新要求按预期失败。
- [x] 修改动作映射、SAC参数与任务标识，修订依赖旧零动作含义的测试夹具，运行全套测试。
- [x] 用默认CUDA模型做有界入口/保存恢复验证；对旧失败姿态核对新输入和位移；若做速度比较，固定网络、批量与计时范围并记录局限。
- [x] 更新正式文档、参数解释、运行命令、兼容性与当前进度，区分功能验证与策略成绩。
- [x] 请求独立代码审查，修复重要问题，复核差异并提交、推送、核对远端。

## 验证记录

实施过程中将结果直接打印终端，并将最终证据写入 `PROGRESS.md`；本清单跟踪状态。两项改动共同作用于新任务，不以短链路或历史模型检查声称泊车成功率提升。

- 执行记录：基线66 passed；先观察8 failed、14 passed，再实现后全套75 passed。CUDA及三组短吞吐证据见PROGRESS第3.1节。
- 夹具说明：既有短集成测试显式保留1/1以控制测试时长；新test_sac_schedule使用生产32/8，实际执行网络更新。

- 独立审查：无Critical/Important，17项针对性测试通过，9144组状态/动作验证通过；非阻塞的v0.8修订记录遗漏已补齐。远端main在提交前与基线一致，按项目既定提交/推送流程收尾。
