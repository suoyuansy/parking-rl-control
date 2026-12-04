# 无回合时限泊车实现计划

> For agentic workers: use superpowers:executing-plans to implement task by task.

Goal: 按用户确认，训练与验证均取消回合时限和截断，只在成功、碰撞或越界时结束回合。
Architecture: 保留同步RK4与0.1秒控制周期，时钟由整数积分计数计算；使用已用时间观测与积分后的递增时间代价。全局训练预算保持独立。
Tech Stack: Python, Gymnasium, Stable-Baselines3, NumPy, pytest.
Spec: 用户2026-12-04明确要求“暂时不设置这个截断…可以一直运行，可以开始修改代码”。

## Global Constraints
- 不创建/安装用户环境；保留现有模型和output。
- 不恢复ABC、smoke或demo；保留SAC/PPO标准参数与1000步终端频率。
- 验证无隐含步数/时间上限；允许用户Ctrl+C停止，不将中断记为任务失败。
- 时间惩罚默认initial=0.1 reward/s、growth=0.01 reward/s²、max=1.0 reward/s。使用实际子步耗时积分，跨越强度上限时正确分段。
- 已用时间以t/(t+30)归一化；30只是观测尺度，不是截止时间。任务身份更新为vertical-unlimited-v2。

## Review Focus
- 超过旧30秒仍能继续积分，终止/截断均为false。
- 碰撞或越界的首个子步仍立即停止，时钟只累计实际步数。
- 分段时间惩罚与控制周期划分无关，并能覆盖增长为0及达到强度上限。
- 全局训练预算停止时不伪造回合结束，记录未完成回合并保存模型。
- 无时限验证须有进度；中断保存已有结果与活动回合信息，不产生虚假成功率。

## Task 1: 环境时钟与奖励
Files: src/parking_rl/config.py, env.py, config/default.json, tests/test_env.py
Interfaces: EnvConfig移除max_time，新增time_observation_scale和time_penalty_initial/growth/max；ParkingEnv增加integration_steps，时间观测维度保持6。
- [x] RED: 超过30秒继续、整数时钟、递增代价及跨上限积分、参数拒绝测试失败。
- [x] GREEN: 实现配置、时钟、已用时间观测与时间代价；保留原物理输入投影。
- [x] Verify: pytest tests/test_env.py tests/test_dynamics_geometry.py -q。

## Task 2: 训练和无限验证
Files: training.py, evaluation.py, __main__.py, tests/test_training.py
Interfaces: train_run/evaluate_model签名保持，验证while循环不增设截断。
- [x] RED: 无结束回合的训练预算、验证超过300步仍继续/进度、中断元数据测试失败。
- [x] GREEN: 删除timeout统计，增加活动回合摘要；验证输出进度并在finally记录完成/中断状态。
- [x] Verify: pytest -q；标准CUDA短训练与已知快速终止初值评估。

## Task 3: 文档与交付
Files: README.md, TECHNICAL_PLAN.md, PROGRESS.md, docs/PARAMETERS.md
- [x] 更新时钟示例、26个配置字段、无限验证行为与中断/兼容性说明。
- [x] 全套测试、CLI接口、配置/链接/命令示例核对、差异审查。
- [x] 提交前核对差异与产物清单；不开展长时间效果训练或改写旧运行数据。

交付操作：将实现、必要测试与进度提交并推送main，实际远端同步以交付时终端验证为准。

验证记录：16个RED用例按预期失败；GREEN全套61 passed in 42.55s。标准CUDA入口、环境检查、独立只读审查及文档一致性检查通过。
