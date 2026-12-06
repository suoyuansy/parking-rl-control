# 参数与配置手册

更新日期：2026-12-07。当前任务：`centered-lidar8-parking-v9`。默认横轴20 m、纵轴15 m。本文对应当前源码，不用于旧图像模型。

## 1. 配置来源与生效方式

`EnvConfig`定义43项环境参数，`config/default.json`提供相同的完整示例。新训练或环境检查只有显式指定`--config`才读JSON，否则用代码默认值；不会自动读取项目目录的default.json。

恢复未传配置时，沿用检查点旁的config.json；显式指定时必须与来源完全一致。评估默认沿用来源配置，改变配置需`--allow-config-change`并标记偏差。任务版本不同直接拒绝，不能靠该选项把旧图像模型转成数值模型。

```powershell
Copy-Item -LiteralPath config/default.json -Destination config/experiment.json
parking-rl check-env --config config/experiment.json
parking-rl train --algorithm sac --config config/experiment.json --steps 2000000 --device cpu --render --output output/runs/sac-experiment-001
```

先在VS Code修改副本，再运行。源码参数或配置仅影响下一次启动，已运行进程不自动更新。每次实验使用新的输出目录。v9改为17维观测、中心目标和正反平行停车，奖励定义同时更新；旧v8及更早模型不直接恢复，请新建训练。

## 2. 环境参数完整表

| 字段 | 默认值 | 单位 | 含义 |
|---|---:|---|---|
| `wheelbase` | 2.6 | m | 轴距，航向变化率V*tan(delta)/L中的L |
| `front` | 3.6 | m | 后轴到车头长度；不是前悬 |
| `rear` | 0.8 | m | 后轴到车尾长度；车长为front+rear |
| `width` | 1.8 | m | 整车宽度，决定完整车身碰撞 |
| `control_dt` | 0.1 | s | 每次新动作的一次RK4积分区间；同时改变控制频率 |
| `max_episode_steps` | 10000 | 步 | 单回合截断上限，默认1000仿真秒；不等于整次训练--steps |
| `time_observation_scale` | 30 | s | 时间t/(t+scale)的归一化尺度，不是回合时限 |
| `time_penalty_initial` | 0.1 | 奖励/s | 起始时间成本费率 |
| `time_penalty_growth` | 0.01 | 奖励/s² | 时间成本费率增长斜率 |
| `time_penalty_max` | 1 | 奖励/s | 时间成本最大费率；达到后累计成本仍增长 |
| `direction_change_penalty` | 20 | 奖励/次 | 实际换向扣分幅度，非负；0可作关闭代价对照 |
| `direction_deadband` | 0.02 | m/s | 判定死区，停车及死区内微小速度不清除方向记忆 |
| `shaping_weight` | 10 | 无 | 位姿势函数塑形权重，0关闭塑形 |
| `pose_penalty` | 1 | 奖励/s | 连续平方根位姿误差代价权重 |
| `parking_speed_penalty` | 4 | 奖励/s | 车身进入车位后，面积比例×归一化速度平方的代价权重 |
| `boundary_penalty` | 2 | 奖励/s | 测到世界边界的最大风险代价；最远命中仍有10%风险 |
| `obstacle_penalty` | 2 | 奖励/s | 测到极近邻车的最大风险代价 |
| `obstacle_clearance` | 0.4 | m | 邻车沿射线车身净空阈值，须为有限正数 |
| `v_min` | -1.2 | m/s | 最大倒车速度的负值，必须为有限负数 |
| `v_max` | 1.2 | m/s | 最大前进速度，必须为有限正数 |
| `steering_max` | 0.6 | rad | 前轮转角绝对值物理上限，不是成功阈值 |
| `acceleration_max` | 1 | m/s² | 加速度绝对值上限 |
| `omega_max` | 0.5 | rad/s | 前轮转角速度绝对值上限 |
| `goal_center_x` | 0 | m | 基准目标车位几何中心x，不是目标后轴 |
| `goal_center_y` | 0 | m | 基准目标车位几何中心y，不是目标后轴 |
| `goal_heading` | 1.570796327 | rad | 目标长轴参考方向；相差π视为等价 |
| `scene_width` | 20 | m | 世界横轴宽度，x范围±width/2 |
| `scene_height` | 15 | m | 世界纵轴高度，y范围±height/2 |
| `target_width` | 2.8 | m | 车位横向宽度，决定整车入位区域 |
| `target_depth` | 5.8 | m | 车位沿目标车头方向的长度 |
| `neighbor_spacing` | 2.8 | m | 基准邻车车身中心相对目标中心的左右间距 |
| `randomize_layout` | false | bool | 默认居中固定布局，跨回合不改变；true仅用于可选扩展 |
| `layout_translation` | 0.6 | m | 可选随机布局的各轴平移范围，默认不启用 |
| `layout_rotation` | 0.5235987756 | rad | 可选随机布局的整体航向扰动，±30°，默认不启用 |
| `neighbor_position_jitter` | 0.15 | m | 可选邻车位置扰动，默认不启用 |
| `neighbor_heading_jitter` | 0.05235987756 | rad | 可选邻车航向扰动，±3°，默认不启用 |
| `lidar_range` | 5 | m | 8束测距最大距离，无命中返回该值；也是距离归一化分母 |
| `position_scale` | 25 | m | 目标相对位置归一化固定尺度，须≥世界对角线 |
| `position_tolerance` | 0.3 | m | 成功车身中心到车位中心的距离上限 |
| `heading_tolerance` | 0.1745329252 | rad | 成功车身平行误差上限，默认10°，正反等价 |
| `speed_tolerance` | 0.05 | m/s | 成功停车速度绝对值上限 |
| `hold_steps` | 2 | 步 | 全部成功条件连续满足步数，默认0.2秒，中途不满足归零 |
| `gamma` | 0.995 | 无 | 价值折扣，环境势函数与算法使用同一值 |

所有角度使用弧度。除速度下界、世界中心和方向等有符号值外，尺寸、时间尺度与物理上限为有限正数，随机扰动和时间增长项可为0。回合步数和保持步数必须是正整数，不能用true代替。速度边界必须为有限数且v_min<0<v_max，静止状态位于区间内。gamma在(0,1)，delta上限小于π/2。position_scale至少覆盖世界对角线，当前hypot(20,15)=25 m；增大场景也需相应检查这个尺度。

车位必须能容纳车身，邻车与目标不能相交，组合必须装入场景。配置中的数学范围合法不代表几何一定可构造；若1000次候选仍非法则报错，避免在不可行配置上静默训练。改变车辆尺寸会同时改变目标后轴与传感器中心的偏移(front−rear)/2。

旧字段`steering_tolerance`、`goal_x/y`、`image_width/height`、`integration_dt`、`max_time`、`stage`不再接受。射线数量固定为8，是网络输入协议，不是当前JSON选项；若改数量，须同步改观测协议、测试和任务版本并重新训练。

## 3. 命令行选项

| 选项 | 适用命令 | 默认/含义 |
|---|---|---|
| `--config` | 全部 | 环境JSON，未指定时按上节优先级 |
| `--algorithm sac/ppo` | train、evaluate | 必填，选择算法并核对模型类型 |
| `--output` | train、evaluate | 必填，尚不存在的新目录 |
| `--steps` | train | 2000000，本次新增环境交互预算，跨回合累计 |
| `--seed` | train | 0，训练随机种子 |
| `--device` | train | auto；可显式cpu/cuda，当前小型MLP建议先测cpu |
| `--render` | train | 开启现场窗口，未指定则不绘制 |
| `--resume` | train | 当前v9检查点，恢复权重/优化器/步数到新目录 |
| `--model` | evaluate | 必填，模型zip及同目录来源信息 |
| `--episodes` | evaluate | 100，默认按20000+i种子生成测试案例 |
| `--scenarios` | evaluate | 重放已有scenarios.json，使用其中全部案例，覆盖--episodes选例 |
| `--allow-config-change` | evaluate | 允许并标记显式配置偏差，不允许跨任务版本 |

`check-env`核对Gymnasium/SB3接口，不训练。`evaluate`不自动打开窗口；仅train支持`--render`。没有smoke、demo或stage选项。

## 4. 初值与观测协议

默认车位和邻车固定在世界中央。初值由`env.py::_sample()`生成，范围集中定义在`config.py::START_SAMPLING`；先采样车身中心，再根据实际朝向换算后轴。采样器常量不属于43个EnvConfig字段，但会完整写入训练manifest：

| 分支 | 候选概率 | 位置与朝向 |
|---|---:|---|
| near | 60% | 车位横向±0.25 m，纵向两端±[1,3.5] m；正反朝向各半，加±10° |
| side | 40% | 左右偏移±[3.8,5.2] m，纵向两端±[3.8,4.8] m；横向行驶朝向加±15° |

不再使用全场景global分支。START_SAMPLING中near_probability控制近处比例，near_lateral/near_distance/near_heading_max分别控制近处横向、纵向和角度；side_lateral/side_distance/side_heading_max控制侧方范围，角度常量使用弧度。整车碰撞、越界和已经满足成功位姿的随机候选被拒绝；接受比例因此会变。初始V/delta=0，不保证所有合法状态均可达。显式state和scenario允许指定成功状态，便于诊断。仅state使用当前居中配置，scenario重放完整几何。

17维观测为：目标中心相对自车中心的位置2项，平行方向双角sin/cos，当前V/delta，时间/保持计数，8束距离，最近有效行驶方向。索引0—5及16在[-1,1]，6—15在[0,1]；float32。射线0朝车头，逆时针间隔45°，距离除以5 m，无命中为1。航向特征sin(2alpha)/cos(2alpha)使正反停车等价；目标向量仍在实际车体坐标系中。

不输入历史a/omega或图像；V、delta和最近方向继续保留。时间特征t/(t+30)，保持特征hold_count/2。8束仅提供首次命中局部距离，类型用于奖励与显示，不作为额外网络维度；不能保证完全可观测。

## 5. 奖励权重与终止

目标坐标系中纵向/横向中心误差为e_long/e_lat，alpha为车身与目标长轴差：

`D=sqrt(|e_long|+|e_lat|+0.1*(1-|cos(alpha)|+|sin(alpha)|))`。

D是用户参考公式对正反目标取最小方向差的推广，世界平移旋转后保持一致；物理状态仍以后轴为参考。

| 键 | 定义 |
|---|---|
| shaping | shaping_weight*(gamma*Phi_next−Phi_before)，Phi=−D |
| pose | −pose_penalty*D_next*dt |
| parking_speed | −parking_speed_penalty*车身在位面积比例*(V/V_limit)^2*dt |
| boundary | −boundary_penalty*最大边界风险*dt |
| near_obstacle | −obstacle_penalty*最大邻车风险*dt |
| time | −integral min(time_max,time_initial+growth*t)dt |
| direction_change | 实际换向一次扣direction_change_penalty |
| terminal | 成功+100，碰撞/越界−100，10000步截断0 |

边界风险只取真实boundary命中：`0.1+0.9*(1-d/lidar_range)`；无命中为0，越近越重。邻车风险只取obstacle命中：扣除中心到车体边缘的射线段后，`max(1-clearance/obstacle_clearance,0)^2`。两类风险分别取最大一束，不累加所有束。正常居中停车两侧约1 m净空，高于0.4 m阈值。8束可能漏检，完整车身碰撞检查始终独立。

入位速度代价在车身部分进入车位时即逐渐生效，前进和倒车都惩罚过快；离开车位且无面积重叠时该项为0。没有重复占位正奖励，也没有控制幅度/同方向控制变化代价。所有运行代价乘dt，换向按事件计费。方向死区只影响事件检测，不裁剪物理速度。

成功要求整车在位安全、中心误差≤0.30 m、平行误差≤10°、|V|≤0.05 m/s，连续2帧；不再强制前轮回正。物理转角上限0.6 rad仍有效。成功/碰撞/越界优先于步数截断。真实终止Phi_next=0；截断保留实际后继势函数并自举，gamma与算法一致。

## 6. 网络与算法超参数

全部显式算法设置在`training.py::_settings()`，尚未开放到JSON/CLI。未覆写的SB3参数沿用本机版本默认值，运行manifest记录依赖版本与显式设置；检查点保存SB3模型设置。

| 共同设置 | 值 | 含义 |
|---|---:|---|
| policy | MlpPolicy | 直接读取17维数值，不含CNN |
| net_arch | [128,128] | Actor/价值网络隐藏层 |
| learning_rate | 0.0003 | 优化器学习率 |
| gamma | 0.995 | 来自环境配置，控制远期回报折扣 |
| PyTorch CPU线程 | 2 | build_model设置 |

| SAC设置 | 值 | 含义 |
|---|---:|---|
| buffer_size | 50000 | 环境转移条数，满后循环覆盖 |
| learning_starts | 5000 | 前5000步随机探索，块末满足阈值再学习 |
| train_freq | 32 | 每32次交互集中更新，不等完整回合 |
| gradient_steps | 8 | 每次集中更新执行8个梯度批量 |
| batch_size | 128 | 每个梯度批量从整个池随机抽128条 |
| ent_coef | auto | 自动调整探索熵系数 |
| tau（框架默认） | 0.005 | 目标Q软更新系数 |

首次更新在5024步后。每8次更新仅消耗8个随机批量，不是完整回放池8个epoch。一个交互块内Actor权重不变，但按每步新观测重新采样动作。

| PPO设置 | 值 | 含义 |
|---|---:|---|
| n_steps | 1024 | 单环境每轮采样的rollout长度 |
| batch_size | 128 | 将rollout划分的小批大小 |
| n_epochs | 10 | 同一rollout重复优化次数 |
| gae_lambda | 0.95 | 广义优势估计平滑参数 |
| clip_range | 0.2 | 新旧策略概率比裁剪幅度 |
| ent_coef | 0.01 | 策略熵权重 |

两算法激活函数采用SB3各自默认：SAC为ReLU，PPO为Tanh。它们使用相同隐藏层尺寸不代表优化方法或激活相同。PPO的一个epoch是遍历当前rollout，不是一次完整泊车。

## 7. 固定运行设置与文件

| 设置 | 当前值/位置 |
|---|---|
| 进度打印 | 每1000累计环境步，RunCallback |
| 统计窗口 | 最近最多100个完整回合 |
| 保存检查点 | 每10000累计环境步，训练终止时另存model |
| 训练同步评估 | 无，手动调用evaluate |
| 测试种子 | 20000+i，同一固定布局上的不同小车初值，完整案例写scenarios.json |
| 窗口频率 | 最多10 fps，不sleep等待真实仿真秒 |
| 车身填充透明度 | rendering.py的EGO_FILL_ALPHA=90；范围0—255，约35%不透明度；边框、车头标记保持不透明 |
| 轨迹采样 | 每次完整0.1 s控制步，不做内部0.01 s采样 |
| world/target/邻车及目标 | Scene.to_dict/from_dict完整序列化 |
| 训练终止/未完成回合 | episodes.jsonl与manifest分别保存 |

stats中的return_mean是窗口内完整回合累计奖励均值，success/collision/out_of_bounds/step_limit为对应回合比例；duration_mean是仿真时长均值；position_error_mean和heading_error_mean是各回合末误差均值。TRAIN PROGRESS的elapsed/ETA/speed表示现实耗时与吞吐。

每个回合的场景快照保存的是初始状态及固定地图，回合运行中的车辆状态另行记录。恢复模型不接续上次未完成场景，不恢复回放，SAC再次预热来源learning_starts。

## 8. 调参顺序与效率

1. 先固定场景配置、测试场景文件和训练种子，完成至少一次真实学习评估。本轮默认2000000步；以独立成功率和失败轨迹判断是否继续，不把步数当作效果保证。
2. 看碰撞/越界、超限、终点姿态及成功样本，而不只看return。若多数预算耗在10000步的慢行回合，依据失败轨迹决定是否缩短上限或重设时间成本。
3. 调整预算或奖励时一次改变一类因素；比较同一scenarios.json，保留至少种子0/1/2的结果。
4. 学习更新不足时再对照train_freq/gradient_steps；提高gradient_steps会增加计算量并改变经验复用率，不能只把它当显示速度参数。
5. 当前MLP小，先对照cpu与cuda。关闭render通常减轻绘图负担，减少网络层数、batch或更新次数则同时改变学习算法，需要另做性能评估。
6. 泛化不足时扩展布局分布与测试范围；遮挡导致局部观测歧义时再考虑堆叠历史或循环网络。不能只扩大随机范围就认定泛化完成。

数值回放中50,000条当前/后继17维float32观测合计6,800,000字节，另有动作、奖励等数组开销；没有原先的图像回放。这不意味着GPU必然更快。

完整设计见[TECHNICAL_PLAN.md](../TECHNICAL_PLAN.md)，验证证据与未完成事项见[PROGRESS.md](../PROGRESS.md)。
