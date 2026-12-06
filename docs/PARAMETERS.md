# 参数与配置手册

更新日期：2026-12-06。当前任务：`bidirectional-reversal-v8`。默认横轴20 m、纵轴15 m。本文对应当前源码，不用于旧图像模型。

## 1. 配置来源与生效方式

`EnvConfig`定义38项环境参数，`config/default.json`提供相同的完整示例。新训练或环境检查只有显式指定`--config`才读JSON，否则用代码默认值；不会自动读取项目目录的default.json。

恢复未传配置时，沿用检查点旁的config.json；显式指定时必须与来源完全一致。评估默认沿用来源配置，改变配置需`--allow-config-change`并标记偏差。任务版本不同直接拒绝，不能靠该选项把旧图像模型转成数值模型。

```powershell
Copy-Item -LiteralPath config/default.json -Destination config/experiment.json
parking-rl check-env --config config/experiment.json
parking-rl train --algorithm sac --config config/experiment.json --steps 300000 --device cpu --render --output output/runs/sac-experiment-001
```

先在VS Code修改副本，再运行。源码参数或配置仅影响下一次启动，已运行进程不自动更新。每次实验使用新的输出目录。v8新增方向记忆观测与换向奖励，旧v7及更早模型不直接恢复，请新建训练。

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
| `v_min` | -1.2 | m/s | 最大倒车速度的负值，必须为有限负数 |
| `v_max` | 1.2 | m/s | 最大前进速度，必须为有限正数 |
| `steering_max` | 0.6 | rad | 前轮转角绝对值物理上限，不是成功阈值 |
| `acceleration_max` | 1 | m/s² | 加速度绝对值上限 |
| `omega_max` | 0.5 | rad/s | 前轮转角速度绝对值上限 |
| `goal_center_x` | 0 | m | 基准目标车位几何中心x，不是目标后轴 |
| `goal_center_y` | -4.6 | m | 基准目标车位几何中心y，不是目标后轴 |
| `goal_heading` | 1.570796327 | rad | 目标车头航向；基准π/2即朝上 |
| `scene_width` | 20 | m | 世界横轴宽度，x范围±width/2 |
| `scene_height` | 15 | m | 世界纵轴高度，y范围±height/2 |
| `target_width` | 2.8 | m | 车位横向宽度，决定整车入位区域 |
| `target_depth` | 5.8 | m | 车位沿目标车头方向的长度 |
| `neighbor_spacing` | 2.8 | m | 基准邻车车身中心相对目标中心的左右间距 |
| `randomize_layout` | false | bool | 默认底部固定布局，跨回合不改变；true仅用于可选扩展 |
| `layout_translation` | 0.6 | m | 可选随机布局的各轴平移范围，默认不启用 |
| `layout_rotation` | 0.5235987756 | rad | 可选随机布局的整体航向扰动，±30°，默认不启用 |
| `neighbor_position_jitter` | 0.15 | m | 可选邻车位置扰动，默认不启用 |
| `neighbor_heading_jitter` | 0.05235987756 | rad | 可选邻车航向扰动，±3°，默认不启用 |
| `lidar_range` | 5 | m | 18束测距最大距离，无命中返回该值；也是距离归一化分母 |
| `position_scale` | 25 | m | 目标相对位置归一化固定尺度，须≥世界对角线 |
| `position_tolerance` | 0.15 | m | 成功后轴位置误差上限 |
| `heading_tolerance` | 0.1745329252 | rad | 成功车身航向误差上限，默认10° |
| `speed_tolerance` | 0.05 | m/s | 成功停车速度绝对值上限 |
| `steering_tolerance` | 0.15 | rad | 成功前轮回正误差上限，默认约8.59° |
| `hold_steps` | 5 | 步 | 全部成功条件连续满足步数，默认0.5秒，中途不满足归零 |
| `gamma` | 0.995 | 无 | 价值折扣，环境势函数与算法使用同一值 |

所有角度使用弧度。除速度下界、世界中心和方向等有符号值外，尺寸、时间尺度与物理上限为有限正数，随机扰动和时间增长项可为0。回合步数和保持步数必须是正整数，不能用true代替。速度边界必须为有限数且v_min<0<v_max，静止状态位于区间内。gamma在(0,1)，delta上限小于π/2。position_scale至少覆盖世界对角线，当前hypot(20,15)=25 m；增大场景也需相应检查这个尺度。

车位必须能容纳车身，邻车与目标不能相交，组合必须装入场景。配置中的数学范围合法不代表几何一定可构造；若1000次候选仍非法则报错，避免在不可行配置上静默训练。改变车辆尺寸会同时改变目标后轴与传感器中心的偏移(front−rear)/2。

旧字段`goal_x/y`、`image_width/height`、`integration_dt`、`max_time`、`stage`不再接受。射线数量固定为18，是网络输入协议，不是当前JSON选项；若改数量，须同步改观测协议、测试和任务版本并重新训练。

## 3. 命令行选项

| 选项 | 适用命令 | 默认/含义 |
|---|---|---|
| `--config` | 全部 | 环境JSON，未指定时按上节优先级 |
| `--algorithm sac/ppo` | train、evaluate | 必填，选择算法并核对模型类型 |
| `--output` | train、evaluate | 必填，尚不存在的新目录 |
| `--steps` | train | 300000，本次新增环境交互预算，跨回合累计 |
| `--seed` | train | 0，训练随机种子 |
| `--device` | train | auto；可显式cpu/cuda，当前小型MLP建议先测cpu |
| `--render` | train | 开启现场窗口，未指定则不绘制 |
| `--resume` | train | 当前v8检查点，恢复权重/优化器/步数到新目录 |
| `--model` | evaluate | 必填，模型zip及同目录来源信息 |
| `--episodes` | evaluate | 100，默认按20000+i种子生成测试案例 |
| `--scenarios` | evaluate | 重放已有scenarios.json，使用其中全部案例，覆盖--episodes选例 |
| `--allow-config-change` | evaluate | 允许并标记显式配置偏差，不允许跨任务版本 |

`check-env`核对Gymnasium/SB3接口，不训练。`evaluate`不自动打开窗口；仅train支持`--render`。没有smoke、demo或stage选项。

## 4. 初值与观测协议

默认车位和邻车位置固定，每回合只采样小车初值。初值分支参数目前位于`env.py::_sample()`，按目标坐标系生成，不是世界绝对坐标：

| 候选分支 | 右偏移/m | 前向距离/m | 航向误差 |
|---|---|---|---|
| near | ±0.15 | 0.6—3.6 | ±5° |
| offset | ±0.6 | 2.0—4.2 | ±15° |
| right/left | ±(3.1—3.8) | 4.7—5.3 | 右侧目标航向−90°、左侧+90°，另加±5° |

三个候选分支各1/3，左右各半；拒绝非法整车初值后接受比例可能变化。初始V/delta为0，状态几何合法不等于已证明可达。仅传`reset(options={'state':...})`底部固定布局；布局连同初值使用`scenario`重放。

默认静止回正时q=[0,0]保持，q=[1,0]前进，q=[-1,0]倒车；边界处仍按可执行区间映射。正速度除以前进上限v_max，负速度除以abs(v_min)，允许两方向上限不同。

观测顺序固定为目标车体相对位置2项、目标航向差sin/cos、当前V/delta、时间/保持计数、18束距离及最近有效行驶方向，共27项。没有历史加速度或历史转角速度，也没有图像；索引26追加最近有效行驶方向，停车后仍保留。默认测距以5 m为最大量程和归一化分母，量程内未命中为1，射线0指向车头，逆时针每20°一束。车体前向/左向与初值表中的前向/右向要区分符号。

18束只提供局部距离，可能遮挡或漏过薄小物体，不承诺完全可观测。评估轨迹额外记录真实全局状态以便分析，但这些全局诊断量不进入策略。

## 5. 奖励权重与终止

| 项目 | 当前定义 | 修改位置 |
|---|---|---|
| 势函数 | `Phi=−[min(d/10,2)+0.5(1−cos(angle))]` | env.py::_potential |
| 塑形 | `10(gamma×Phi_next−Phi)` | env.py::step |
| 时间 | `−∫min(max,initial+growth×t)dt` | 三个time_penalty配置 |
| 成功 | +100 | env.py::step |
| 碰撞或越界 | −100 | env.py::step |
| 10000步截断 | 无额外终端奖惩 | max_episode_steps及step |
| 实际换向 | 每次−direction_change_penalty，默认−20 | direction_change奖励项 |
| 控制幅度、同方向控制变化、测距近障 | 不设这些代价 | 奖励字典为shaping/time/direction_change/terminal |

方向记忆为−1/0/+1，首次起步不罚；有效行驶方向跨死区改变时仅罚一次，停车不清除记忆，因此先停再换向也计罚。同方向加速度变号、转角或转角速度变化不计此项。死区不修改物理速度；方向阈值须小于两方向速度上限，罚分和阈值均为有限非负数。

真实终止后Phi_next=0；截断后Phi_next保留，SB3从实际末观测自举。改变gamma时保持环境与算法一致。原题的平滑性仍应通过控制曲线评估，删掉代价后程序不保证小车控制平滑。

时间成本的增长率是费率增长，不是累计成本增长上限；默认90秒后费率固定1，每个0.1秒动作仍继续扣0.1。原地不动也有时间成本，但不保证策略一定避免缓行，需通过实际学习验证。

## 6. 网络与算法超参数

全部显式算法设置在`training.py::_settings()`，尚未开放到JSON/CLI。未覆写的SB3参数沿用本机版本默认值，运行manifest记录依赖版本与显式设置；检查点保存SB3模型设置。

| 共同设置 | 值 | 含义 |
|---|---:|---|
| policy | MlpPolicy | 直接读取27维数值，不含CNN |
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

1. 先固定场景配置、测试场景文件和训练种子，完成至少一次真实学习评估。300000步可作为起点，但不保证足够。
2. 看碰撞/越界、超限、终点姿态及成功样本，而不只看return。若多数预算耗在10000步的慢行回合，依据失败轨迹决定是否缩短上限或重设时间成本。
3. 调整预算或奖励时一次改变一类因素；比较同一scenarios.json，保留至少种子0/1/2的结果。
4. 学习更新不足时再对照train_freq/gradient_steps；提高gradient_steps会增加计算量并改变经验复用率，不能只把它当显示速度参数。
5. 当前MLP小，先对照cpu与cuda。关闭render通常减轻绘图负担，减少网络层数、batch或更新次数则同时改变学习算法，需要另做性能评估。
6. 泛化不足时扩展布局分布与测试范围；遮挡导致局部观测歧义时再考虑堆叠历史或循环网络。不能只扩大随机范围就认定泛化完成。

数值回放中50,000条当前/后继27维float32观测合计10,800,000字节，另有动作、奖励等数组开销；没有原先的图像回放。这不意味着GPU必然更快。

完整设计见[TECHNICAL_PLAN.md](../TECHNICAL_PLAN.md)，验证证据与未完成事项见[PROGRESS.md](../PROGRESS.md)。
