# Parking RL Control

智能控制课程自动泊车项目。使用 Python 建立二维静态泊车仿真，调用 Stable-Baselines3 的 SAC 和 PPO 学习加速度、前轮转角速度控制。当前版本使用 **17维数值观测与8束测距**，图像仅用于训练现场展示。

当前任务：`centered-lidar8-parking-v9`。已实现居中固定布局、扩展随机起点、车头/车尾均可入位、两帧低速成功和融合奖励。实现验证与学习性能分别记录在[项目进度](PROGRESS.md)，历史模型和日志保留。

## 1. 任务与范围

依据[课程原始任务](docs/assignment/20261118-《智能控制》课外作业.doc)，建立五状态车辆运动学、完整车身碰撞约束与连续控制策略。目标车位及邻车固定在场景中央，每回合随机生成受控车的初始位置和朝向。

当前未覆盖动态交通、迷宫式全局寻路或任意起点的可达性保证。后续在垂直泊车验收后扩展平行泊车。原题提及平滑性，现按用户要求移除控制幅度和同方向控制变化代价，仍记录控制变化用于最终报告。

## 2. 文档入口

| 文档 | 内容 |
|---|---|
| [TECHNICAL_PLAN.md](TECHNICAL_PLAN.md) | 场景、坐标、观测、动作、奖励、学习流程及验收 |
| [PROGRESS.md](PROGRESS.md) | 最新验证证据、历史结果、待完成工作 |
| [docs/PARAMETERS.md](docs/PARAMETERS.md) | 全部43个配置字段、命令选项、算法超参数及调整建议 |
| [本次实施计划](docs/superpowers/plans/2026-12-06-centered-lidar8-reward.md) | 居中布局、8束感知、位姿与风险奖励、两帧成功 |
| [换向惩罚历史计划](docs/superpowers/plans/2026-12-06-direction-change-penalty.md) | 0.1秒、每次换向扣20分与方向记忆 |
| [旧版试运行报告](docs/experiments/PILOT_REPORT.md) | 历史图像任务的链路与失败记录，不代表当前策略效果 |

## 3. 场景与感知

![居中泊车场景与8束测距](docs/assets/static-lidar-scene.png)

场景为20 × 15 m长方形，坐标范围 `[-10,10] × [-7.5,7.5]`。除邻车实体外，内部均可行驶，已取消旧版T形道路及不可行驶区域。完整车身越过长方形边界即失败，位置不裁回边界。

基准目标车位中心为(0,0)，尺寸2.8 × 5.8 m，长轴沿y方向；两辆邻车车身中心为(-2.8,0)、(2.8,0)。车辆长4.4 m、宽1.8 m，后轴到车身中心偏移1.4 m。车位范围为 `x∈[-1.4,1.4]、y∈[-2.9,2.9]`，组合两侧及上下都留有行驶空间。车头朝上时，理想后轴为(0,-1.4)；车头朝下时，理想后轴为(0,1.4)。两种姿态均对应车身中心(0,0)，成功判断不区分车头和车尾。

绿色大框是成功判定区域，内部细框是理想车身参考，均不参与测距或碰撞；深色实体为邻车，蓝色半透明矩形为受控车，车身下方的红色后轴轨迹仍可看见。车位内的绿色线段标记长轴方向，不指定唯一车头朝向。

默认 `randomize_layout=false`：目标车位和邻车跨回合不平移、不旋转、不偏移，回合内保持静止。每回合重新采样小车的位置与朝向，候选分布改为近处60%、侧方40%，不再从整个场景任意位置和任意朝向出发。近处中心横向偏移±0.25 m、纵向距车位中心1—3.5 m，覆盖车位两端，正反朝向各半并加±10°扰动；侧方中心左右偏移3.8—5.2 m，纵向位于两端3.8—4.8 m，朝向沿横向并加±15°扰动。前轮转角与速度初始为0。小车沿用现有矩形外形、尺寸和五状态运动学。随机布局参数仅保留为可选扩展，默认不启用。

![固定居中布局下的不同小车起点](docs/assets/static-layouts.png)

8束射线以车身几何中心为原点，随车体旋转，覆盖360°，角间隔45°，最大量程5 m。射线0指向车头，序号递增为逆时针。橙色点表示命中邻车，紫色点表示命中场景边界，空心点表示量程内无命中；虚线圆表示感知范围。每束只返回最近命中，不能穿透邻车探测其后方的边界。

射线长度是传感器中心到命中点的距离，**不等于车身与障碍物的最小间隙**。策略输入使用这8个距离；奖励另按命中类型处理：测到边界就有惩罚且越近越重，邻车仅在扣除车体内部射线长度后的净空小于0.40 m时惩罚。正常居中停放时，两侧邻车约有1.0 m车身间隙，不触发邻车近距离代价。8束属于稀疏局部感知，完整车身几何检查独立执行，碰撞或越界仍立即结束回合。

## 4. 状态、动作与奖励

车辆物理状态为 `[x,y,theta,V,delta]`，位置参考后轴中心；V>0前进、V<0倒车，允许先制动至零再换向。位姿奖励和成功误差使用车身几何中心，避免反向停车时后轴目标发生冲突。

| 观测索引 | 数值 | 处理 |
|---|---|---|
| 0、1 | 车位中心相对车身中心的位置 | 转到当前车体坐标系后除以25 m；前方为正x，左侧为正y |
| 2、3 | 目标长轴与车身方向差α | sin(2α)、cos(2α)，使相差180°的朝向等价 |
| 4 | 当前车速 | 正速度除以前进上限，负速度除以倒车上限绝对值，默认均为1.2 |
| 5 | 当前前轮转角 | delta/0.6 |
| 6 | 已用回合时间 | t/(t+30)，不是30秒截止 |
| 7 | 成功保持计数 | hold_count/2 |
| 8—15 | 8束测距 | 距离/5，无命中为1 |
| 16 | 最近有效行驶方向 | 前进+1、倒车−1、从未起步0；停车时保留 |

不输入场景图、世界绝对坐标及历史加速度/转角速度。相对位置和方向可减少坐标依赖；稀疏局部测距存在遮挡，不能据此保证任意地图泛化。

策略输出 `q=[q_a,q_omega]∈[-1,1]^2`，映射到当前可执行的加速度和前轮转角速度区间，满足 `V∈[-1.2,1.2]` m/s、`|delta|≤0.6` rad、`|a|≤1` m/s²、`|omega|≤0.5` rad/s。边界处 `q=0` 表示可执行区间中点，未必是零输入；静止且前轮回正时，`q=[0,0]`保持不动，`q=[1,0]`前进，`q=[-1,0]`倒车。

每步执行一次0.1 s RK4更新，然后检查完整车身、计算奖励和下一观测；不等待现实0.1 s，不设0.01 s内部小步。动作后的同一次测距同时用于奖励和下一观测。

参考外部项目的平方根位姿代价，并在原有塑形上融合连续反馈。先把车身中心误差变换到目标坐标系，得到纵向/横向误差 `e_long、e_lat`，定义：

`D = sqrt(|e_long| + |e_lat| + 0.1 × (1 - |cos(α)| + |sin(α)|))`

角度项是原正弦/余弦差分别对正向和反向目标取较小值后的等价形式，α与α+π的代价相同。采用目标坐标系保持整体旋转、平移后的奖励一致。

| 分项 | 当前计算 |
|---|---|
| `shaping` | `10 × (gamma × Phi_next - Phi_current)`，Phi=−D |
| `pose` | `−D × dt`，持续提供位姿误差反馈 |
| `parking_speed` | `−4 × overlap × (V/V_limit)² × dt`，overlap为车身面积落入车位的比例 |
| `boundary` | 测到边界即扣分，按距离增强，默认每秒最大2分 |
| `near_obstacle` | 测到邻车且沿射线车身净空<0.40 m才扣分，默认每秒最大2分 |
| `time` | `−∫min(1,0.1+0.01t)dt`，保留递增时间代价 |
| `direction_change` | 每次实际前进↔倒车扣20分，速度死区±0.02 m/s |
| `terminal` | 成功+100，碰撞/越界−100，步数截断无额外终端扣分 |

首次起步、停车及同方向控制变化不计换向。速度惩罚随车身进入车位而逐渐增强，前进和倒车按速度平方处理；不设置每步可重复领取的车位占用正奖励。真实终止后Phi_next=0；步数截断保留实际后继势函数并自举。雷达风险取最危险的一束，不累加束数。详细公式和参数见[技术方案](TECHNICAL_PLAN.md)及[参数手册](docs/PARAMETERS.md)。

成功要求：**整车在车位内、车身中心误差≤0.30 m、车身与车位长轴的平行误差≤10°、|V|≤0.05 m/s，连续两帧满足**，默认为0.2仿真秒。车头朝上或朝下均可，不要求前轮回正；前轮物理转角范围仍受限制。任意一帧不满足条件，保持计数归零。每回合最多10000步，成功/碰撞/越界优先于步数截断。

## 5. 安装与运行（Windows、VS Code、Conda）

现有 `parking-rl` Conda 环境继续使用，无需重建。首次安装的完整命令如下。

### 5.1 安装与验证

**第1步：打开项目和新终端。**

在 VS Code 中打开 `parking-rl-control` 文件夹。关闭仍显示 `(.venv)` 的旧终端，使用“终端 → 新建终端”重新打开 PowerShell。不要继续使用旧终端中保留的虚拟环境变量。

```powershell
conda --version
cd "C:\Users\SuoYuan\Desktop\国科大研一\课程\智能控制\课程大作业\parking-rl-control"
```

如果提示找不到 `conda`，先打开开始菜单中的 Anaconda Prompt 或 Miniconda Prompt，在其中执行后续命令。若希望 VS Code 的 PowerShell 也能识别 Conda，在该 Prompt 中手动执行一次 `conda init powershell`，然后彻底退出并重新打开 VS Code。若尚未安装 Conda，先按 [Miniconda 官方说明](https://www.anaconda.com/docs/getting-started/miniconda/install)安装 Windows 版本。

**第2步：创建并激活 Conda 环境。**

```powershell
conda create -n parking-rl python=3.12 pip
conda activate parking-rl
```

创建过程中出现 `Proceed ([y]/n)?` 时输入 `y` 并回车。激活后终端前缀应显示 `(parking-rl)`。这是名为 `parking-rl` 的独立环境，默认由 Conda 管理其存放位置。

检查当前 Python 确实来自新环境：

```powershell
python --version
python -c "import sys; print(sys.executable)"
pip --version
```

版本应为 Python 3.12.x，解释器路径通常包含 `envs\parking-rl\python.exe`，pip 的路径也应位于同一环境中；如自定义了 Conda 环境目录，以 `conda env list` 显示的路径为准。

**第3步：让 VS Code 使用这个解释器。**

确认已安装 Microsoft 的 Python 扩展，按 `Ctrl+Shift+P`，运行 `Python: Select Interpreter`，选择名为 `parking-rl` 的 Conda 环境。若列表未出现，选择“输入解释器路径”，填入上一步打印的路径。随后新建一个终端，执行 `conda activate parking-rl`，再核对一次 `sys.executable`。

**第4步：安装 PyTorch 和项目依赖。**

先确认终端在包含 `pyproject.toml` 的项目根目录，且环境已激活。

命令约定：安装使用 `pip`，测试使用 `pytest`，项目使用 `parking-rl` 启动。以下命令均在激活后的 Conda 环境中执行。

```powershell
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[test]"
```

上面采用 PyTorch 官方 CUDA 12.8 安装源，作为当前 NVIDIA RTX 3050 Laptop GPU 电脑的配置起点。PyTorch 的具体版本以安装结果为准。若使用没有兼容 NVIDIA GPU 的电脑，将安装 `torch` 的那一行替换为以下 CPU 命令，两条选择一条即可：

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

`-e ".[test]"` 会安装项目及测试依赖，并在当前环境中注册 `parking-rl` 命令。后续源码修改会直接生效；依赖或命令入口配置改变后，需要重新执行这条安装命令。现有可编辑安装会直接加载本次源码，无需重建 Conda 环境。

**第5步：验证依赖、GPU 和环境接口。**

```powershell
pip check
python -c "import torch; print('torch:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
pytest -q
parking-rl check-env
parking-rl --help
```

`pip check` 应报告无依赖冲突，测试应全部通过，`check-env` 应完成环境检查。GPU 版还应输出 `CUDA available: True` 和显卡名称；若为 False，先核对安装的 PyTorch、当前解释器和驱动，再开始 GPU 训练。最新测试结果见 [项目进度](PROGRESS.md)；没有CUDA时，2项GPU训练用例会自动跳过。新安装或依赖变更后仍需以本机实际验证为准。

保存恢复测试分别覆盖CPU训练和CUDA训练后恢复到CPU：先严格核对权重，再在同一设备比较推理输出。`deterministic=True` 固定动作选择方式，CPU与GPU的浮点计算仍可能有微小差异，不能据此认定模型保存失败。[PyTorch数值精度说明](https://docs.pytorch.org/docs/main/notes/numerical_accuracy.html)

**第6步：启动带窗口的训练。**

```powershell
parking-rl train --algorithm sac --config config/default.json --steps 2000000 --seed 0 --device cpu --render --output output/runs/sac-center8-restricted-2m-seed0-001
```

该命令从头训练当前数值策略。目录必须尚不存在，重复运行时修改编号。小型MLP可用CPU，若需要GPU将 `--device cpu` 改为 `--device cuda`；以本机实测吞吐决定设备，GPU不一定更快。本轮预算由30万提高至200万步，约为原来的6.67倍，不保证收敛。

以后打开项目，执行 `conda activate parking-rl` 即可使用命令。启动入口是 `parking-rl`，不直接运行 `src/parking_rl/__main__.py`。若找不到命令，核对解释器并执行 `pip install -e ".[test]"`。

默认整次训练预算现为200万环境交互步，单回合仍最多10000步。SAC与PPO分别运行，命令均带可视化窗口。

### 5.2 学习策略与训练节奏

两算法共用数值观测、环境和动作映射，网络均为两层128单元MLP，未使用CNN、PSO、模仿学习或课程阶段切换。

| 设置 | SAC | PPO |
|---|---|---|
| 策略 | 随机Actor、双Q、目标Q，自动熵系数 | 随机Actor、V价值函数 |
| 采样与更新 | 前5000步随机动作；随后每采集32步集中更新8次 | 每采集1024步，优化10个epoch |
| 每次梯度的批量 | 从整个回放池随机抽128条 | rollout按128条分小批 |
| 经验复用 | 容量50000，旧经验循环覆盖 | 只用当前rollout |
| 共同参数 | 学习率0.0003、gamma=0.995 | 学习率0.0003、gamma=0.995 |

SAC的8次更新不是遍历整个回放池8遍；PPO的10个epoch是对当前1024条数据做10遍训练。策略按观测逐步选动作，采集块内权重不变，更新不重置回合。首次SAC更新发生在完成5024步后。`--steps` 为整次训练新增交互预算，跨回合累计；SAC按32步块完成，最多多31步，PPO按1024步rollout完成，最多多1023步。

```powershell
parking-rl train --algorithm ppo --config config/default.json --steps 2000000 --seed 0 --device cpu --render --output output/runs/ppo-center8-restricted-2m-seed0-001
```

每1000步输出进度、现实耗时、速度及最近最多100个完整回合的指标（含平均换向次数）；每10000步保存检查点和latest。回合成功、碰撞、越界或截断后，在固定布局上重新采样小车初值。全局预算耗尽时仍未结束的回合单独记入manifest，不算完整回合或失败。训练中及训练结束后均不自动评估。

参考项目的预算来源如下，均为作者文档或代码设置，未独立核验其实际训练消耗：

- Fan-Treasure/Auto-Parking的[README](https://github.com/Fan-Treasure/Auto-Parking/blob/95ec14e79830af12fae6ba534be42ae4226a3c89/Auto-Parking/README_cn.md)说明常规DQN任务200万步、随机起点任务500万步；其[主训练脚本](https://github.com/Fan-Treasure/Auto-Parking/blob/95ec14e79830af12fae6ba534be42ae4226a3c89/Auto-Parking/RL_parking/train.py)默认200万步，[独立PPO脚本](https://github.com/Fan-Treasure/Auto-Parking/blob/95ec14e79830af12fae6ba534be42ae4226a3c89/Auto-Parking/RL_parking/ppo_agent.py)默认500万步。
- 同仓库的[SAC+HER脚本](https://github.com/Fan-Treasure/Auto-Parking/blob/95ec14e79830af12fae6ba534be42ae4226a3c89/Auto-Parking/RL_parking/sac_her_agent.py)为10万步，使用不同的highway-env环境。
- gdjunnan/Automatic-Parking-by-Reinforcement-Learning-PPO的[main.m](https://github.com/gdjunnan/Automatic-Parking-by-Reinforcement-Learning-PPO/blob/280b090ff49429d017302fa1e353ceb54f0a8a5f/step3强化学习下自动泊车项目/main.m)最多1000回合、每回合200步，即交互上限20万步；[随附MLX示例](https://github.com/gdjunnan/Automatic-Parking-by-Reinforcement-Learning-PPO/blob/280b090ff49429d017302fa1e353ceb54f0a8a5f/step3强化学习下自动泊车项目/TrainAutomaticParkingValetExample.mlx)另一配置为10000回合、每回合200步，即最多200万步，并可按平均奖励提前停止。

这些任务的控制方式、成功条件和回合长度不同，不能直接按“轮数”比较效率。

本项目使用`--steps`规定整次交互预算，回合数不固定。200万步下，SAC大约执行(2000000−5000)/32×8≈49.9万次梯度更新；PPO约1954个rollout、每个10个epoch，即19540个rollout内epoch。PPO每个epoch含多个小批次更新，这些都不是泊车回合数。

### 5.3 恢复与固定场景评估

只恢复当前 `centered-lidar8-parking-v9` 模型，使用新输出目录：

```powershell
parking-rl train --algorithm sac --steps 2000000 --device cpu --render --resume output/runs/sac-center8-restricted-2m-seed0-001/model.zip --output output/runs/sac-center8-restricted-resumed-001
```

恢复权重、优化器和累计步数，沿用来源配置；不恢复经验回放、完整随机数流或未完成场景。SAC重新预热来源配置中的5000步。本版任务升为v9，观测改为17维且重定义中心误差、朝向和奖励；旧v8及更早检查点不能直接续训或进入当前评估。旧模型和日志保留，请从当前default.json新建训练。

独立评估使用确定性动作，默认按种子20000+i生成固定布局上的100个小车测试初值，保存完整布局及初始状态。要比较不同模型，显式重放同一个测试集合：

```powershell
parking-rl evaluate --algorithm sac --model output/runs/sac-center8-restricted-2m-seed0-001/model.zip --episodes 100 --output output/evaluation/sac-center8-restricted-2m-seed0-001
parking-rl evaluate --algorithm ppo --model output/runs/ppo-center8-restricted-2m-seed0-001/model.zip --scenarios output/evaluation/sac-center8-restricted-2m-seed0-001/scenarios.json --output output/evaluation/ppo-center8-restricted-2m-seed0-001
```

`--scenarios` 优先使用文件内全部案例，此时 `--episodes` 不参与选例。结果包含 `scenarios.json`、初值、逐步轨迹（含8束距离）、逐回合结果、汇总和首例图像。保存的场景还可通过Python接口 `reset(options={'scenario':case})` 重放；仅传 `state` 则使用居中基准场景。

评估不打开实时窗口；训练窗口通过 `--render` 开启。评估也遵守10000步上限，Ctrl+C中断时只汇总完整回合，不生成完整实验的成功率汇总。显式改动物理配置需加 `--allow-config-change`，并在结果中标记。

### 5.4 参数修改与速度

环境的43个字段在 `config/default.json`，只有显式传入 `--config` 才读取该文件；未指定时使用代码默认值。训练恢复和模型评估优先读取来源配置。

```powershell
Copy-Item -LiteralPath config/default.json -Destination config/experiment.json
parking-rl check-env --config config/experiment.json
parking-rl train --algorithm sac --config config/experiment.json --steps 2000000 --device cpu --render --output output/runs/sac-experiment-001
```

先编辑复制的JSON再运行。几何、测距、时间、成功阈值在配置中调整；学习率、网络层数、SAC采样更新比和PPO rollout参数在 `training.py::_settings()` 调整。完整含义与调参顺序见[参数手册](docs/PARAMETERS.md)。

去掉 `--render` 可减少绘图开销，窗口最多约10 fps，训练不等待画面刷新。MLP和回放体积明显减小，但几何与测距仍在CPU执行。实际速度还取决于设备、更新频率和窗口开销。

## 6. 总体流程与验收

1. 验证运动学、动作边界、整车碰撞、测距及固定场景初值的合法性。
2. 使用相同观测与奖励分别训练SAC、PPO；先观察学习行为，再做多种子实验。
3. 使用冻结的完整测试布局比较模型；统计成功、碰撞、越界、截断、误差和耗时。
4. 根据失败轨迹调整单一因素，保存配置和模型身份，避免只看训练return。
5. 垂直泊车验收后，扩展平行泊车并单独验证。

当前训练固定布局上的不同起点；相对坐标与测距为后续扩展提供接口，是否适用于新布局必须另做独立测试。稀疏局部测距不能保证完整地图可观测，当前起点仅保证几何合法，不保证全部在当前运动约束下可达。

## 7. 项目结构与代码文件说明

```text
parking-rl-control/
├─ README.md / TECHNICAL_PLAN.md / PROGRESS.md
├─ pyproject.toml                # 依赖、包发现、命令入口和测试配置
├─ .gitignore / .gitattributes  # 产物忽略、换行与二进制规则
├─ config/default.json          # 43项环境配置
├─ src/parking_rl/              # 仿真、感知、显示、学习与评估
├─ tests/                       # 自动回归与真实短程学习测试
└─ docs/
   ├─ PARAMETERS.md             # 参数说明
   ├─ assignment/               # 原始课程任务
   ├─ assets/                   # 当前场景图及历史草图
   ├─ experiments/              # 经筛选的历史结果
   └─ superpowers/              # 开发实施计划
```

| Python文件 | 职责 |
|---|---|
| `src/parking_rl/__init__.py` | 包说明与初始化 |
| `src/parking_rl/__main__.py` | 解析check-env/train/evaluate及场景重放选项，分派功能 |
| `src/parking_rl/config.py` | 43项配置、8束协议常量、任务版本及输入校验 |
| `src/parking_rl/dynamics.py` | 五状态RK4、当前可执行动作区间和物理约束 |
| `src/parking_rl/geometry.py` | 随机静态布局、目标后轴姿态、完整车身、多边形约束、场景序列化与坐标变换 |
| `src/parking_rl/sensors.py` | 向量化射线与边线求交、首次命中距离、命中类型与端点 |
| `src/parking_rl/env.py` | 初值采样、17维观测、step、奖励汇总、两帧成功保持和截断 |
| `src/parking_rl/rewards.py` | 目标坐标系位姿代价、入位速度代价和分类型雷达风险 |
| `src/parking_rl/rendering.py` | 仅供观看的场景、半透明车身、轨迹、感知圈、8束和命中点、状态面板 |
| `src/parking_rl/training.py` | SAC/PPO的MLP及超参数、进度回调、检查点与续训 |
| `src/parking_rl/evaluation.py` | 完整固定测试场景、确定性评估、场景重放、轨迹及统计 |
| `src/parking_rl/provenance.py` | 模型/策略哈希及检查点身份，关联配置与步数 |
| `tests/test_dynamics_geometry.py` | 解析运动、倒车转向、动作可执行区间、车身和边界 |
| `tests/test_direction_changes.py` | 换向计罚、停车与死区、首次起步、同向变化无罚和评估记录 |
| `tests/test_bidirectional.py` | 双向起步、制动换向、越过目标后的前进修正、正负速度观测及边界 |
| `tests/test_env.py` | 固定布局与随机初值采样、数值观测、时钟、奖励、成功和失败 |
| `tests/test_lidar_layouts.py` | 首次命中、自身/车位排除、量程、刚体变换不变性、完整布局重放 |
| `tests/test_episode_limits.py` | 精确10000步截断、终止优先、回放自举、评估有界 |
| `tests/test_sac_schedule.py` | 正式32步/8次更新节奏、预热阈值、采集块内权重不变 |
| `tests/test_training.py` | 两算法CPU/CUDA短程学习保存恢复、日志、目录保护、版本与评估集成 |

调用关系：CLI → training → env → dynamics/geometry/sensors → 数值观测 → MLP → 动作。rendering仅在需要画面时执行；evaluation由手动命令单独调用。

Conda环境由Conda管理，不放在项目内。运行产物按需写入被Git忽略的 `output/`；仓库仅保存源码、配置、测试、课程原始文件、文档及筛选图表。

| 产物 | 用途 |
|---|---|
| `runs/<name>/model.zip`、检查点、latest | 模型权重、优化器及SB3状态 |
| `config.json`、`manifest.json`、`*.state.json` | 有效配置、算法、设备、版本、源码提交、任务身份、哈希及步数 |
| `episodes.jsonl` | 完整训练回合指标，含布局ID、完整布局、初始状态及换向次数 |
| `evaluation/<name>/scenarios.json` | 冻结测试布局与初值，可跨模型重放 |
| `trajectory_*.csv`、`episodes.json`、`summary.json` | 逐步状态/动作/奖励/测距、回合结果与汇总 |

临时诊断打印终端；本次代码修改保留既有本地模型和日志。每次实验使用独立名称，避免覆盖证据。

## 8. 结果边界与版本维护

当前代码链路验证不等于已训练出成功策略。本版没有正式多种子学习结论，旧版54条构造轨迹与旧图像模型成绩不适用于当前20 × 15 m场景。碰撞按0.1秒步末检查，未做连续扫掠；薄障碍可能在两帧间穿过。最大速度下单步位移可达0.12 m，步末检查不能排除帧间穿过薄障碍。奖励不提供严格安全或动作平滑保证。

总体设计变化同步更新技术方案，具体执行与证据写入进度文档。提交源码与文档，模型和批量输出保留本地。

## 9. 参考资料

- [课程原始任务](docs/assignment/20261118-《智能控制》课外作业.doc)
- [lunar-rpc-localization](https://github.com/suoyuansy/lunar-rpc-localization)：文档组织参考
- [SB3 SAC](https://stable-baselines3.readthedocs.io/en/master/modules/sac.html)、[SB3 PPO](https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html)
- [Gymnasium自定义环境](https://gymnasium.farama.org/introduction/create_custom_env/)
- [势函数奖励塑形](https://aima.eecs.berkeley.edu/~russell/papers/icml99-shaping.pdf)
