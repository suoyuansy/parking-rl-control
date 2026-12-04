# Parking RL Control

智能控制课程自动泊车项目。使用 Python 建立二维灰度泊车环境，采用 SAC 和 PPO 学习加速度、前轮转角速度控制，在固定邻车和道路约束下完成倒车入库。先实现垂直泊车，再扩展平行泊车。

当前阶段：垂直环境和训练链路验证。已实现运动学、车身几何、混合观测、奖励、边界终止、SAC/PPO训练、终端进度统计与模型恢复评估入口；最新回归结果及CUDA验证范围见 [项目进度](PROGRESS.md)。正式多种子训练与平行泊车尚未完成，不能把构造轨迹或短运行当作学习策略验收。

## 1. 任务描述

1. 按题给五状态车辆运动学模型建立离散仿真。
2. 建立固定邻车、道路边界和目标车位的二维场景。
3. 用完整矩形车身检查碰撞、越界和最终入库。
4. 通过奖惩机制，在仿真环境中分别训练 SAC 与 PPO。
5. 训练过程中显示车辆运动、控制量和训练统计。
6. 在统一测试场景中比较成功率、误差、约束满足情况和训练成本。
7. 完成垂直泊车后，再验证平行泊车。

## 2. 当前状态与文档入口

| 内容 | 状态 | 入口 |
|---|---|---|
| 总体实现流程、默认参数与阶段验收 | v0.7，统一0.1秒步长、手动评估与周期检查点 | [TECHNICAL_PLAN.md](TECHNICAL_PLAN.md) |
| 当前进度、证据、待办与更新记录 | 持续维护 | [PROGRESS.md](PROGRESS.md) |
| 代码文件职责与调用关系 | 覆盖全部源码和测试文件 | [第7节](#7-项目结构与代码文件说明) |
| 可调参数、默认值、作用与修改方法 | 按现有实现整理 | [参数手册](docs/PARAMETERS.md) |
| 课程原始任务 | 原始Word文件随仓库归档，本项目对应题目一 | [20261118-《智能控制》课外作业.doc](docs/assignment/20261118-《智能控制》课外作业.doc) |
| 垂直泊车场景草图 | 已绘制；54条代表初值的构造轨迹另有验证记录 | [场景说明图](docs/assets/vertical-parking-proposal.png) |
| 垂直环境、模型与几何 | 19项基础测试与SB3检查通过 | `src/parking_rl/`、`tests/` |
| SAC、PPO、保存恢复与评估 | 当前统一任务链路已验证，策略尚未达标；旧版试运行归档 | [首轮试运行报告](docs/experiments/PILOT_REPORT.md) |

当前使用统一初值任务 `vertical-stepcap-v5`，实现进度与验证证据以 `PROGRESS.md` 为准。

## 3. 垂直泊车场景

![固定邻车的垂直泊车场景草图](docs/assets/vertical-parking-proposal.png)

图中上方为行驶通道，下方中间为目标车位，两侧车辆位置固定。圆点为车辆后轴中心，车头短线用于区分朝向。目标车身轮廓是虚拟标记，不参与碰撞判定。深黑实心矩形是邻车；浅灰色中央区域才是成功判定使用的目标车位，灰色细线框是理想车身姿态参考，不要求实际车身与细框重合。

第一版默认设定：车长 4.4 m、车宽 1.8 m、轴距 2.6 m，目标车位 2.8 m × 5.8 m，通道宽 6.2 m。初值范围和场景可行性须在环境阶段验证。

当前成功阈值：后轴位置误差≤0.15 m、车身航向误差≤10°、车速绝对值≤0.05 m/s、前轮转角绝对值≤0.15 rad（约8.59°），无碰撞/越界且完整车身位于浅灰车位内，连续满足5步（0.5仿真秒）。航向和前轮转角已分别从3°、0.05 rad放宽；物理转角上限仍为0.6 rad。整车入位与角度是同时生效的条件，满足10°容差仍可能因车角越过车位线而未成功。

[无文字灰度草图](docs/assets/vertical-parking-grayscale.png)目前是场景示意；策略图像默认采用 1×96×144，不能直接将草图尺寸当作训练接口。

## 4. 车辆状态与控制输入

状态和输入分别为：

$$
z=[x,y,\theta,V,\delta]^T,\qquad u=[a,\omega]^T.
$$

其中，位置以后轴中心为参考，倒车速度为负；加速度直接改变速度，前轮转角速度直接改变转角：

$$
\dot x=V\cos\theta,\quad
\dot y=V\sin\theta,\quad
\dot\theta=\frac{V}{L}\tan\delta,\quad
\dot V=a,\quad
\dot\delta=\omega.
$$

归一化动作先映射到当前状态下可执行的加速度、转角速度区间，避免边界处大量不同动作被裁成同一零输入。q=0表示可执行区间的中点，边界处不一定是零物理输入；默认静止且轮子回正时，q=[1,0]才保持两个物理输入为0。两算法共用此映射，控制量仍为加速度和前轮转角速度。

模型的角度约定、离散积分、输入映射和边界处理见 [技术方案](TECHNICAL_PLAN.md#3-车辆模型与离散仿真)。

## 5. 安装与运行（Windows、VS Code、Conda）

| 工具 | 用途 |
|---|---|
| Python | 仿真、训练与实验管理 |
| Gymnasium | 统一环境接口 |
| Stable-Baselines3 | 调用 SAC、PPO 算法 |
| PyTorch | 策略和价值网络 |
| NumPy | 状态计算与数值处理 |
| 图像与窗口工具 | 灰度观测生成、训练现场展示和回放 |

第一版采用灰度图与 6 维数值状态组成的混合观测，Pillow 生成图像、OpenCV 展示训练窗口。算法与环境默认参数见 [技术方案第 10 节](TECHNICAL_PLAN.md#10-第一版默认参数与后续核对)。

下面的命令由你手动执行。Conda 负责创建和激活 Python 环境，pip 在该环境内安装项目依赖；项目根目录不再创建 `.venv`。旧 CPU 环境已清理，旧版测试结果仅作历史记录，新 Conda 环境需完成以下验证。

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

`-e ".[test]"` 会安装项目及测试依赖，并在当前环境中注册 `parking-rl` 命令。后续源码修改会直接生效；依赖或命令入口配置改变后，需要重新执行这条安装命令。若此前已安装过旧版项目，更新到此版本后也要执行一次，以生成新的命令入口。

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

**第6步：启动带场景显示的训练。**

```powershell
parking-rl train --algorithm sac --config config/default.json --steps 20000 --seed 0 --device cuda --render --output output/runs/sac-stepcap-pilot-001
```

`--render` 显示当前训练中的真实车辆状态。SAC前5000步收集经验，之后每采集32步集中训练8轮，每轮从回放抽128条经验；20000步用于观察学习行为，不能保证学会泊车。后续训练、恢复和评估方法见第5.2节。

**每次重新打开项目时：** 选择 `parking-rl` 解释器，在终端执行 `conda activate parking-rl`，然后运行需要的 `parking-rl ...` 命令。环境只需创建一次，退出时可执行 `conda deactivate`。

**启动问题排查：** 直接运行 `src/parking_rl/__main__.py` 缺少相对导入需要的包上下文，请使用上面的 `parking-rl` 命令。若提示无法识别 `parking-rl`，或出现 `No module named parking_rl`，先确认已激活正确环境，再在项目根目录重新执行 `pip install -e ".[test]"`。

### 5.2 训练、恢复与评估

SAC和PPO均使用标准网络与超参数。每个回合重新采样初值，统一覆盖原三组范围，不进行训练阶段切换：

| 初值区域 | 采样概率 | 后轴位置与航向 |
|---|---|---|
| 近处 | 1/3 | x∈[-0.15,0.15]、y∈[3.5,5.5] m，航向85°至95° |
| 偏移 | 1/3 | x∈[-0.5,0.5]、y∈[4.5,7.0] m，航向75°至105° |
| 左右通道 | 合计1/3，两侧各半 | 右侧x∈[4.2,4.8]、y∈[8.5,9.3] m，航向-5°至5°；左侧按x→-x、θ→π-θ镜像 |

各区域内均匀采样，初始速度与前轮转角均为0。概率是采样机制，有限回合的实际比例会波动；近处与偏移范围存在重叠。合并采用三组分布的混合，没有将区域之间的空白填为一个大矩形。非法初值会重新采样。

先进行20000步学习行为试验，SAC/PPO择一运行；需要观察场景时加 `--render`：

```powershell
parking-rl train --algorithm sac --config config/default.json --steps 20000 --seed 0 --device cuda --output output/runs/sac-stepcap-pilot-001
parking-rl train --algorithm ppo --config config/default.json --steps 20000 --seed 0 --device cuda --output output/runs/ppo-stepcap-pilot-001
```

输出目录必须尚不存在。若已执行第5.1节中的同名训练，应换用新编号。扩大预算示例：

```powershell
parking-rl train --algorithm sac --config config/default.json --steps 300000 --seed 0 --device cuda --output output/runs/sac-stepcap-seed0-001
```

`--steps` 是整次训练新增的环境交互次数，跨多个回合累计；每步推进完整0.1 s仿真时间，失败在步末判定。每回合在成功、碰撞或越界后结束，或在达到max_episode_steps时截断，再随机重置。训练与独立评估默认每回合最多10000步，按0.1秒步长对应1000仿真秒；与整次训练的--steps累计预算分别控制。SAC默认前5000步用于经验收集，因此1024步运行尚不包含梯度学习；学习在完整32步采样块结束后触发，首次更新在累计5024步后执行8轮。SAC请求预算按32步采样块完成，最多超出31步，例如请求5001步实际完成5024步；20000步可整除32。PPO每次完整收集1024步后更新，请求20000步时通常实际运行20480步。

终端在启动时输出算法、设备、种子、任务标识和预算，在累计环境步数每到1000的倍数时输出进度与指标，结束或中断时补充最后状态。统计使用最近最多100个已结束训练回合：

| 输出字段 | 含义 |
|---|---|
| `steps` / `total_steps` | 本次新增步数/请求预算，以及模型累计环境步数；恢复以及SAC/PPO超额采样时保留真实计数 |
| `elapsed` / `ETA` / `speed` | 现实耗时、预计剩余现实时间、每秒环境步数 |
| `episodes` / `recent_episodes` | 本次完整回合数、用于近期统计的回合数 |
| `return_mean` | 近期平均回合累计奖励 |
| `success` / `collision` / `out_of_bounds` | 按回合结果计算的近期比例，越界合并场景越界和驶出行驶区 |
| `step_limit` | 达到单回合步数上限的截断比例，与成功/碰撞/越界分开统计 |
| `duration_mean` | 平均每回合仿真时长，单位s |
| `position_error_mean` / `heading_error_mean` | 平均终端后轴位置误差m、航向误差deg |

尚未结束回合时显示 `n/a`，另输出 `TRAIN STATE`，显示最近一步的回合仿真时间、车速、位置误差与结束原因。训练统计包含探索动作。

训练不再自动调用验证，结束后也不自动评估。每10000个累计训练步只保存 `checkpoint_<步数>.zip`、`latest.zip` 和进度，打印 `CHECKPOINT SAVED` 后继续采样与学习。最终或中断模型保存为 `model.zip`。本版本不生成 `best.zip` 或验证成功率；需要评估时单独运行下方的 `evaluate` 命令。

从当前任务的检查点继续训练，输出到新目录：

```powershell
parking-rl train --algorithm sac --steps 20000 --seed 0 --device cuda --resume output/runs/sac-stepcap-pilot-001/model.zip --output output/runs/sac-stepcap-resumed-001
```

检查点 `.state.json` 保存任务标识、文件/策略指纹、步数与配置。恢复核对算法、任务、配置与文件哈希；恢复权重、优化器和累计步数，不恢复经验回放及完整随机数流。SAC按来源运行保存的 `learning_starts` 重新积累经验，默认再收集5000步。训练预算耗尽但回合未结束时，manifest保存 `unfinished_episode`，不将其计作失败；恢复仍开始新场景，不续接旧场景状态或仿真时钟。

训练完成后，手动独立评估默认使用模型旁的 `config.json`，对相同混合分布按种子20000+i生成100个固定初值，两算法共用该集合：

```powershell
parking-rl evaluate --algorithm sac --model output/runs/sac-stepcap-pilot-001/model.zip --episodes 100 --output output/evaluation/sac-stepcap-pilot-001
parking-rl evaluate --algorithm ppo --model output/runs/ppo-stepcap-pilot-001/model.zip --episodes 100 --output output/evaluation/ppo-stepcap-pilot-001
```

评估使用确定性动作，保存模型身份、有效配置、明确初值、逐步轨迹CSV、逐回合JSON、汇总与第一回合图像。目录已存在时拒绝运行，包括空目录。显式配置与来源不同时，须加 `--allow-config-change`，结果会标记配置偏差。

当前任务标识为 `vertical-stepcap-v5`。本次恢复单回合步数截断并正确区分真实终止与截断；旧vertical-feasible-v4、vertical-fixedstep-v3及更早的vertical-unlimited-v2、30秒和分阶段任务不再直接恢复或进入当前评估；旧文件保留，请使用当前配置新建训练。当前任务的检查点仍可正常恢复，新产物不生成验证分数字段。评估被Ctrl+C中断时，manifest记录interrupted和未完成回合，episodes.json仅保存完整回合，不生成误导性的最终成功率汇总。

### 5.3 训练可视化与速度

在训练命令中添加 `--render` 即可显示车辆、邻车、道路、目标、后轴轨迹、仿真时间、输入、状态及奖励。关闭窗口或按q只关闭展示，训练继续。新源码在下一次启动时加载，正在运行的进程使用已加载版本。

当前默认成功阈值为航向10°、前轮0.15rad；新增max_episode_steps=10000，达到上限返回truncated=True、reason=step_limit，之后重新采样。它不追加碰撞的-100惩罚，时间代价照常累计。真实成功/碰撞/越界返回terminated=True，同一步优先于截断。此次任务升为v5，旧v4不能直接续训或进入当前评估，旧产物不修改；已运行进程继续使用原代码。使用当前配置可在项目根目录新建训练：

```powershell
parking-rl train --algorithm sac --config config/default.json --steps 300000 --seed 0 --device cuda --render --output output/runs/sac-stepcap-001
```

仿真统一采用 `control_dt=0.1` 秒：每次选择一个新动作，执行一次0.1秒RK4更新，在步末检查完整车身碰撞/越界，计算奖励并生成下一份观测；不再细分0.01秒，也没有独立integration_dt参数。每个动作对应一条交互经验，包括发生失败的动作。

仿真以reset为零点，`sim_time = control_steps × control_dt`。第1、2、10次更新后分别为0.1、0.2、1.0秒；不读取现实时间，也不等待现实0.1秒。终端elapsed和ETA仍表示现实耗时。初始reset产生t=0的观测，再选择第一个动作。SAC开始学习后，使用固定权重的Actor连续采集32步，再从整个回放池随机抽样、集中训练8轮，每轮128条；收集期间仍按当前观测随机生成动作。更新不等待回合结束；更新本身不重置场景，成功、失败或步数截断仍会触发回合重置。

六维数值状态依次为：

| 量 | 送入网络的形式 | 含义 |
|---|---|---|
| 当前车速V | V/1.2 | 单位m/s；倒车为负，-0.6对应-0.5 |
| 当前前轮转角δ | δ/0.6 | 单位rad，表示当前轮子偏转角，不是车身航向；0.3对应0.5 |
| 上次实际加速度 | a_prev/1.0 | 上个控制周期经过边界限制后真正执行的输入；不是策略原始输出 |
| 上次实际转角速度 | omega_prev/0.5 | 单位rad/s，表示上个周期前轮转角的变化速度，不是车身旋转速度 |
| 已用回合时间t | t/(t+30) | t=0时为0、t=30秒时为0.5；30仅为归一化尺度，回合上限由max_episode_steps控制 |
| 连续成功保持计数 | hold_count/5 | 全部入库条件连续满足的控制步数；1步为0.2，5步为1并成功；中间不满足则归零 |

初始车速、转角、历史输入与保持计数均为0。位置x、y及车身航向主要由灰度图表达，没有另外加入这6维数值状态。

仿真由同步循环推进，不需要多线程维持时钟。窗口最多约10 fps，未刷新时继续训练；去掉 `--render` 可以减少绘图开销。神经网络可使用GPU，几何运算和图像生成仍在CPU执行，实际吞吐以终端 `speed` 为准。

### 5.4 修改参数并使其生效

当前配置分为以下几类，修改位置不同：

| 调整内容 | 修改位置 | 示例与作用 |
|---|---|---|
| 算法、训练预算、种子、设备 | 命令行 | `--algorithm sac`、`--steps 300000`、`--seed 0`、`--device cuda` |
| 车辆尺寸、速度和转角限制 | JSON 配置 | `wheelbase`、`width`、`v_min`、`steering_max`，定义车辆与控制能力 |
| 仿真时间与成功条件 | JSON 配置 | `control_dt`、各项 `*_tolerance`、`hold_steps` |
| 图像大小、折扣率 | JSON 配置 | `image_width`、`image_height`、`gamma` |
| 学习率、网络、SAC/PPO超参数 | `training.py` 的 `_settings()` | 当前尚未提供这些项目的 JSON 字段或命令行选项 |
| 递增时间代价 | JSON配置 | `time_penalty_initial`、`time_penalty_growth`、`time_penalty_max` |
| 其余奖励权重 | `env.py` 的 `_potential()`、`step()` | 塑形、输入幅度、平滑性和终端奖惩 |
| 道路、车位和邻车位置 | `geometry.py` 的 `Scene.vertical()` | 当前为源码中的固定场景 |
| 混合初值范围、验证频率、窗口刷新 | `env.py`、`training.py` | 当前为源码中的固定设置 |

**修改 JSON 后必须通过 `--config` 指定文件。** 普通新运行未指定配置时使用 `EnvConfig` 的内置默认值，不会自动读取 `config/default.json`。推荐先复制一份实验配置：

```powershell
Copy-Item -LiteralPath config/default.json -Destination config/experiment.json
```

在 VS Code 中打开 `config/experiment.json`，例如将 `time_penalty_growth` 从 `0.01` 改为 `0.02`，其余值保持不变，然后运行：

```powershell
parking-rl check-env --config config/experiment.json
parking-rl train --algorithm sac --config config/experiment.json --steps 300000 --seed 0 --output output/runs/sac-experiment-001
```

这里改变的是时间惩罚增长率，不是回合截止时间；`--steps` 是整次训练收集的环境步数。恢复与评估优先使用模型旁保存的配置，具体优先级、完整参数表、单位、约束和调整建议见 [参数手册](docs/PARAMETERS.md)。

## 6. 总体工作流程

| 阶段 | 工作内容 | 验收重点 |
|---|---|---|
| M0 | 项目与文档初始化 | 本地目录、公开仓库、文档和草图对应一致 |
| M1 | 参数和接口定稿 | 单位、坐标、动作、观测、终止条件与测试初值明确 |
| M2 | 垂直泊车环境 | 积分、车身几何、碰撞和边界处理通过核对 |
| M3 | 奖励与训练可视化 | 奖励逐项可解释，训练现场可观察，显示频率可控制 |
| M4 | SAC 接入与试训练 | 能训练、保存、恢复和评估；记录实际效果 |
| M5 | PPO 接入与试训练 | 使用同一任务定义，具备相同记录与评估接口 |
| M6 | 对照实验与垂直泊车验收 | 固定测试集、多训练种子、失败案例和原始数据齐全 |
| M7 | 平行泊车扩展 | 重新设置场景、初值和目标，单独训练或微调并验证 |
| M8 | 报告与复现材料 | 图表可由实验数据重建，报告与程序版本一致 |

每阶段的产物、验证方法和进入下一阶段的条件见 [TECHNICAL_PLAN.md](TECHNICAL_PLAN.md)。

## 7. 项目结构与代码文件说明

项目采用 `src` 目录布局，分别维护仿真与学习代码、实验配置、自动测试和项目文档。目录及主要文件职责如下：

```text
parking-rl-control/
├─ README.md                         # 项目概述、安装、运行及代码导航
├─ TECHNICAL_PLAN.md                  # 模型、技术路线与阶段验收要求
├─ PROGRESS.md                        # 实施进度、验证证据与后续任务
├─ .gitignore                        # 本地环境、缓存和实验产物的忽略规则
├─ .gitattributes                    # 文本换行与二进制文件处理规则
├─ pyproject.toml                    # 包元数据、依赖、命令入口和测试配置
├─ config/
│  └─ default.json                   # 环境默认参数示例
├─ src/parking_rl/
│  ├─ __init__.py                    # Python包初始化
│  ├─ __main__.py                    # 命令解析与功能分派
│  ├─ config.py                      # 参数定义、JSON加载及合法性检查
│  ├─ dynamics.py                    # 车辆运动学积分与输入限制
│  ├─ geometry.py                    # 场景、车身及碰撞和边界判定
│  ├─ env.py                         # Gymnasium环境、奖励和终止逻辑
│  ├─ rendering.py                   # 策略灰度观测与可视化画面
│  ├─ training.py                    # SAC/PPO训练、周期检查点和恢复
│  ├─ evaluation.py                  # 固定初值下的独立评估与结果汇总
│  └─ provenance.py                  # 模型指纹、检查点及状态元数据
├─ tests/
│  ├─ test_dynamics_geometry.py      # 运动学、动作边界与几何测试
│  ├─ test_env.py                    # 观测、时钟、奖励和终止行为测试
│  └─ test_training.py               # 训练、恢复及评估链路测试
└─ docs/
   ├─ PARAMETERS.md                  # 参数默认值、单位、作用和调整方法
   ├─ assignment/
   │  └─ 20261118-《智能控制》课外作业.doc  # 课程原始任务
   ├─ experiments/
   │  ├─ geometry-validation.json    # 代表初值构造轨迹的验证摘要
   │  ├─ pilot-results.json          # 首轮试运行元数据与结果摘要
   │  └─ PILOT_REPORT.md             # 试运行分析与局限说明
   └─ assets/
      ├─ vertical-parking-proposal.png  # 垂直泊车场景说明图
      └─ vertical-parking-grayscale.png # 灰度场景草图
```

### 7.1 每个 Python 文件的职责

| 文件 | 主要对象或函数 | 职责与修改场景 |
|---|---|---|
| [src/parking_rl/__init__.py](src/parking_rl/__init__.py) | 包初始化 | 当前只有包说明，没有仿真逻辑或可调参数 |
| [src/parking_rl/__main__.py](src/parking_rl/__main__.py) | `main()` | 解析三类子命令，加载配置，分派环境检查、训练和评估；添加命令行选项时修改这里 |
| [src/parking_rl/config.py](src/parking_rl/config.py) | `EnvConfig`、`load_config()` | 定义26个环境配置字段、默认值和合法性检查，读取 JSON；增加配置字段时同步修改默认 JSON 和参数手册 |
| [src/parking_rl/dynamics.py](src/parking_rl/dynamics.py) | `integrate()`、`physical_action()` | RK4积分五状态运动学；将两维归一化动作映射为实际加速度和转角速度，并限制速度、转角的下一周期范围 |
| [src/parking_rl/geometry.py](src/parking_rl/geometry.py) | `Scene.vertical()`、`footprint()`、`assess_state()` | 创建道路、车位和邻车多边形；以后轴为参考计算完整车身，判断碰撞、场景越界和驶出行驶区；修改场景布局时从这里入手 |
| [src/parking_rl/env.py](src/parking_rl/env.py) | `ParkingEnv` | 组织 `reset/step/render/close`，采样初值，生成混合观测，执行步末几何检查，计算奖励和入库/失败终止；修改奖励、混合初值和终止逻辑时查看这里 |
| [src/parking_rl/rendering.py](src/parking_rl/rendering.py) | `gray_image()`、`display_frame()` | Pillow绘制策略灰度观测；另生成供人观看的轨迹和状态面板。面板文字与轨迹不会加入策略图像；调整图像样式或展示排版时修改这里 |
| [src/parking_rl/training.py](src/parking_rl/training.py) | `_settings()`、`build_model()`、`RunCallback`、`train_run()` | 设置SAC/PPO超参数和网络，每1000步打印进度及近期训练统计，执行周期保存和恢复；学习率、网络、回放容量及保存频率在这里调整 |
| [src/parking_rl/evaluation.py](src/parking_rl/evaluation.py) | `make_initial_states()`、`evaluate_model()` | 生成固定种子的评估初值，以确定性动作独立评估，汇总成功率、误差、约束和推理耗时；当前同时保存逐回合结果、轨迹和首例图像 |
| [src/parking_rl/provenance.py](src/parking_rl/provenance.py) | `file_sha256()`、`policy_sha256()`、`save_checkpoint()` | 计算文件/策略指纹，先写临时文件再替换模型及状态文件，记录配置、任务标识和累计步数，支撑恢复与结果追溯；通常无需在调参时修改 |
| [tests/test_dynamics_geometry.py](tests/test_dynamics_geometry.py) | 运动学与几何测试 | 核对解析运动、倒车转向、动作限制、后轴参考、整车越界、交叉碰撞、非凸道路和配置拒绝 |
| [tests/test_env.py](tests/test_env.py) | 环境行为测试 | 核对随机种子、观测、同步时钟、步末失败判定、成功保持、放宽角度及真实车位与理想细框的区别、仿真时钟、递增时间代价及非法状态/动作 |
| [tests/test_episode_limits.py](tests/test_episode_limits.py) | 单回合截断与学习语义测试 | 核对默认10000步及自定义上限边界、真实终止优先级、奖励、自举回放末状态、评估有界及训练跨回合持续采样 |
| [tests/test_sac_schedule.py](tests/test_sac_schedule.py) | SAC真实采样与学习调度 | 使用正式超参数核对32步内权重保持、随后8轮更新、5000步暖启动及预算按采样块完成；图像缩小仅用于降低自动测试成本 |
| [tests/test_training.py](tests/test_training.py) | 训练与评估集成测试 | 核对两算法CPU/CUDA训练后的权重与CPU推理恢复、终端统计窗口和恢复进度、输出目录保护、评估身份/配置、模型指纹、任务兼容性、混合初值、周期保存和不阻塞训练；短学习只验证程序链路 |

### 7.2 配置文件与调用关系

| 文件 | 作用 |
|---|---|
| [pyproject.toml](pyproject.toml) | 声明依赖、测试工具、`src` 包布局和 `parking-rl` 命令入口；不是仿真参数表 |
| [config/default.json](config/default.json) | 与 `EnvConfig` 默认值一致的环境参数示例；通过 `--config` 显式加载 |
| [docs/PARAMETERS.md](docs/PARAMETERS.md) | 全部环境字段、命令行选项、算法超参数及源码固定设置的解释和修改方法 |

典型训练过程为：`parking-rl` → `__main__.main()` 解析命令和配置 → `training.train_run()` 创建 `ParkingEnv` 与 SB3 模型 → 策略读观测并输出动作 → `env.step()` 调用运动学和几何检查 → 生成奖励及下一观测。训练回调通过 `provenance.py` 保存模型状态；`evaluation.py` 仅由手动评估入口调用；`rendering.py` 提供策略图像和观看画面。

### 7.3 运行产物与版本管理

项目依赖统一声明在 `pyproject.toml`，Python环境由Conda独立管理。仓库保存源码、配置、自动测试、项目文档、课程原始任务，以及经筛选的场景图和实验摘要。

运行产物写入 `output/`，该目录由程序按需创建，并通过 `.gitignore` 排除在版本管理之外：

| 路径或文件 | 用途 |
|---|---|
| `output/runs/<运行名称>/` | 单次训练的模型、配置快照、日志与检查点 |
| `output/runs/<运行名称>/config.json` | 实际使用的环境参数，供恢复与评估加载 |
| `output/runs/<运行名称>/manifest.json` | 训练清单：任务标识、算法设置、设备、依赖版本、请求及实际步数、现实耗时、源码提交和未完成回合摘要 |
| `output/runs/<运行名称>/*.state.json` | 对应检查点的文件/策略指纹、环境配置、任务标识与累计步数 |
| `output/evaluation/<评估名称>/` | 独立评估的模型身份、测试初值、逐回合结果和汇总；当前实现还保存轨迹及首例图像 |

原始运行数据与仓库中的筛选摘要通过运行名称、模型指纹和源码提交建立对应关系。已清理的历史原始产物及其可用性在进度文档和相应实验报告中注明。

## 8. 仿真与训练展示约定

仿真时间由同步环境步推进，不依赖真实等待或多个线程。默认统一步长为0.1 s，每次决策执行一次RK4更新和一次步末几何检查，每回合默认最多10000步。时间代价按 `-∫min(1.0, 0.1+0.01t)dt` 计算，惩罚强度在90秒达到上限后保持，累计惩罚继续增加；时间归一化尺度30秒不终止回合；默认第10000步才触发步数截断。

训练画面展示车辆、目标、邻车、道路边界、后轴轨迹、仿真时间、速度、转角和当前奖励。训练统计与独立评估分别标识。策略需要的灰度观测按控制周期生成，人眼观看的窗口可以降低刷新频率。

## 9. 结果与约束说明

- 当前没有正式多种子策略性能结论，实际试运行记录见进度文档。
- 归档的旧版试运行未学会泊车，记录见历史报告；当前混合任务尚无正式学习效果结论。
- [54条构造轨迹验证](docs/experiments/geometry-validation.json)仅说明代表初值存在可行控制序列，54/54不属于强化学习成功率。
- “初始位置任意”将在明确的可行初值域内测试；空间不足或不可达状态需报告失败。
- 速度、转角和输入边界通过动作与积分机制处理。道路或邻车碰撞的学习惩罚不构成严格安全保证。
- 完整车身超出 x∈[-9,9]、y∈[0,12] m 场景边界，或进入场景内非行驶区，立即失败并终止回合。保留实际状态，不把位置裁回边界。
- 场景草图、环境运行正常和策略成功泊车是不同的验收事项。

## 10. 文档维护与版本提交

总体流程发生变化时更新 `TECHNICAL_PLAN.md`；每个实质任务完成后更新 `PROGRESS.md`，写明改动、验证结果、产物位置和下一步，再提交对应变更。README 的功能状态须与进度文档一致。

运行日志、经验回放、完整模型权重和批量输出默认留在本地。仓库保存源码、配置、测试、文档及经筛选的实验摘要。

日常检查和临时诊断直接打印终端，后续将精简训练/评估默认输出：保留模型、复现所需配置和正式结果，详细轨迹与截图按需保存。目前训练和评估命令仍按第5.2节所述生成运行记录，此项精简尚未改动代码。

## 11. 参考资料

- [lunar-rpc-localization](https://github.com/suoyuansy/lunar-rpc-localization)：参考 README 的编号结构、目录说明，以及技术方案和进度文档的组织方式。
- 课程原始任务：[20261118-《智能控制》课外作业.doc](docs/assignment/20261118-《智能控制》课外作业.doc)，本项目对应题目一。
- [Conda 环境创建与管理](https://docs.conda.io/projects/conda/en/latest/user-guide/tasks/manage-environments.html)
- [VS Code Python 解释器选择](https://code.visualstudio.com/docs/python/environments)
- [PyTorch 官方安装说明](https://pytorch.org/get-started/locally/)
- [Python 项目命令入口](https://packaging.python.org/en/latest/guides/writing-pyproject-toml/#creating-executable-scripts)
- [Gymnasium 自定义环境](https://gymnasium.farama.org/introduction/create_custom_env/)
- [Stable-Baselines3 SAC](https://stable-baselines3.readthedocs.io/en/master/modules/sac.html)
- [Stable-Baselines3 PPO](https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html)
- [SAC 原论文](https://arxiv.org/abs/1801.01290)
- [PPO 原论文](https://arxiv.org/abs/1707.06347)
- [势函数奖励塑形](https://aima.eecs.berkeley.edu/~russell/papers/icml99-shaping.pdf)
