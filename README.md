# Parking RL Control

智能控制课程自动泊车项目。使用 Python 建立二维灰度泊车环境，采用 SAC 和 PPO 学习加速度、前轮转角速度控制，在固定邻车和道路约束下完成倒车入库。先实现垂直泊车，再扩展平行泊车。

当前阶段：垂直环境和训练链路验证。已实现运动学、车身几何、混合观测、奖励、边界终止、SAC/PPO训练与模型恢复评估入口；原 CPU 环境中34项测试通过。现改用 Conda，由使用者按第5节手动创建环境并重新验证。正式多种子训练与平行泊车尚未完成，不能把构造轨迹或短运行当作学习策略验收。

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
| 总体实现流程、默认参数与阶段验收 | v0.3，已实现垂直环境与训练入口，补充 Conda 配置约定 | [TECHNICAL_PLAN.md](TECHNICAL_PLAN.md) |
| 当前进度、证据、待办与更新记录 | 持续维护 | [PROGRESS.md](PROGRESS.md) |
| 垂直泊车场景草图 | 已绘制；54条代表初值的构造轨迹另有验证记录 | [场景说明图](docs/assets/vertical-parking-proposal.png) |
| 垂直环境、模型与几何 | 19项基础测试与SB3检查通过 | `src/parking_rl/`、`tests/` |
| SAC、PPO、保存恢复与评估 | 实际链路运行完成，策略尚未达标 | [首轮试运行报告](docs/experiments/PILOT_REPORT.md) |

初始化阶段只创建文档与版本管理文件。用户现已授权按阶段进入代码实施，实际完成情况以 `PROGRESS.md` 为准。

## 3. 垂直泊车场景

![固定邻车的垂直泊车场景草图](docs/assets/vertical-parking-proposal.png)

图中上方为行驶通道，下方中间为目标车位，两侧车辆位置固定。圆点为车辆后轴中心，车头短线用于区分朝向。目标车身轮廓是虚拟标记，不参与碰撞判定。

第一版默认设定：车长 4.4 m、车宽 1.8 m、轴距 2.6 m，目标车位 2.8 m × 5.8 m，通道宽 6.2 m。初值范围和场景可行性须在环境阶段验证。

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
```

版本应为 Python 3.12.x，解释器路径通常包含 `envs\parking-rl\python.exe`；如自定义了 Conda 环境目录，以 `conda env list` 显示的路径为准。

**第3步：让 VS Code 使用这个解释器。**

确认已安装 Microsoft 的 Python 扩展，按 `Ctrl+Shift+P`，运行 `Python: Select Interpreter`，选择名为 `parking-rl` 的 Conda 环境。若列表未出现，选择“输入解释器路径”，填入上一步打印的路径。随后新建一个终端，执行 `conda activate parking-rl`，再核对一次 `sys.executable`。

**第4步：安装 PyTorch 和项目依赖。**

先确认终端在包含 `pyproject.toml` 的项目根目录，且环境已激活：

```powershell
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e ".[test]"
```

上面采用 PyTorch 官方 CUDA 12.8 安装源，作为当前 NVIDIA RTX 3050 Laptop GPU 电脑的配置起点。PyTorch 的具体版本以安装结果为准。若使用没有兼容 NVIDIA GPU 的电脑，将安装 `torch` 的那一行替换为以下 CPU 命令，两条选择一条即可：

```powershell
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

`-e ".[test]"` 会安装项目及测试依赖，并让 `src/` 下的包能够通过模块命令运行。后续源码修改会直接生效，依赖发生变化时才需要重新安装。不要省略这一安装步骤。

**第5步：验证依赖、GPU 和环境接口。**

```powershell
python -m pip check
python -c "import torch; print('torch:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
python -m pytest -q
python -m parking_rl check-env
python -m parking_rl --help
```

`pip check` 应报告无依赖冲突，测试应全部通过，`check-env` 应完成环境检查。GPU 版还应输出 `CUDA available: True` 和显卡名称；若为 False，先核对安装的 PyTorch、当前解释器和驱动，再开始 GPU 训练。旧 CPU 环境的测试基线为34项通过，不能直接当作这次 Conda 安装的验证结果。

**第6步：显示场景，再开始训练。**

```powershell
python -m parking_rl demo --stage C --render
```

这是随机动作演示，用于确认窗口和场景能够打开。后续训练和评估命令见下文；每条命令都在已激活 `(parking-rl)` 的项目根目录终端中执行。

**每次重新打开项目时：** 选择 `parking-rl` 解释器，在终端执行 `conda activate parking-rl`，然后运行需要的 `python -m parking_rl ...` 命令。环境和依赖只需首次创建安装，退出时可执行 `conda deactivate`。

**本次 ImportError 的原因：** 不要对 `src/parking_rl/__main__.py` 点击“运行 Python 文件”，也不要执行 `python src/parking_rl/__main__.py`。该文件使用包内相对导入，必须从模块入口启动，例如 `python -m parking_rl --help` 或上面的 demo 命令。若出现 `No module named parking_rl`，先检查解释器并在项目根目录重新执行 `python -m pip install -e ".[test]"`。

### 5.2 训练、恢复与评估

SAC 和 PPO 共用默认配置。先分别执行小规模链路核对：

```powershell
python -m parking_rl train --algorithm sac --steps 1024 --smoke --output output/runs/sac-smoke-001
python -m parking_rl train --algorithm ppo --steps 1024 --smoke --output output/runs/ppo-smoke-001
```

`--smoke` 使用较小网络和缓冲区，只验证算法更新、保存和恢复，不能与默认网络的正式成绩混用。默认参数试训练示例：

```powershell
python -m parking_rl train --algorithm ppo --steps 20000 --render --output output/runs/ppo-pilot-001
python -m parking_rl train --algorithm sac --steps 300000 --seed 0 --render --output output/runs/sac-seed0-001
```

默认从阶段 A 开始，验证达到方案规定条件后再切换阶段。窗口中显示真实训练状态，关闭窗口或按 q 只结束展示，训练继续。输出目录必须是新目录，程序拒绝覆盖已有运行。

从既有权重继续训练到新目录：

```powershell
python -m parking_rl train --algorithm sac --steps 1024 --smoke --resume output/runs/sac-smoke-001/model.zip --output output/runs/sac-smoke-resumed-001
```

每个检查点同时保存 `.state.json`，包含文件哈希、课程阶段、混采标志和验证连续达标次数。恢复会核对算法、smoke模式、环境配置与文件哈希，并读取所选检查点的课程状态。此接口恢复模型权重、优化器与步数，不恢复经验回放和完整随机数流；SAC 会重新积累经验，不能将其称为逐步完全一致的断点续训。

独立评估使用模型旁的 `config.json`，默认在阶段 C 的固定初值集测试：

```powershell
python -m parking_rl evaluate --algorithm sac --model output/runs/sac-smoke-001/model.zip --stage C --episodes 100 --output output/evaluation/sac-smoke-C-001
python -m parking_rl evaluate --algorithm ppo --model output/runs/ppo-smoke-001/model.zip --stage A --episodes 20 --output output/evaluation/ppo-smoke-A-001
```

评估以原子方式创建新目录，保存模型文件/权重指纹、有效配置、明确初值、逐步轨迹CSV、逐回合JSON、汇总与第一回合图像。目录已存在时拒绝运行，包括空目录。显式配置若改变物理任务，须加 `--allow-config-change`，报告会标记配置偏差。PPO按完整rollout收集数据，实际步数可能略超请求值；以manifest中的实际步数为准。

旧环境的试训练输出已清理。恢复和评估示例中的 `model.zip` 需要先执行对应训练命令重新生成；新环境配置本身不会产生已训练模型。

动作分为三层：PPO 的高斯策略原始样本、SB3裁剪后送入环境的归一化接口动作 q、环境投影后实际执行的 a/omega。PPO rollout保留其原始样本和对应log probability，不能修改缓存动作来假装策略天生有界；轨迹CSV记录接口动作和实际物理命令。

### 5.3 场景展示

```powershell
python -m parking_rl demo --stage C --render
python -m parking_rl demo --stage A --image output/demo.png
```

demo使用随机动作检查场景，不是已训练泊车策略。训练画面、独立评估和构造轨迹验证使用不同标签。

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

## 7. 项目结构

核心目录：

```text
parking-rl-control/
├─ README.md
├─ TECHNICAL_PLAN.md
├─ PROGRESS.md
├─ .gitignore
├─ .gitattributes
├─ pyproject.toml
├─ config/
│  └─ default.json
├─ src/parking_rl/
│  ├─ config.py
│  ├─ dynamics.py
│  ├─ geometry.py
│  ├─ env.py
│  ├─ rendering.py
│  ├─ training.py
│  ├─ evaluation.py
│  └─ __main__.py
├─ tests/
└─ docs/
   ├─ experiments/
   │  └─ geometry-validation.json
   └─ assets/
      ├─ vertical-parking-proposal.png
      └─ vertical-parking-grayscale.png
```

Conda 环境由 Conda 管理，不存放在项目根目录；`output/` 由运行命令按需生成，不随 Git 上传。项目依赖统一声明在 `pyproject.toml`，已移除旧 CPU 环境的冻结清单。每次运行的manifest记录有效超参数、设备、依赖版本、请求与实际步数、源码提交和是否有未提交变更。

## 8. 仿真与训练展示约定

仿真时间由同步环境步推进，不依赖真实等待或多个线程。默认控制周期为 0.1 s，RK4 积分步长为 0.01 s；每次决策执行 10 个积分小步。

训练画面计划展示车辆、目标、邻车、道路边界、后轴轨迹、仿真时间、速度、转角和当前奖励。训练统计与独立评估分别标识。策略需要的灰度观测按控制周期生成，人眼观看的窗口可以降低刷新频率。

## 9. 结果与约束说明

- 当前没有正式多种子策略性能结论，实际试运行记录见进度文档。
- 首轮SAC小规模模型与PPO试运行在各20个阶段A初值中均未成功，分别以越界和超时为主；仍需训练与调参。不同网络和预算不构成算法排名。
- [54条构造轨迹验证](docs/experiments/geometry-validation.json)仅说明代表初值存在可行控制序列，54/54不属于强化学习成功率。
- “初始位置任意”将在明确的可行初值域内测试；空间不足或不可达状态需报告失败。
- 速度、转角和输入边界通过动作与积分机制处理。道路或邻车碰撞的学习惩罚不构成严格安全保证。
- 完整车身超出 x∈[-9,9]、y∈[0,12] m 场景边界，或进入场景内非行驶区，立即失败并终止回合。保留实际状态，不把位置裁回边界。
- 场景草图、环境运行正常和策略成功泊车是不同的验收事项。

## 10. 文档维护与版本提交

总体流程发生变化时更新 `TECHNICAL_PLAN.md`；每个实质任务完成后更新 `PROGRESS.md`，写明改动、验证结果、产物位置和下一步，再提交对应变更。README 的功能状态须与进度文档一致。

运行日志、经验回放、完整模型权重和批量输出默认留在本地。仓库保存源码、配置、测试、文档及经筛选的实验摘要。

日常检查和临时诊断直接打印终端，本轮清理不另存报告。后续将精简训练/评估默认输出：保留模型、复现所需配置和正式结果，详细轨迹与截图按需保存。目前训练和评估命令仍按第5.2节所述生成运行记录，此项精简尚未改动代码。

## 11. 参考资料

- [lunar-rpc-localization](https://github.com/suoyuansy/lunar-rpc-localization)：参考 README 的编号结构、目录说明，以及技术方案和进度文档的组织方式。
- 课程原始任务：`20261118-《智能控制》课外作业 (1).doc`，题目一；原课件与作业文件不随本仓库上传。
- [Conda 环境创建与管理](https://docs.conda.io/projects/conda/en/latest/user-guide/tasks/manage-environments.html)
- [VS Code Python 解释器选择](https://code.visualstudio.com/docs/python/environments)
- [PyTorch 官方安装说明](https://pytorch.org/get-started/locally/)
- [Gymnasium 自定义环境](https://gymnasium.farama.org/introduction/create_custom_env/)
- [Stable-Baselines3 SAC](https://stable-baselines3.readthedocs.io/en/master/modules/sac.html)
- [Stable-Baselines3 PPO](https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html)
- [SAC 原论文](https://arxiv.org/abs/1801.01290)
- [PPO 原论文](https://arxiv.org/abs/1707.06347)
- [势函数奖励塑形](https://aima.eecs.berkeley.edu/~russell/papers/icml99-shaping.pdf)
