# Actor-only LiDAR + SRU：分阶段适配与验收

2026-12-22。用户授权分阶段实施，每阶段由独立监督 agent 只读审查。

## 目标与约束

Actor 仅使用雷达测量、自身/目标状态及历史。2026-12-25 起默认 Critic 改为共享
Actor 雷达及空间主干，保留 `state/dynamic_obstacle` 特权信息；奖励计算不变。
下方阶段 1–3.2 保留当时的独立 Critic 设计和验证记录，当前实现见末尾阶段 3.3。
已实现第二阶段前馈 Actor 和第三阶段 SRU/循环PPO，可分别选择配置。
2026-12-23起默认训练/评估配置已切换为新雷达+SRU；旧配置可显式选择
`train_legacy`。ROS部署仍为旧策略；CPU接口验证不等于真实导航效果验收。
另提供普通LSTM对照和有明确步数上限的Isaac冒烟入口，见末尾阶段3.1。

参考 `/Users/yoloflps/Desktop/sru_lstm设计.rtf`：采用空间 Token、自注意力、
本体/目标 Query 交叉注意力、独立 Actor SRU 和记忆 reset。SRU 用参考的
`keep=f²+2if(1-f)`、`candidate=tanh(transform_gate(x)*g0)`，门序 i/f/o/g。
不移植人形关节速度 GRU、AMP、腿式动作桥、Critic 高度图和参考项目奖励。
本项目保留 Beta 动作分布与三维速度控制器。Critic 保持前馈结构，不接入 SRU。
参考文件中的“3D位置编码”实际为视图/行/列索引，不能当作测量点 xyz。

## 阶段与完成条件

1. **Actor 传感器与接口**：独立静态 ray caster，加移动方柱/有限
   高圆柱的最近射线交点；遮挡、盲区、有效性、10Hz、噪声、帧延迟、局部 reset。
   默认关闭，CPU测试后仍需 Isaac GPU 冒烟；不改变网络。
2. **Actor/Critic 分离 + 空间编码**：只让 Actor 读取 `actor_*`，Critic 保持旧
   字段；雷达 Token 及位置编码、自注意力、状态 Query 交叉注意力。
   修改动态描述不应改变 Actor 分布；单独扰动 Actor 观测不应改变 Critic 输入。
3. **SRU 与循环 PPO**：1层256隐藏单元起步，保存采样前 h/c、按序列训练、done
   清理、bootstrap 不重复推进 Actor、padding mask。处理10Hz扫描与50Hz控制
   的多速率问题，重复扫描不能伪装成新帧。比较普通LSTM与SRU；关闭多时间尺度
   辅助任务。现有单帧 BC buffer 不可直接作为循环示范，需关闭或改为序列后再启用。
4. **正则化与推理**：如启用 Dropout，复用采样/训练掩码并保持时间一致；独立
   DML 消融。训练/评估/部署同构，checkpoint 严格版本检查，不自动兼容旧权重。
5. **效果评估**：旧特权 Actor、仅雷达前馈、雷达循环三个基线；未见地图、静态
   绕墙、动态横穿、噪声/延迟；成功率、碰撞、超时、换边、净空和推理开销。

## 第一阶段传感器近似

官方规格来源：https://www.livoxtech.com/mid-360/specs

- 参考硬件：360°水平、-7°至52°垂直、0.1m近盲区、10Hz典型输出。
- 硬件标称200,000点/s；40m@10%反射率、70m@80%反射率。
- 本实现：72×16规则角度网格，每帧1152条射线；局部导航距离截到20m。
  这是计算成本可控的范围图近似，不是 MID-360 非重复扫描、20k点/帧的复现。
- 角度约定：机体+X前、+Y左、+Z上；方位从-180°到175°，步长5°；仰角正向上。
  数据布局为 `[channel, azimuth, elevation]`。未来CNN水平方向宜循环padding。
- 原点为机体 `[0,0,0.1]`，跟随完整姿态。暂不模拟自身机体/桨叶遮挡。
- 对同一时刻静态地形与移动形状求最近回波，先遮挡再处理近盲区。
  动态物体真值只用于模拟传感器几何，Actor 不收到 ID、速度、形状参数或动态mask。
- 空间网格不等价于真实检测能力；不模拟反射率、玻璃、多径、逐点时间戳、扫描内
  运动畸变和硬件IMU。移动形状假设与当前生成器一致：轴对齐方柱和竖直有限高圆柱。
- 2cm测距标准差是受官方规格启发的近似；0.5cm帧偏置、1%丢点、3%重复帧及本体
  状态噪声均是工程随机化参数，不是厂商标定值。2026-12-23新增每回合幅度缩放、
  慢变速度偏差与短时断流；这些高斯标准差现在是缩放前的基准值，见末尾阶段3.2。

## 新增字段（旧字段原样保留）

| 字段 | 每环境形状 | 含义 |
|---|---|---|
| actor_lidar | 2×72×16 | 通道0=距离/20；通道1=有效回波0/1。无回波距离=1 |
| actor_state | 14 | 见下方，和扫描在同一时刻采集、一起延迟 |
| actor_scan_age | 1 | 当前物理时间减已发布扫描采集时间，秒 |
| actor_scan_ready | 1 | 是否已有发布的有效数据包（与每条射线是否命中不同） |
| actor_scan_id | 1，int64 | 本回合已发布包的递增编号；重复读/重复帧不递增，reset归零 |
| actor_is_init | 1，bool | 环境reset后的当前首帧；不经过传感器延迟，只控制记忆清理 |

`actor_state`：机体系目标相对位置[0:3]、线速度[3:6]、角速度[6:9]、
重力单位向量在机体系的投影[9:12]、相对固定导航系的偏航cos/sin[12:14]。
使用仿真本体速度作为里程计近似，提供噪声；不复制人形关节速度估计器。
目标位置相对机体原点，射线位置相对雷达原点，两者相差已知安装平移。

传感器按物理时间累计调度。2026-12-25 起默认控制步长为0.02s，10Hz采集对应
5个控制步；自定义步长仍按物理时间调度。`latency_frames=1` 表示延迟一个采集帧（名义100ms），评估也保留
固定延迟/采样率；仅随机扰动默认train-only。连续repeat会进一步增加age。
100ms是模拟链路的工程假设，不是由MID-360的10Hz规格推出的实测硬件延迟。
reset立即清空该环境队列，延迟期输出全无效扫描/零状态、ready=0；不会提前泄露
新帧，也不会返回上回合帧。训练/评估切换清队列。观测读取不会推进物理时钟。

## 使用与验证

保持旧训练：显式选择 `--config-name train_legacy`，其中 `sensor.actor_lidar.enabled=false`。
传感器接口冒烟（仍然是旧Actor，不是新方案训练）：

```bash
cd isaac-training/training/scripts
python train.py --config-name train_legacy headless=true env.num_envs=2 sensor.actor_lidar.enabled=true max_frame_num=128
```

此命令需要项目原 Isaac 环境；还会经过原入口的周期评估，不代表纯性能测量。
CPU回归：

```bash
python -m pytest -q isaac-training/training/tests/test_actor_lidar.py
```

还需在GPU运行启用/关闭传感器的相同动作序列对照，验证旧观测、奖励和done一致，
并实际检查移动障碍回波、姿态旋转和采样时间。不要把CPU几何测试当成完整仿真验收。

## 第一阶段记录

- 阶段1代码与CPU验证完成：新传感器23项测试、现有Transformer5项回归，共28项通过。
  语法解析、YAML与默认关闭开关、`git diff --check`通过。
- 本机临时Python环境为3.9/PyTorch2.8 CPU，不具备Isaac/CUDA仿真运行能力。
  测试直接执行了env适配方法并提供模拟传感器数据，但没有实际加载USD/Warp/PhysX。
- 监督agent初审提出并落实：旧雷达隔离、角度约定、按控制步累计`dt*substeps`、
  reset时隔离Orbit内部随机数、旧观测延迟后再添加新字段、采集状态与扫描绑定。
  监督agent运行了初版16项测试；最终复核时触发使用额度限制，未完成最终独立签字。
- 阶段1完成时默认仍关闭新传感器，未修改PPO/Actor/Critic、旧奖励、旧观测或checkpoint格式。
  开启只会新增`actor_*`观测，尚不改变Actor的决策输入。
- 当前每次有环境需要采集时，静态RayCaster会刷新全batch，动态解析交点按环境和
  障碍分块控制内存；大并行环境性能尚待GPU测量。新传感器的频率不应超过环境
  控制更新频率；不更改现有动态障碍移动逻辑的时间步语义。
- 下一阶段：独立Actor空间编码与输入隔离。循环PPO与旧BC兼容性在阶段3解决，
  不将“已增加传感器接口”表述成“完整SRU方案已可训练”。

## 第二阶段：非对称前馈注意力基线

新增 `actor_lidar_attention.py`。输入为四个 `actor_*` 字段，旧
`lidar/state/dynamic_obstacle` 不参与 Actor 特征计算。

```text
2×72×16范围+有效性 → CircularAzimuthConv(32) → Conv(64) → 64×18×4
                                   + 测量几何位置编码 → 72个64维空间Token
                                   → PreNorm SelfAttention + FFN残差
14维自身目标状态 + log(1+age) + ready → Query MLP → CrossAttention → 64维摘要
                                   → 拼接16维标量 → 80维
                                   → 两层256维MLP → 原Beta Actor → 原三维速度动作桥

旧雷达+旧状态+动态描述 → 原feature_extractor → 原Critic
```

- 两次3×3 stride2卷积，仅方位轴循环padding；俯仰轴零padding。
- 位置编码使用每个角度单元的方向均值、有效命中点xyz均值和有效比例共7维。
  xyz由雷达测距及固定射线推导、加安装平移，按量程归一化，绝不使用障碍中心真值。
  无回波不产生虚构的量程末端表面；仍保留方向Token。位置单元为4×4角度格，
  CNN感受野会覆盖相邻格，不能把位置编码解释成整个感受野的精确几何重建。
- 与RTF相同：PreNorm、自注意力+FFN残差、标量Query交叉注意力、摘要后拼回标量。
  与RTF不同：雷达全周角度网格和测量几何位置编码、无关节速度估计器，保留Beta动作。
- 目标xyz除20m（配置量程）、速度除2m/s、角速度除π；重力与yaw cos/sin不缩放。
  保留的是当前发布扫描的采集状态。age/ready用于标识延迟与首帧空数据。
- Attention dropout=0。阶段2仍每个控制步前馈推理，无h/c；80维融合接口留给阶段3。
- 独立 `_actor_feature`；旧 `_feature`只供Critic。Actor encoder参数只在actor优化器，
  Critic encoder只在原feature优化器；两者不共享参数。采样和PPO更新都重算Actor特征。
- `PPO.act(td)` 可仅提供 `actor_*` 与自身固定导航坐标方向，不运行Critic。
- 新模式明确拒绝开启旧BC/多时间尺度辅助，避免旧缓冲缺字段或隐式耦合。
- 新checkpoint含tensor形式的输入语义/结构签名，跨模式/范围/FOV/安装/帧率/延迟/动作限幅
  不同会拒绝；同模式也强制strict加载。旧模式仍支持原checkpoint非严格加载行为。
- 评估显式设置并恢复包括新encoder在内的模块模式，不调用被重载的`PPO.train(bool)`。

### 选择配置

```bash
cd isaac-training/training/scripts
# 新前馈基线：默认关闭aux、BC与teacher，启用独立Actor雷达。
python train.py --config-name train_actor_lidar headless=true env.num_envs=2 max_frame_num=128
# 使用对应新配置和新checkpoint评估（不可用旧checkpoint静默填充新Actor）。
python eval.py --config-name train_actor_lidar headless=true checkpoint=/path/to/new_checkpoint.pt
```

旧Actor通过 `train_legacy.yaml` 保留用于基线对照。ROS策略未同步新编码器，暂不能把新
checkpoint交给旧ROS policy_server。这里的短训练命令只是GPU冒烟，不是正式训练
推荐规模；现有周期评估可能比128步训练本身更耗时。

### 第二阶段验证状态

CPU测试使用真实PPO/TensorDict组件：旧/新前馈路径均执行多轮更新；验证Actor/Critic
观测隔离、梯度隔离、优化器参数唯一归属、全无回波有限值、时间批次形状、方位环绕、
checkpoint往返及拒绝错配、Hydra配置组合。还有旧Transformer/教师/辅助任务回归。
测试环境使用PyTorch2.8、TorchRL0.6、TensorDict0.6，未等同于项目随附版本或Isaac。
尚未验证Isaac GPU、项目collector实际运行及真实导航性能，下一步仍需仿真冒烟。

2026-12-22 第二阶段CPU验收：当时全部训练侧tests共64项通过（含新注意力/PPO16项）。
新增采样与重算log_prob一致、collector风格deepcopy及参数/buffer同步测试；
同维度但不同量程或速度限幅的checkpoint会拒绝。监督agent独立运行首轮13项，
后续恢复并完成最终16项复核，未发现阻断问题；动作限幅签名建议已落实。
该配置只用于前馈基线，循环能力由下方第三阶段配置单独开启。

## 第三阶段：SRU 与序列 PPO

```text
雷达空间编码 + 自身/目标Query融合 → 80维编码 → 单层SRU-LSTM(h,c各256维)
                                                 ↓
                               h + 当前age/ready → 两层256维MLP → 原Beta动作头
旧雷达 + 旧状态 + 动态描述 → 原前馈Critic（独立参数、独立输入）
```

`sru_memory.py` 实现参考文件的精化门控，而非名字相同的其它SRU库：

```text
i,f,o,g0 = linear_all([x,h])，对i/f/o做sigmoid
candidate = tanh(transform_gate(x) * g0)
keep = f² + 2*i*f*(1-f)
c_new = keep*c + (1-keep)*candidate
h_new = o*tanh(c_new)
```

线性权重使用正交初始化，forget门偏置为`1+randn`，其余偏置沿用Linear默认值。
没有接入Dropout、DML、多时间尺度辅助任务或旧单帧BC；保留独立的前馈对照配置。

### 两种时间尺度

- 只有`ready=true`且`scan_id`变化，才更新h/c；同一包的重复读取保持记忆。
  使用包编号而非一次性的new标志，避免部分环境reset引起全批观测重算时丢失更新。
- 环境首帧先清h/c再判断是否写入。延迟暖启动期间ready=false，不向记忆写入空包。
  真正采集但全无回波的包ready=true，仍是有意义的新观测。
- 动作头按控制频率运行，可以读到当前扫描年龄。自身/目标状态仍是扫描采集时刻
  的同步状态，**没有在两次扫描之间额外融合最新IMU/里程计**。延迟过大时控制质量
  可能受限，需后续仿真验证；如引入当前本体旁路，应单独修改接口及checkpoint版本。
- 每个环境分别保存运行时h/c和已消费包编号，跨rollout保留。运行时状态不是buffer，
  不写入checkpoint、不参与collector权重同步；加载checkpoint或显式reset时清空。

### PPO 回放与回合边界

- collector保存公开字段`rnn_h/rnn_c/rnn_reset/rnn_update`。h/c是动作计算前状态，
  字段不能以下划线开头，否则项目collector会丢弃。
- 按环境与连续时间段切块，只打乱块顺序；以块首采样状态启动，逐步重算空间编码
  和SRU。块内遇reset会截断旧回合记忆和梯度。短尾重复最后一个样本作填充，填充
  不更新记忆，也不参与Actor/Critic/entropy损失；每个真实样本每epoch使用一次。
- Critic bootstrap只调用原Critic分支，不额外推进Actor。真正terminated不bootstrap；
  时间截断仍从终止前next观测bootstrap，GAE递推在任何done边界停止。
- PPO训练不读写在线运行状态。更新参数后继续携带采样时的h/c，属于截断BPTT常见
  的旧参数状态近似；当前没有burn-in重建，不能声称跨整回合做完整反向传播。
- 周期评估会重置共用环境，因此评估前后清policy记忆，返回训练时额外调用
  `collector.reset()`刷新其缓存观测，并清collector策略副本的记忆。该缓存刷新也用于
  新前馈雷达基线，避免评估后首个动作使用上一轮训练的旧观测。
- 默认每环境rollout256控制步（4.096s），训练块128步（2.048s，约20个雷达包）。
  在线记忆可持续整个回合，但单块梯度只覆盖该窗口。大规模并行的显存/吞吐尚未实测；
  扩大环境数时需测量并调整minibatch数，不能直接沿用旧32步rollout的容量估计。

这提供了**空间特征驱动的学习型历史记忆**，没有实现显式SE(3)坐标变换、障碍物跟踪
或占据地图。无人机移动后历史空间关系能否学好、大障碍绕行是否改善，必须通过后续
消融与导航指标验证；仅接入SRU不代表已经验证这些能力。

### 配置与验收

```bash
cd isaac-training/training/scripts
# 需要原Isaac/GPU环境；2环境×256步，只用于入口/采样/反向传播冒烟。
python train.py --config-name train_actor_sru headless=true env.num_envs=2 max_frame_num=512
python eval.py --config-name train_actor_sru headless=true checkpoint=/path/to/sru_checkpoint.pt
```

新checkpoint签名版本3增加SRU隐藏维度、包门控语义和控制dt；不能与阶段2或旧Actor
checkpoint混用。默认train配置现为新雷达+SRU，ROS部署尚未适配。

CPU专项测试`test_actor_sru.py`使用真实PPO、TensorDict、SyncDataCollector及模拟向量环境，
检查在线/整段/切块回放的Beta参数和log_prob一致、跨rollout延续、多次局部reset、
延迟暖启动、重复包、padding损失过滤、历史梯度及reset截断、实际多epoch优化、
超时bootstrap、runtime与checkpoint隔离、评估后的collector恢复。另有传感器包编号测试。
这不是实际Isaac环境或随项目附带版本TorchRL的端到端测试；未验证CUDA、真实回波、
性能或导航收益。下一阶段先完成原环境冒烟和LSTM/SRU对照，再决定其它正则化模块。

2026-12-22 第三阶段CPU验收：训练侧74项测试通过，含SRU/真实collector专项9项、
传感器24项。监督agent审查未发现阻断问题；其独立执行5项通过、4项受沙箱共享内存
限制，主agent获准运行共享内存后完成全部测试。代码未启动GPU训练或ROS部署。

## 阶段3.1：普通LSTM对照与仿真验收入口

新增`train_actor_lstm.yaml`，继承SRU配置，只更改Actor模式和运行名称。
`LSTMCell`采用普通方程`c'=sigmoid(f)*c+sigmoid(i)*tanh(g)`、
`h'=sigmoid(o)*tanh(c')`，已通过与PyTorch `nn.LSTMCell`对齐权重后的数值核验。
两条循环路径使用相同的空间编码器结构、隐藏维度、门初始化规则、包更新频率、
reset/序列回放/优化流程。SRU比普通LSTM多一个`transform_gate`，**不是等参数量对照**，
也不保证同seed下其它模块初始权重逐元素相同；正式效果比较应采用多seed并报告参数量。
LSTM checkpoint签名版本4，SRU版本3及原参数键保持不变，二者明确拒绝互相加载。

新增`smoke_actor.py`与`smoke_actor.yaml`，用途是检查原Isaac环境的接线和数值，
不估计成功率、碰撞率或训练收敛效果。入口不调用`train.main`，不初始化W&B运行，
不录视频、不做周期长评估，也不保存训练checkpoint。

```bash
cd isaac-training/training/scripts
# 在原Isaac Python/Conda环境运行。只探测依赖与CUDA，不创建SimulationApp。
python smoke_actor.py --preflight

# 每种模式使用相同的短程检查配置。
python smoke_actor.py
python smoke_actor.py algo.actor.observation_mode=lidar_lstm
python smoke_actor.py algo.actor.observation_mode=lidar_attention algo.critic.use_actor_memory=false
```

- 默认2环境，每批64控制步，共2批、256个transition；每批执行1个PPO epoch。
  回合上限48步，保证默认测试时长可覆盖回合结束与后续reset。空间网格仍72×16，
  隐藏维度仍256，动态障碍仍80个、奖励和传感器参数沿用正式配置。
- 先创建SimulationApp，再导入依赖Kit的环境/控制器；使用项目的NavigationEnv、
  VelController和OmniDrones collector。当前底层IsaacEnv固定`cuda:0`，入口提前检查
  `device`与`sim.device`；同时拒绝过短时长、非有限时间参数及会被8类取整成非法数量
  的动态障碍配置。无论成功或失败，都在finally显式关闭SimulationApp。
- 检查原始Actor观测的shape/dtype/范围/有效性、每个环境至少发布两个雷达包、
  回合边界、新包门控、在线与切块回放的分布/log_prob一致、PPO参数实际更新及数值
  有限；同时检查跨rollout记忆、权重同步不清记忆，以及仅Actor输入的checkpoint往返。
  这不能替代静态/动态回波几何、真实姿态变换和旧奖励不变性的GPU对照测试。
- 输出当前Hydra运行目录中的`actor_smoke_report.json`，包含状态、解析后的配置、
  依赖位置、Actor/记忆参数量、采样数量、重置次数、回放误差、优化指标和CUDA峰值
  allocated显存。`smoke.report_path=/path/to/report.json`可以指定报告路径。
  `--preflight`的`ready_to_attempt`仅表示可尝试启动；检查失败使用非零退出码。
- CPU测试在模拟向量环境中调用**同一套检查函数**，实际使用TorchRL collector和PPO。
  它验证检查逻辑和循环策略，并未执行真实Isaac环境。2026-12-22本机预检结果为
  Darwin、PyTorch2.8 CPU、CUDA不可用、Isaac Kit/OmniDrones不可发现，故未启动仿真。

原环境冒烟通过后，正式训练可使用下面三个入口。前馈对照显式对齐rollout长度和
minibatch数；三者仍需保持相同场景、总transition预算、评估任务与多组seed。

```bash
python train.py --config-name train_actor_lidar headless=true algo.training_frame_num=256 algo.num_minibatches=4
python train.py --config-name train_actor_lstm headless=true
python train.py --config-name train_actor_sru headless=true
```

以上是训练入口，不是本轮已完成的训练实验。`smoke_actor`的短回合配置不能用于正式
绕墙效果比较，也不要把它的优化损失当作导航收益。Dropout/DML、ROS推理适配和完整
导航评估仍保留为后续阶段，当前阶段未同时引入这些变量。

2026-12-22 阶段3.1验收：训练侧98项CPU测试通过，其中循环策略专项16项、统一冒烟
检查17项；语法解析及`git diff --check`通过。另实际执行缺CUDA/Isaac时的命令入口，
确认非零退出、写出failed报告且未声称完成rollout。监督agent只读审查未发现默认
路径阻断问题，建议的时间参数与动态障碍数量检查已落实；未进行真实Isaac/GPU验收。

## 默认配置切换（2026-12-23）

`train.py`和`eval.py`继续加载`train.yaml`，该配置现在继承`train_actor_sru`。
不加`--config-name`即启用1152条射线的Actor雷达、空间注意力、256维SRU及序列PPO；
aux/BC/teacher均关闭。场景、Critic、奖励及命令行覆盖方式沿用原设置。
原始完整配置保存为`train_legacy.yaml`，也是各新配置共享场景/奖励设置的基础。

```bash
cd isaac-training/training/scripts
python train.py headless=true
python eval.py headless=true checkpoint=/path/to/sru_checkpoint.pt
# 旧策略对照及旧checkpoint评估须显式选择legacy配置。
python train.py --config-name train_legacy headless=true
python eval.py --config-name train_legacy headless=true checkpoint=/path/to/legacy_checkpoint.pt
```

前馈、普通LSTM、SRU及短程检查的显式配置名仍可使用；旧checkpoint不能直接加载到
新的默认Actor结构。正式训练前可运行`python smoke_actor.py`检查原Isaac/CUDA环境。

## 阶段3.2：轻度任务相关噪声增强（2026-12-23）

本阶段保持观测字段、网络结构和checkpoint签名不变，先增加可独立关闭的扰动：

1. **每回合幅度变化**：每环境在回合首采集时均匀采样`episode_noise_scale=[0.5,1.25]`，
   整回合固定；缩放测距/整帧共同偏移/目标/速度/角速度白噪声以及新增慢变偏差。
   不缩放丢点率、repeat概率、burst概率、采样频率或延迟。
2. **时间相关的速度测量偏差**：线速度/角速度基准稳态标准差分别0.02m/s、0.005rad/s，
   相关时间常数2s，按每环境真实采集时间间隔计算`rho=exp(-dt/tau)`；创新项使用
   `sqrt(1-rho²)`保持稳态方差，首采集从稳态分布初始化。不会随回合时间无限累积。
   只作用于14维状态中的[3:9]，不改变目标、重力方向或yaw cos/sin；不是姿态漂移模型。
3. **短时连续断流**：已有有效包且没有正在进行的burst时，每个采集机会以0.5%概率
   触发连续2个发布机会被阻止，10Hz下名义约200ms；此前3%独立repeat仍保留。
   首个有效包豁免。扫描/采集状态/时间戳/包ID成对保持，age持续增长，SRU不会重复写入。
   后台采集继续，恢复时回到原固定延迟队列的当前输出，不补发积压包。

burst和repeat可相邻发生，因此不能把2帧当作观测年龄上限，也不能把0.5%当成总丢帧率。
上述参数均为保守实验起点，没有实机标定；每回合缩放后线速度白噪声与偏差叠加的强度
也不等同于原单项标准差。需要通过后续训练结果决定是否保留/调大/调小。

每环境新增运行状态包括强度、6维偏差、上次偏差更新时间、burst剩余机会数；reset局部
清理，训练/评估模式切换清理全批，独立RNG不消耗PPO/环境随机流。读取观测与PPO回放
不会再次采样噪声。默认评估关闭这些随机项，仍保留10Hz和原固定延迟；设置
`sensor.actor_lidar.train_only=false`可开展带噪评估。

```bash
cd isaac-training/training/scripts
# 默认：新雷达+SRU+轻度增强。
python train.py headless=true
# 恢复阶段3.1的噪声分布，保持其它配置一致；引号兼容zsh。
python train.py headless=true 'sensor.actor_lidar.episode_noise_scale=[1.0,1.0]' sensor.actor_lidar.velocity_bias_std=0 sensor.actor_lidar.angular_velocity_bias_std=0 sensor.actor_lidar.burst_drop_prob=0
# 同一模型在训练噪声分布下评估。
python eval.py headless=true checkpoint=/path/to/sru_checkpoint.pt sensor.actor_lidar.train_only=false
```

“恢复噪声分布”不保证逐样本随机序列相同；完整对照须独立训练并记录seed和解析后的配置。
checkpoint结构保持兼容，但噪声配置不属于结构签名，不能单凭权重文件推断训练时的增强。
当前未引入最新本体状态旁路、姿态/位置漂移、扇区缺失、扫描内运动畸变或随机延迟，
这些保留为实测后再决定的改动。

2026-12-23验证：训练侧**115项CPU测试通过**，其中传感器40项、循环策略17项。
验证了偏差稳态方差和物理时间相关性、幅度缩放、独立环境/reset、模式切换、无源数据
污染、无全局RNG消耗、断流恢复、实际带噪数据包在线/切块回放一致性，以及全部旧回归。
默认、关闭新增增强、关闭全部随机扰动、带噪评估的Hydra配置均解析通过，网络/奖励相同。
本轮监督agent因额度限制未完成新增噪声的独立复核。未运行Isaac/CUDA、ROS或效果训练，
不能把测试通过表述为已提升避障率。项目级交接同步更新于根目录`PROJECT_HANDOFF.md`。

## 阶段 3.3：按包编码与共享雷达 Critic（2026-12-25）

用户要求减少重复雷达包的编码，并使 Critic 与 Actor 的雷达观测一致。
默认新方案启用 `algo.critic.lidar_source=actor_shared`；`legacy` 保留原独立 Critic 对照。
本阶段替代上文独立空间编码器、Actor 雷达变化不影响 Critic 的历史约束。

```text
同一份 1152 条雷达距离/有效性（含相同噪声、延迟）
                  ↓
共享 CNN + 几何位置编码 + 空间自注意力
                  ├→ 状态 Query 交叉注意力 → SRU/LSTM → Actor
                  └→ 平均池化 64 维 + 原状态 8 维 + 动态障碍编码 64 维
                                         → MLP 256/256 → Critic 价值
```

- 在线循环 Actor 仅在新包到达时做空间编码及状态融合；共享 Critic 需要的空间 Token
  按环境、包编号、ready、reset 和权重版本缓存。首次无有效包时，Critic 编码约定的空扫描。
  记忆保持期间，扫描年龄仍进入 Actor 输出头；Critic 自身状态/动态障碍分支每控制步运行。
- PPO 循环回放按环境、回合与连续包去重，同一 mini-batch 的空间 Token 计算一次，
  不合并不同环境、不同回合或序列外数据；序列首帧即便是重复包也单独作为代表。
  Actor Query 只计算有效记忆更新位置，padding 不参与损失。
- 每次更新都按当前权重建立新的计算图。Actor 与 Critic 的损失共同训练空间主干，
  参数仅注册于 Actor 一侧并由其优化器更新一次；特权动态信息不进入 Actor 前向路径。
- TorchRL 的 `.data` 权重同步未必触发参数 version 改变，因此另用同步的修订计数使缓存失效；
  加载检查点、切换训练/评估模式或 reset 也会清理相应缓存。
- Critic bootstrap 去重后按 `algo.critic.bootstrap_batch_size=256` 分块编码和估值，
  不改在线记忆或缓存；终止观测与下一回合分开。前馈对照的打散 PPO 批次仍逐样本编码。
- 144 条旧射线保留用于奖励/判碰，默认 Critic 不再读取它们。没有更改环境动态真值或奖励定义。
- 新 Critic 有独立签名，拒绝旧分支检查点误载；Actor 本身的输入和记忆签名保持原语义。

CPU 全回归 142 项通过、1 项 CUDA 检查跳过。新增 15 项检查覆盖稀疏/完整编码的数值与
参数梯度一致性、真实 TorchRL 采集/PPO、权重同步、局部 reset、检查点隔离和分块 bootstrap。
固定权重下 4 环境×20 控制步、每 5 步一个雷达包，空间编码样本数为 16，逐步编码为 80。
此为受控计算计数，不代表端到端 GPU 吞吐提升 5 倍。真实 GPU 和导航效果仍待实测。
