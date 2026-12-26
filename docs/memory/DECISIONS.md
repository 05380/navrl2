# 项目设计决策

建立日期为 2026-12-24。以下条目从用户指示、当前代码和已有交接提取。
用户的新指示可以替代旧决定。改动时保留决策编号和替代关系。

## D-001 · Actor 使用可观测信息

状态为现行，来源为用户的 Actor 观测改造要求，实现在 `f98f4b2`。

Actor 的原始信息限定为雷达、自身与目标状态。动态障碍物真实位置、速度和身份
可以用于仿真回波计算，不能直接作为 Actor 特征。最初 Critic 和奖励保留已有信息路径；
2026-12-25 依用户新要求以 D-007 替代 Critic 雷达分支，奖励和动态障碍物信息保留。
扫描年龄、有效标志与包编号用于处理传感器时序。

证据见 [观测与噪声模块](../../isaac-training/training/scripts/actor_lidar.py)、
[环境](../../isaac-training/training/scripts/env.py) 和 [策略](../../isaac-training/training/scripts/ppo.py)。

## D-002 · SRU 独立于多时间尺度辅助任务

状态为现行，来源为用户指出辅助任务现阶段收效甚微，希望 SRU 单独推进。

主方案采用空间注意力和 SRU，默认关闭多时间尺度辅助任务、旧行为克隆和教师。
保留前馈及普通 LSTM 对照。辅助任务可另行消融，不能写成 SRU 的必需组成部分。
SRU 效果尚需实验，不能把压缩记忆表述为已具备显式空间坐标更新。

证据见 [SRU 计划](../../isaac-training/training/docs/actor_sru_plan.md)、
[配置](../../isaac-training/training/cfg/train_actor_sru.yaml) 和
[循环单元](../../isaac-training/training/scripts/sru_memory.py)。

## D-003 · MID-360 启发的仿真与轻度噪声

状态为现行，来源为用户要求参考 MID-360、加入噪声延迟并在实测后继续优化。

当前采用规则角度网格和工程噪声起点。它不是硬件非重复扫描或完整误差模型的复现。
自身/目标状态与雷达成对采集和延迟，先保证时序一致，再根据训练结果调整增强强度。

证据见 [传感器配置](../../isaac-training/training/cfg/drone.yaml) 和
[阶段计划](../../isaac-training/training/docs/actor_sru_plan.md)。

## D-004 · 目标机使用已有 uv + Isaac Sim 5.1.0

状态为现行，来源为用户指定另一台 Ubuntu 电脑及现有 uv 安装环境，实现在 `b42dc8d`。

5.1 后端复用 Hummingbird USD、飞控与任务逻辑，通过原生 PhysX 和 Warp 实现。
新启动器使用已有环境，训练依赖版本固定，旧仿真后端保留。
策略配置选择与仿真后端选择独立，按仿真实际步长处理时序。

证据见 [操作说明](../../isaac-training/ISAAC_SIM_5_1.md)、
[启动器](../../isaac-training/navrl51.py) 和 [5.1 后端](../../isaac-training/training/scripts/isaac51.py)。

## D-005 · 论文、训练与部署分别追踪版本

状态为现行工作边界，来源为历史交接和本次核验范围。

新 Actor 尚未完成 ROS 部署适配，CPU 验证不能替代 GPU 或实机验收。
历史论文以 `6e137e9` 为方法依据的口径保留为历史证据。处理论文时应重新核对用户要求、
论文源文件和对应代码版本，不能把最新训练实现自动写成已有论文成果。

来源见 [历史交接](archive/PROJECT_HANDOFF-2026-12-24.md) 的论文、ROS 和验证章节。

## D-006 · 50 Hz 控制与训练分批

状态为现行，日期为 2026-12-25，来源为用户要求控制频率改为 50 Hz、mini-batches 改为 8，
评估和保存保持 1000 轮。共同配置使用 `sim.dt=0.02`、`substeps=1`；smoke 保留专用小批配置。
雷达仍为 10 Hz，rollout/序列长度仍为 256/128 步。1000 轮指采集/PPO 迭代，包含编号 0。
循环 PPO 实际批数不能超过可用序列段数，两环境为 4 批，至少四环境才能分成 8 批。
没有同时调整按步计数的奖励窗口、折扣或回合步数；物理时长随步长变化，后续实验需记录。
控制步长属于循环策略检查点签名，不能将旧步长权重静默用于新默认配置。

配置及操作含义见 [5.1 说明](../../isaac-training/ISAAC_SIM_5_1.md) 和
[本次记录](sessions/2026-12-25-control-50hz.md)。

## D-007 · 按包编码与 Actor/Critic 共享空间主干

状态为现行，日期为 2026-12-25，来源为用户要求优化重复扫描，并统一 Actor/Critic 雷达。
替代 D-001 中 Critic 雷达链路保持旧实现的部分，不改变 Actor 可观测信息边界和奖励定义。

默认新策略共用同一份 1152 射线包（含相同噪声、延迟）及 CNN/位置编码/自注意力。
Actor 保留自身状态 Query 与 SRU；Critic 池化空间 Token 后结合原状态和动态障碍物特权描述。
共同空间主干接受两种损失的梯度，仅由一个优化器拥有；动态真值不进入 Actor 前向计算。
在线空间缓存按包、环境、reset、权重版本失效；PPO 每批从原始扫描重算去重后的特征，
不使用跨优化步的脱离计算图缓存。Critic bootstrap 分块，不推进 Actor 记忆。

144 条旧射线暂留给奖励与判碰，保留 `algo.critic.lidar_source=legacy` 供旧模型复现。
新 Critic 签名与旧分支不兼容；当前从头训练共享方案。更改结构的避障效果需单独实验。
证据见 [阶段 3.3](../../isaac-training/training/docs/actor_sru_plan.md)、
[专项测试](../../isaac-training/training/tests/test_shared_lidar.py) 和 [会话记录](sessions/2026-12-25-shared-lidar.md)。

## D-008 · 特权观测加 Actor 记忆（2026-12-26）

依用户确认，D-007 的共享回波作为对照保留。循环 Actor 的默认 Critic 每控制步读取当前干净雷达，
使用同一空间编码器的权重。h、c 来自 Actor 处理当前观测后的决策状态，价值网络读取其 detach 副本。
关闭记忆对照保留相同的雷达、动态障碍物和时间信息。见 [训练说明](../../isaac-training/ISAAC_SIM_5_1.md)。

2026-12-26 默认组更新。按用户要求，SRU/LSTM 默认关闭 Critic 的记忆输入，显式设为 true 用于研究记忆收益。两组共用相同干净特权观测。

## 新决策记录格式

新增条目注明编号、日期、现行或已替代状态、用户依据或工程依据、选择原因、
涉及代码与验证限制。如果改变了上述范围，说明替代了哪一条和为什么。
