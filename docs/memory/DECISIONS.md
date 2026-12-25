# 项目设计决策

建立日期为 2026-12-24。以下条目从用户指示、当前代码和已有交接提取。
用户的新指示可以替代旧决定。改动时保留决策编号和替代关系。

## D-001 · Actor 使用可观测信息

状态为现行，来源为用户的 Actor 观测改造要求，实现在 `f98f4b2`。

Actor 的原始信息限定为雷达、自身与目标状态。动态障碍物真实位置、速度和身份
可以用于仿真回波计算，不能直接作为 Actor 特征。Critic 和奖励保留已有信息路径。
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

## 新决策记录格式

新增条目注明编号、日期、现行或已替代状态、用户依据或工程依据、选择原因、
涉及代码与验证限制。如果改变了上述范围，说明替代了哪一条和为什么。
