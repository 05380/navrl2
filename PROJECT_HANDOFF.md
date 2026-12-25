# ForesightNav / NavRL 项目交接

更新日期为 2026-12-25。本文件保留当前工作摘要，完整规则与历史入口见
[项目记忆索引](docs/memory/README.md)。

## 当前目标

在另一台 Ubuntu 22.04 / 24.04 电脑的已有 uv 环境中，
用 Isaac Sim 5.1.0 训练新版 LiDAR + 空间注意力 + SRU 策略。
代码适配和本地 CPU 验证已完成，目标机真实 GPU 仿真验收待完成。

## 版本快照

本次调整训练参数前，分支为 `2-14-7-1`，HEAD 为
`a1fdd9c3b727915a77bcfd1861022b60123cc630`，开始工作前工作树干净。
本次 50 Hz / mini-batches、重复包编码优化和共享雷达 Critic 调整位于该提交之后。
开始共享雷达任务时，前一轮参数与记忆修改仍未提交，均予以保留。以后用 `python3 tools/project_memory.py status`
检查实时状态，下面的提交用途说明不代表远端已同步。

| 提交 | 内容 |
|---|---|
| `4166fcd` | 动态障碍物 Obstacle Transformer |
| `f98f4b2` | Actor 专用雷达、注意力、SRU、序列 PPO 和噪声增强 |
| `b42dc8d` | Isaac Sim 5.1.0 适配与 uv 启动流程 |
| `a1fdd9c` | 项目记忆机制及后续运行适配 |

## 当前训练方案

- 默认配置继承 `train → train_actor_sru → train_actor_lidar → train_legacy`。
  默认 Actor 模式为 `lidar_sru`，另有前馈与普通 LSTM 对照。
- Actor 接收 1152 条射线构成的距离/有效性网格及自身、目标状态。量程 20 米，
  10 Hz，名义一帧固定延迟，训练阶段有测量噪声、慢变速度偏差和短时丢帧。
  动态障碍物真值仅参与模拟回波，不直接作为 Actor 特征输入。
- 雷达经 CNN、几何位置编码、自注意力，与自身/目标状态交叉注意力融合后进入 SRU。
  在线重复包复用空间特征，新数据包更新记忆；序列 PPO 按包去重编码，每批以当前权重重算。
  回合重置清理记忆，权重更新使空间缓存失效，扫描年龄仍按控制步进入 Actor 输出头。
- 默认 `algo.critic.lidar_source=actor_shared`，Critic 复用同一份 1152 条雷达及空间编码，
  池化 64 维 + 原 8 维状态 + 动态障碍物编码 64 维 → MLP 256/256 → 价值。
  共享空间主干接收两种损失的梯度，特权动态信息只进入 Critic；Critic 仍无循环记忆。
  旧 144 条射线仍服务奖励、判碰和 `lidar_source=legacy` 对照，默认 Critic 不再读取。
  SRU 方案默认关闭多时间尺度辅助任务、行为克隆和墙体教师。
- 默认控制频率为 50 Hz（`sim.dt=0.02`、`substeps=1`），雷达仍为 10 Hz。
  每环境 rollout 为 256 步（5.12 秒），训练序列为 128 步（2.56 秒）。
  mini-batches 配置为 8；两环境只有 4 段序列，实际分成 4 批，至少四环境才能分成 8 批。
  评估/保存间隔仍为 1000 个采集/PPO 迭代，包含编号 0。默认 2200 步回合上限现为 44 秒。
  默认总量仍是 14 亿条样本，`env.num_envs=2` 只指定并行数，不是代码上限。默认 `wall_style=0`。
- 5.1 使用原生 PhysX 与 Warp，复用 Hummingbird USD、旋翼模型和飞控。
  实际控制时间以 PhysX 步长为准。无窗口时默认关闭视频，保留数值评估。
- 新策略尚未完成 ROS 部署适配。SRU 是学习型压缩记忆，没有显式历史点坐标变换或障碍物跟踪。

当前参数应以 [训练配置](isaac-training/training/cfg/train.yaml) 及其继承文件为准。
长期设计意图见 [设计决策](docs/memory/DECISIONS.md)。

## 已验证和未验证

此前在本机 macOS 的 Python 3.11 / PyTorch 2.7.0 CPU 环境完成 121 项回归。
使用 PhysX 测试替身完成了 1024 条样本的训练循环、离线记录、检查点保存和重载。
真实 USD 与 Warp CPU 射线也已检查，另有监督 agent 的局部复核。

这些结果不包含真实 Isaac Sim 5.1 GPU 飞行动力学、吞吐量、显存或导航学习效果。
2026-12-25 完成参数解析、50 Hz 采样与序列分批检查，以及相关 CPU 回归；
回归发现并修复旧后端退出时漏调 `app.close()`。随后共享雷达优化的完整 CPU 回归为
142 项通过、1 项 CUDA 测试跳过，包含与逐步编码的输出及参数梯度对照。
旧 SRU/LSTM 权重需匹配原控制步长，旧 Critic 权重还需选择 `algo.critic.lidar_source=legacy`。
证据来源、测试数量与命令见
[验证记录](docs/memory/VALIDATION.md)。

## 下一步

1. 在目标电脑按 [5.1 操作说明](isaac-training/ISAAC_SIM_5_1.md) 使用已有 uv 环境，
   运行 `navrl51.py check` 和 `smoke`。记录解释器、GPU/驱动、代码版本及 JSON/日志。
2. 检查升力、姿态、雷达、重置和 PPO，再运行 `trial` 验证评估与检查点流程。
   遇到失败记录第一条异常、复现命令和修复后的复测结果。
3. 通过后开展正式训练，再根据实际吞吐量和显存调整并行数。
   对大障碍物的提升需在明确的墙体场景与基线对比中验证。
4. 后续单独推进 ROS 部署同构和论文实验。现阶段没有目标机地址、uv 环境绝对路径或远程访问授权。

## 查阅入口

- [5.1 安装、短测、训练和评估](isaac-training/ISAAC_SIM_5_1.md)
- [Actor/SRU 分阶段设计](isaac-training/training/docs/actor_sru_plan.md)
- [历史交接原文](docs/memory/archive/PROJECT_HANDOFF-2026-12-24.md)，含论文和 ROS 记录
- [本次记忆机制建立记录](docs/memory/sessions/2026-12-24-memory-bootstrap.md)
- [50 Hz 参数调整与观测链路核对](docs/memory/sessions/2026-12-25-control-50hz.md)
- [重复包编码与共享 Critic](docs/memory/sessions/2026-12-25-shared-lidar.md)

`isaac-training/dist/` 被 Git 忽略，训练 ZIP 是本地交付物，不会自动进入 GitHub。
已有 ZIP 未随本次源码调整重新打包，使用前需重新生成。
完整仓库包含训练所需源码与资产。旧文档中的 Mac 绝对路径、旧权重路径和旧提交状态只作历史线索。
