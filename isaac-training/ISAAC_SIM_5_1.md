# Ubuntu 上用已有的 uv 环境运行 Isaac Sim 5.1.0

这条路径使用 Isaac Sim 5.1.0、Python 3.11、CUDA 版 PyTorch，以及仓库自带的 Hummingbird 资产。目标是 Ubuntu 22.04 / 24.04 x86_64。假设原来的 uv 虚拟环境已经能运行 Isaac Sim 5.1.0。完整仓库和单独的训练压缩包都能使用以下命令。

## 1. 选中已有环境

在完整仓库的 `isaac-training/` 下，或者压缩包解压后的 `NavRL-IsaacSim-5.1.0/` 目录下执行。将第一行换成原来安装 Isaac Sim 的 uv 环境内的 Python 绝对路径。如果你已经激活了那个环境，也可以用 `ISAAC_PY="$VIRTUAL_ENV/bin/python"`。

```bash
ISAAC_PY="/实际路径/.venv/bin/python"
"$ISAAC_PY" -c 'import sys, torch, importlib.metadata as m; print(sys.executable, sys.version, m.version("isaacsim"), torch.__version__, torch.cuda.is_available())'
"$ISAAC_PY" navrl51.py install
"$ISAAC_PY" navrl51.py check
```

第一条检查应显示 Python 3.11、Isaac Sim 5.1.0（发行包可能显示 5.1.0.0）和 CUDA 可用。安装器执行 `uv pip install --python` 并指向当前解释器，固定 TensorDict 0.6.2 和 TorchRL 0.6.0。它会修改这个虚拟环境中的训练依赖，不改 `pyproject.toml` 和 `uv.lock`，也不重新安装 PyTorch。若原项目之后执行了严格的 `uv sync`，可能需要重新运行 `install`。完整仓库的 `setup.sh` 是旧版 2023.1 的安装流程，5.1 跳过它。不要将旧的 `third_party/warp`、`rl`、`tensordict` 或 Orbit 扩展加入 `PYTHONPATH`。

`check` 输出的 `ready_to_attempt` 代表 Python 依赖和资产可发现。Kit、PhysX 和雷达需由下一步实测。第一次启动时按 NVIDIA 提示处理许可或下载扩展。W&B 离线模式只控制实验记录。

## 2. 先做两次短测

```bash
"$ISAAC_PY" navrl51.py smoke smoke.report_path=./actor_smoke_report.json
"$ISAAC_PY" navrl51.py trial
```

- `smoke` 先向四个旋翼施加等量、略高于悬停所需的推力，检查上升位移、水平漂移和四元数。再做两环境 × 64 控制步 × 两批的采集，检查雷达、记忆更新、回合重置、PPO 更新和权重回读。它不保存训练模型。报告的 `status` 应为 `passed`，并包含 `physics.lift_m`、`physics_dt` 和显存统计。
- `trial` 用正式训练入口跑 1024 条样本，默认两环境、每轮各 256 步、每局上限 96 步。包含评估、离线日志、`checkpoint_0.pt` 和 `checkpoint_final.pt`。终端会打印最终权重的绝对路径。该短测不能衡量导航成功率。
- 失败时先看终端中第一条 Python 异常和 JSON 报告的 `error`。如果 Kit 在 Python 捕获异常前退出，保留下面命令产生的日志。

```bash
HYDRA_FULL_ERROR=1 "$ISAAC_PY" navrl51.py smoke smoke.report_path=./actor_smoke_report.json > navrl51-smoke.log 2>&1
```

## 3. 正式训练与评估

```bash
"$ISAAC_PY" navrl51.py train env.num_envs=2
"$ISAAC_PY" navrl51.py eval checkpoint=/绝对路径/checkpoint_final.pt
```

`train` 和 `eval` 默认带 `headless=true wandb.mode=offline`，可追加 Hydra 参数覆盖。无窗口时默认保留数值评估，关闭视频以减少 RTX 和显存负担。如需录制可加 `viewer.record_video=true`。设置 `headless=false` 会打开界面。检查完整配置可运行 `"$ISAAC_PY" navrl51.py train --cfg job`。

默认从头训练 LiDAR + 注意力 + SRU，保留 Critic 动态障碍物输入和奖励。训练上限沿用 14 亿条样本，`env.num_envs=2` 只控制并行数。若希望先看训练趋势，可追加 `max_frame_num=51200 eval_interval=50 save_interval=50`。旧策略权重需要显式选择对应的 `--config-name train_legacy`。仿真版本由启动器选择，策略配置单独选择。

默认控制频率为 50 Hz（`sim.dt=0.02 sim.substeps=1`），Actor 雷达仍为 10 Hz。
每轮每环境采集 256 步，即 5.12 秒仿真时间；128 步训练序列对应 2.56 秒。
mini-batches 配置为 8，实际批数受可用序列数限制：两环境每轮只有 4 段，至少四环境才能分成 8 批。
评估与保存均保持每 1000 个采集/PPO 迭代执行，包含编号 0，不是每 1000 个 episode；结束时另存最终权重。
更改步长也会改变按步计数的时长，例如默认 2200 步回合上限现为 44 秒；奖励窗口和折扣系数本次未重调。
SRU/LSTM 检查点签名包含实际控制步长，旧步长权重不能直接加载到新默认配置；复现旧实验需匹配原步长及其他配置。
已有 `dist/` ZIP 不会随源码修改自动更新，使用压缩包训练前需要重新打包。

默认 SRU 训练和 LSTM 对照使用 `algo.critic.lidar_source=privileged_clean` 和
`algo.critic.use_actor_memory=false`。环境每个控制步查询 1152 条射线的当前静态及动态最近回波。
到 Actor 采集时刻，环境将同一次查询的结果送入 10 Hz 噪声与延迟队列。
Critic 使用当前干净回波，与 Actor 共用空间编码参数，分别计算特征。

前馈价值网络读取雷达特征、自身/目标状态、动态障碍物特征、Actor 扫描年龄与就绪标志。
开启记忆对照时，价值网络额外读取决策时刻 h、c 的 detach 副本。

对照实验可使用相同种子、场景和采样预算，从头分别训练以下两组。

```bash
"$ISAAC_PY" navrl51.py train
"$ISAAC_PY" navrl51.py train algo.critic.use_actor_memory=true
```

第一组为默认方案。第二组显式开启 Critic 的记忆输入，评估其检查点时也应指定 `algo.critic.use_actor_memory=true`。旧共享回波 SRU 检查点需同时指定
`algo.critic.lidar_source=actor_shared algo.critic.use_actor_memory=false`，并匹配原控制步长。
独立旧雷达 Critic 对应 `lidar_source=legacy` 和关闭记忆。前馈配置 `train_actor_lidar`
默认使用旧共享回波 Critic，比较记忆收益时使用上面的两组 SRU 命令。

## 实现和验证范围

5.1 使用原生 SimulationContext、GridCloner 和 PhysX 关节张量，复用 Hummingbird USD、旋翼模型和 Lee 控制器。地形沿用项目障碍物与墙体生成函数和仓库中的纯 NumPy 高度场转换，射线由 Sim 自带的 Warp 计算。默认两条路径均采用全姿态 1152 条射线；仅偏航旋转的旧 144 条射线仍用于奖励、判碰和旧 Critic 对照，不接入默认 Critic 网络。动态障碍物的状态张量仍负责雷达求交、奖励和判碰，几何显示按需创建。实际时间步以启动日志为准。

本地能检验 USD 资产、Warp CPU、任务、采集器、PPO 和检查点流程。目标机还要验证 Kit 启动、GPU 物理、射线、所需显存和可选视频。两个仿真版本的轨迹和训练成绩需要分别测量。

参考 [NVIDIA 5.1 Python 安装说明](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/install_python.html)、[PhysX 张量接口](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/107.3/extensions/runtime/source/omni.physics.tensors/docs/api/python.html) 和 [uv 环境选择](https://docs.astral.sh/uv/pip/environments/)。
