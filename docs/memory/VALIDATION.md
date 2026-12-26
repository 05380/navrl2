# 验证与实验索引

更新日期为 2026-12-25。历史验证与本次执行分别记录；V-001 仍为历史证据。

## V-001 · 5.1 适配的本地 CPU 验证

状态为历史已执行，代码范围随后提交于 `b42dc8d`。
依据为本会话先前工具输出和 [历史交接](archive/PROJECT_HANDOFF-2026-12-24.md)，
当时工作树还未提交，因此不声称是干净提交的独立复测。

- 环境为 macOS arm64，uv 临时 Python 3.11.18、PyTorch 2.7.0、
  TorchRL 0.6.0、TensorDict 0.6.2、Warp 1.9.1。
- 全部 121 项 CPU 回归通过，测试源码在 [training/tests](../../isaac-training/training/tests/)。
- 真实 USD 的初始高度、关节引用、转子顺序与 Warp CPU 射线已检查。
- 使用 PhysX 接口替身完成 1024 条样本的训练循环、W&B 离线记录、检查点保存、
  重载及评估。独立监督复核覆盖了部分 USD、转子和射线检查。
- 局限为没有 Kit、真实 GPU 动力学或学习效果验收。临时日志与模型未保存为仓库内证据，
  不能把本条当作可下载的原始实验报告。

可在具有这些依赖的环境中从 `isaac-training/` 重跑 CPU 回归。
部分 5.1 测试会在缺少 Warp、USD 等库时跳过，应同时记录通过数和跳过数。

```bash
python -m pytest -q training/tests
```

## V-002 · 目标机 Isaac Sim 5.1 GPU 验收

状态为待执行。目标为 Ubuntu 22.04 / 24.04、已有 uv 环境及 Isaac Sim 5.1.0。
目前没有收到目标机的实际输出。

按 [操作说明](../../isaac-training/ISAAC_SIM_5_1.md) 执行 check、smoke 和 trial。
重点留存解释器与包版本、GPU/驱动、代码版本与未提交差异、实际命令、退出码、
`actor_smoke_report.json`、第一条异常和最终模型位置。
`ready_to_attempt` 只能证明环境可发现，`passed` 还需区分由哪套环境运行。

## V-003 · 导航性能、ROS 与实机

状态为当前新版方案待验证。成功率、碰撞、超时、路径效率、训练吞吐量和显存
尚无本轮实测结果。历史论文/ROS 数据在 [归档](archive/PROJECT_HANDOFF-2026-12-24.md)，
本次没有重新确认。不同策略、仿真版本和场景的结果必须单独记录。

## V-004 · 50 Hz 参数与相关 CPU 回归

日期为 2026-12-25，基线为 `a1fdd9c` 加本次工作树修改。环境为本机 macOS arm64，
使用 `/private/tmp/navrl51-311/bin/python` 临时 CPU 环境，无真实 Kit/GPU。

- Hydra 解析 `train`、`train_actor_lidar`、`train_actor_lstm`、`train_legacy`，
  确认控制 50 Hz、mini-batches 8、评估/保存 1000。
- 用真实 ActorLidarStream 在 0–1 秒、0.02 秒步长下检查采集步为 0、5、10…50。
  用真实序列分批器检查 2/4/8 环境分别产生 4/8/8 批，所有样本恰好覆盖一次。
- 第一轮沙箱测试为 72 通过、14 失败、1 跳过；13 个失败受 PyTorch 共享内存权限阻止，
  另一个为旧后端退出漏调 `app.close()`。获准沙箱外复测为 85 通过、1 失败、1 跳过，确认退出缺陷。
- 修复退出函数后复测 `test_isaac51.py`，11 项通过。其余三个文件此前已通过；
  合计涉及的 87 项中，86 项已有通过结果，1 项 CUDA 专用测试因本机无 CUDA 跳过。
  不将分次结果描述为最终代码上的全套单次重跑。

从仓库根目录执行的相关回归命令（临时解释器路径仅属于本机）：

```bash
/private/tmp/navrl51-311/bin/python -m pytest -q --tb=short --disable-warnings isaac-training/training/tests/test_actor_smoke.py isaac-training/training/tests/test_actor_lidar.py isaac-training/training/tests/test_actor_sru.py isaac-training/training/tests/test_isaac51.py
/private/tmp/navrl51-311/bin/python -m pytest -q --tb=short --disable-warnings isaac-training/training/tests/test_isaac51.py
```

证据为本次工具输出，未另存原始日志。新步长下真实飞行动力学稳定性、显存、吞吐量和学习效果仍待目标机验收。

## V-005 · 重复包优化和共享 Critic 的 CPU 回归

日期为 2026-12-25，版本为 `a1fdd9c` 加未提交的 50 Hz 调整及共享雷达改动，
环境仍为本机 macOS arm64、`/private/tmp/navrl51-311/bin/python`，无 CUDA/Kit。

- 原有相关 62 项通过、1 CUDA 跳过；新增 [15 项专项验证](../../isaac-training/training/tests/test_shared_lidar.py) 全部通过。
- 最终完整回归 **142 项通过、1 项 CUDA 跳过**，退出码 0，pytest 报告耗时 6.76 秒。
  [原始 pytest 摘要](evidence/2026-12-25-shared-lidar-pytest.txt) 保存在仓库。
- 与逐控制步完整编码对照，在线动作/价值、序列输出及参数梯度一致。
  同时验证跨回合和截断序列、padding、权重同步后的缓存失效、真实 TorchRL PPO 更新、
  检查点重载、特权信息隔离，以及 next-value 分块估值不推进 Actor 记忆。
- 受控固定权重测试采用四环境、20 控制步，每五步新包：空间编码样本计数 16 对 80。
  此为重复编码数量验证，不是目标 GPU profiling，也不证明整体训练加速五倍或导航效果提升。

从仓库根目录执行（采集器需要 PyTorch 共享内存，已获准在沙箱外运行）：

```bash
/private/tmp/navrl51-311/bin/python -m pytest -q --tb=short --disable-warnings isaac-training/training/tests
```

默认共享主干、状态 Query 和特权 Critic 的梯度路径测试通过；旧独立 Critic 仍可选择。
真实 GPU 物理/显存/吞吐、长期训练稳定性和成功率待目标机实验。

## V-006 · 特权观测与 Actor 记忆（2026-12-26）

本机 macOS CPU，基线 `152eab8` 加本轮工作树改动。仓库根目录运行
`/private/tmp/navrl51-311/bin/python -m pytest -q --tb=short --disable-warnings isaac-training/training/tests`。
144 项通过，1 项 CUDA 专用测试跳过。包含模拟 PhysX 的采集与 PPO，以及
[逐步价值、超时和梯度测试](../../isaac-training/training/tests/test_privileged_memory.py)。
目标机吞吐、显存和多种子训练成绩待测。

## 以后每次验证应保留什么

| 字段 | 内容 |
|---|---|
| 版本 | commit、分支、未提交差异或补丁位置 |
| 环境 | CPU/GPU、系统、解释器、关键库、仿真版本 |
| 输入 | 配置名、完整覆盖参数、seed、场景、初始 checkpoint |
| 执行 | 命令、日期、完成/中断、退出码 |
| 输出 | 测试数量或指标、日志/JSON/权重位置 |
| 解释 | 证明了什么、尚未证明什么、与哪次结果可比较 |

实验文件不在仓库时，注明所属机器及保存位置。只有人工口述结果时明确标注，
待原始证据补齐后再更新结论。任何失败也应记录，避免后续会话重复排查。
