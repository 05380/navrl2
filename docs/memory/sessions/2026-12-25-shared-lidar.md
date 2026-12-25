# 2026-12-25 · 按包编码与共享雷达 Critic

## 基线和请求

基线为 `a1fdd9c`，分支 `2-14-7-1`，保留上一轮未提交的 50 Hz、mini-batches 及文档修改。
用户要求优化重复雷达包编码，并让特权 Critic 复用 Actor 感知链路，统一雷达射线数。

## 实现

- [空间编码器](../../../isaac-training/training/scripts/actor_lidar_attention.py) 分离空间 Token 提取与状态 Query 融合。
- [PPO](../../../isaac-training/training/scripts/ppo.py) 在线循环 Actor 仅对新包融合，空间 Token 按包缓存；
  回放按 [包分组](../../../isaac-training/training/scripts/lidar_packets.py) 去重，当前 mini-batch 重建计算图。
- 默认 Critic 共享 1152 射线和空间主干，64 维池化特征 + 8 维真值状态 + 64 维动态描述编码，
  经 MLP 256/256 与线性层输出价值。Actor 和 Critic 损失共同训练空间主干，优化器无参数重复。
- 特权信息仍仅进入 Critic 前向路径；奖励/判碰保留旧 144 射线路径。前馈对照也共享主干，
  但其打散 PPO 批次不做时序包去重。
- TorchRL `.data` 同步可能不改变参数版本号，用同步修订计数防止权重更新后的缓存过期。
  局部回合 reset、检查点重载、模式切换也清理缓存。
- Critic bootstrap 按默认 256 帧分块去重估值，不改变在线记忆；新增 Critic 签名拒绝误载旧模型。

## 验证和证据

完整 CPU 回归 142 通过、1 CUDA 跳过。新增 15 项涵盖与逐步编码的输出/参数梯度一致、
局部 reset、尾部 padding、跨 rollout、权重同步、Actor 真值隔离、检查点及 bootstrap。
受控 50 Hz/10 Hz 测试中 4 环境×20 步，编码样本从 80 降至 16；不是 GPU 吞吐测量。
详细命令及原始 pytest 摘要见 [V-005](../VALIDATION.md)。

## 下一步

在 Ubuntu 目标机做 smoke/trial，确认新 Critic 签名与 50 Hz；逐级增加并行数并测量
rollout FPS、更新耗时及显存。缓存优化保持数值语义，共享 Critic 属于结构改变，
需用 `algo.critic.lidar_source=legacy` 做对照验证效果。
未提交/推送，未重打包本地 dist ZIP，未运行真实 GPU/ROS 或导航效果训练。
