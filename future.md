1、加transformer


建议分两阶段实施，不要同时修改。先验证“对象间注意力”，再验证“时间历史”。两阶段都应保持奖励、MH horizon、课程、训练步数和 shield 设置不变。

**阶段一：Obstacle Transformer**

目标：只替换 [ppo.py](/Users/yoloflps/Downloads/study/navrl2/isaac-training/training/scripts/ppo.py:29) 的动态障碍物 MLP，输出仍保持 64 维，其余网络不动。

建议结构：

```text
[B, 1, 5, 10]
    ↓ squeeze
[B, 5, 10]
    ↓ Linear(10, 32)
5 obstacle tokens + 1 CLS token
    ↓ 2-layer Transformer Encoder
CLS output
    ↓ Linear(32, 64) + LayerNorm
[B, 64]
```

初始参数建议：

```yaml
dynamic_encoder:
  type: obstacle_transformer
  d_model: 32
  num_heads: 4
  num_layers: 2
  ffn_dim: 64
  dropout: 0.0
```

`d_model=32` 的参数量与当前 `50→128→64` MLP 比较接近，更适合公平对比。确认有效后再尝试 `d_model=64`。

实现要点：

- 不加普通位置编码，使输出对障碍物排列尽量保持不变。
- 用全零描述符判断无效障碍物，并传入 `src_key_padding_mask`。
- 加一个永不被 mask 的 CLS token，防止没有动态障碍物时所有 token 被 mask 导致 NaN。
- 保持 `_dynamic_obstacle_feature` 为 64 维，Actor、Critic、MH predictor 无需修改。
- 增加 `mlp/obstacle_transformer` 配置开关，不要直接删除原 MLP。
- 测试输出尺寸、全零输入、障碍物顺序打乱、反向梯度及 NaN。

当前障碍物按距离选择，见 [env.py](/Users/yoloflps/Downloads/study/navrl2/isaac-training/training/scripts/env.py:1728)。Transformer 的价值主要是建模多障碍物之间的相互影响，而不是时间历史。

**阶段一实验**

先跑三组：

| 配置 | 用途 |
|---|---|
| MLP | 当前基线 |
| Transformer-32 | 参数量接近的主实验 |
| Transformer-64 | 仅在 Transformer-32 有潜力时运行 |

筛选阶段使用 3 个训练种子，最终结果至少 5 个。评估时所有模型使用相同的 1,000 组起终点、障碍物种子和 shield 设置。

主要看：

- Dynamic、Mixed 环境的 success/collision/timeout；
- 无 shield 原始策略性能；
- shield 介入率和平均修正量；
- 最小 TTC、最小净空、平均速度和路径时间；
- 达到固定成功率所需训练帧数；
- 推理延迟、参数量和不同 seed 的方差。

**阶段一决策**

| 结果 | 判断与调整 |
|---|---|
| 成功率提高至少约 3 个百分点，碰撞率下降 | 保留 Transformer，进入阶段二 |
| 碰撞下降但 timeout 上升 | 策略过于保守；先加入 navigation-state/goal-conditioned query，不要先改奖励 |
| 训练不稳定或出现 NaN | 检查全 mask；使用 pre-LN、`dropout=0`，学习率从 `5e-4` 降至 `2e-4` |
| 注意力几乎平均且性能不变 | 模型没有利用障碍物交互；尝试 goal-conditioned CLS 或加入 TTC/closing-speed 特征 |
| 只在有 shield 时提高 | 改进可能来自 shield，必须检查原始动作和介入率 |
| Transformer-32 与 MLP相当，64 更差 | 当前任务不需要更大容量，停止扩大模型 |
| 所有版本都无提升 | 保留 MLP，说明 5 个描述符的 MLP 已足够，不必为了 Transformer 强行替换 |

**阶段二：Temporal Transformer**

阶段二不要立即完全删除共享 MLP。更稳妥的是先做残差式时间分支：

```text
每帧特征 e_t = [LiDAR-128, obstacle-64, state-8]
                         ↓
                  Linear(200, 128)
                         ↓
             Causal Temporal Transformer
                         ↓
                  Linear(128, 256)
                         ↓
z_t = MLP(e_t) + α · temporal_feature
```

令可学习门控 `α` 初始为 0，这样训练开始时等价于原策略，随后逐渐学习使用历史。证明有效后，再消融“完全用 Transformer 替代 MLP”。

初始配置：

```yaml
temporal_encoder:
  enabled: true
  history_length: 16
  d_model: 128
  num_heads: 4
  num_layers: 2
  ffn_dim: 256
  dropout: 0.0
```

`16 × 0.016=0.256 s`，先验证短期历史是否有用。之后依次测试：

- `K=32`：约 `0.512 s`；
- `K=32, stride=2`：覆盖约 `1.0 s`；
- `K=32, stride=4`：覆盖约 `2.0 s`。

不建议直接输入连续 125 个 token，训练和部署成本都偏高。

**训练管线**

当前 [make_batch](/Users/yoloflps/Downloads/study/navrl2/isaac-training/training/scripts/utils.py:151) 会展平并随机打乱所有时刻，必须修改：

- minibatch 单位从单帧改为连续 sequence chunk；
- sequence 不能跨 episode reset；
- 使用 causal attention mask；
- 每个环境维护历史 ring buffer，done 时清空；
- PPO 的旧 log-prob、action、value 必须与对应历史窗口对齐；
- GAE 仍沿原始时间轴计算，不需要更改；
- 推理时只保留每个环境最近 `K` 个 token，最好使用缓存。

第一版建议让 MH predictor 继续使用单帧共享特征，Temporal Transformer 只供 Actor/Critic 使用。这样可以先单独验证历史信息，避免同时重写刚完成的跨-rollout MH 缓冲。若时序分支有效，再让 MH 使用 temporal feature，并扩展缓冲区保存源时刻的历史上下文。

**阶段二决策**

| 结果 | 判断与调整 |
|---|---|
| 噪声、延迟和 dropout 下明显提升 | 历史信息确实改善部分可观测问题，可继续 |
| 干净环境提升，噪声环境下降 | 可能过拟合时间模式；加强延迟、噪声和速度随机化 |
| 训练 success 高但评估低 | 时序过拟合；减小模型、缩短历史或加入 history dropout |
| KL 波动、entropy 快速坍缩 | Transformer 学习率降至 `1e-4~2e-4`，保留门控残差和 pre-LN |
| `K=16/32` 无差异 | 历史不是瓶颈，或动态描述符中的速度已经足够 |
| 长历史有效但速度太慢 | 使用稀疏采样或 KV cache，而不是继续增加 dense token |
| Transformer 与同参数 GRU 相当 | 优先选 GRU；项目中不应为了名称保留更复杂模型 |

最终做一个 `2×2` 消融最清楚：

| Object Encoder | Temporal Encoder |
|---|---|
| MLP | 无 |
| Transformer | 无 |
| MLP | Causal Transformer |
| Transformer | Causal Transformer |

这样能回答对象注意力和时间历史是否各自有效，以及两者是否存在互补作用。