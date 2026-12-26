"""Real recurrent PPO/collector tests, runnable without Isaac/CUDA."""
import copy

import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from tensordict import TensorDict
from torchrl.collectors import SyncDataCollector
from torchrl.data import CompositeSpec, DiscreteTensorSpec, UnboundedContinuousTensorSpec
from torchrl.envs import EnvBase
from torchrl.envs.utils import ExplorationType, set_exploration_type

from test_actor_lidar_attention import SCRIPTS, config, observation_spec, policy
from ppo import PPO
from actor_lidar import ActorLidarStream
from sru_memory import LSTMCell, SRULSTMCell, recurrent_gae, sequence_minibatches


def recurrent_spec(batch=4):
    spec = observation_spec(batch)
    spec["agents", "observation", "actor_scan_id"] = UnboundedContinuousTensorSpec((batch, 1), dtype=torch.long)
    spec["agents", "observation", "actor_is_init"] = DiscreteTensorSpec(2, (batch, 1), dtype=torch.bool)
    return spec


def recurrent_policy(mode="lidar_sru"):
    cfg, sensor = config(mode)
    cfg.actor.recurrent.hidden_size = 32
    cfg.actor.recurrent.sequence_length = 4
    return PPO(cfg, recurrent_spec(), UnboundedContinuousTensorSpec((1, 3)), "cpu", actor_sensor_cfg=sensor)


class PacketEnv(EnvBase):
    """Different episode lengths, delayed first packet, repeated reads, timeouts."""
    def __init__(self):
        super().__init__(device="cpu", batch_size=[4])
        self.observation_spec = recurrent_spec()
        self.action_spec = CompositeSpec({"agents": CompositeSpec({
            "action": UnboundedContinuousTensorSpec((1, 3))})}).expand(4)
        self.reward_spec = CompositeSpec({"agents": CompositeSpec({
            "reward": UnboundedContinuousTensorSpec((1,))})}).expand(4)
        self.steps = torch.zeros(4, dtype=torch.long)
        self.episode = torch.zeros(4, dtype=torch.long)
        self.limits = torch.tensor([7, 11, 13, 17])

    def _set_seed(self, seed):
        return seed

    def _observation(self):
        td = self.observation_spec.zero()
        obs = td["agents", "observation"]
        obs["direction"][..., 0] = 1
        packet = (self.steps + 1) // 3
        ready = packet > 0
        obs["actor_scan_id"] = packet[:, None]
        obs["actor_is_init"] = (self.steps == 0)[:, None]
        obs["actor_scan_ready"] = ready[:, None].float()
        obs["actor_scan_age"] = ((self.steps + 1) % 3)[:, None].float() * .016 * ready[:, None]
        distance = .1 + .05 * packet.float() + .02 * self.episode
        obs["actor_lidar"][:, 0] = torch.where(ready, distance, torch.ones_like(distance))[:, None, None]
        obs["actor_lidar"][:, 1] = ready[:, None, None]
        obs["actor_state"][:, 0] = distance * ready
        obs["state"][:, 0] = self.steps.float()
        return td

    def _reset(self, tensordict=None):
        mask = torch.ones(4, dtype=torch.bool) if tensordict is None else tensordict.get(
            "_reset", torch.ones(4, 1, dtype=torch.bool)).reshape(4)
        self.steps[mask] = 0
        self.episode[mask] += 1
        return self._observation()

    def _step(self, tensordict):
        self.steps += 1
        td = self._observation()
        td["agents", "reward"] = self.steps[:, None].float() * .03 - tensordict["agents", "action"].square().sum(-1) * .1
        td["done"] = (self.steps >= self.limits)[:, None]
        td["terminated"] = td["done"] & torch.tensor([True, False, True, False])[:, None]
        return td


def collect(model, frames=9):
    collector = SyncDataCollector(PacketEnv(), model, frames_per_batch=4 * frames,
                                  total_frames=-1, device="cpu", return_same_td=True)
    return collector, iter(collector)


def assert_replay(model, sequence):
    before = tuple(x.clone() for x in model._runtime_memory)
    with torch.no_grad():
        features = model.replay_actor(sequence)
        replay = sequence.reshape(-1).clone()
        replay["_actor_feature"] = features.reshape(-1, 256)
        dist = model.actor.get_dist(replay)
        torch.testing.assert_close(replay["alpha"], sequence["alpha"].reshape_as(replay["alpha"]), atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(replay["beta"], sequence["beta"].reshape_as(replay["beta"]), atol=1e-6, rtol=1e-6)
        logprob = dist.log_prob(replay["agents", "action_normalized"])
        torch.testing.assert_close(logprob, sequence["sample_log_prob"].reshape_as(logprob), atol=2e-6, rtol=2e-6)
    for old, new in zip(before, model._runtime_memory):
        torch.testing.assert_close(old, new, atol=0, rtol=0)


def test_cell_matches_reference_and_reset_before_hold():
    torch.manual_seed(17)
    cell = SRULSTMCell(5, 8)
    x, h, c = torch.randn(3, 5), torch.randn(3, 8), torch.randn(3, 8)
    gates = torch.nn.functional.linear(torch.cat((x, h), -1), cell.linear_all.weight, cell.linear_all.bias)
    i, f, o, g = gates.chunk(4, -1)
    keep = f.sigmoid() ** 2 + 2 * i.sigmoid() * f.sigmoid() * (1 - f.sigmoid())
    expected_c = keep * c + (1 - keep) * torch.tanh(cell.transform_gate(x) * g)
    new_h, new_c = cell(x, h, c)
    torch.testing.assert_close(new_c, expected_c)
    torch.testing.assert_close(new_h, o.sigmoid() * expected_c.tanh())
    h2, c2 = cell.masked_step(x, h, c, torch.tensor([[True], [False], [False]]),
                            torch.tensor([[False], [False], [True]]))
    assert not h2[0].any() and not c2[0].any()
    torch.testing.assert_close(h2[1], h[1])
    torch.testing.assert_close(c2[1], c[1])
    torch.testing.assert_close(h2[2], new_h[2])
    assert (keep >= 0).all() and (keep <= 1).all()


def test_timeout_bootstraps_without_cross_episode_advantage():
    reward = torch.tensor([[[1.], [2.], [100.]]])
    done = torch.tensor([[[False], [True], [True]]])
    terminated = torch.tensor([[[False], [False], [True]]])
    value = torch.zeros_like(reward)
    nxt = torch.tensor([[[5.], [10.], [999.]]])
    adv, ret = recurrent_gae(reward, terminated, done, value, nxt, gamma=.9, lam=.8)
    torch.testing.assert_close(adv, torch.tensor([[[5.5 + .72 * 11], [11.], [100.]]]))
    torch.testing.assert_close(ret, adv)


def test_sequence_batches_preserve_order_and_cover_tails_once():
    data = TensorDict({"index": torch.arange(18).reshape(2, 9)}, [2, 9])
    batches = list(sequence_minibatches(data, 4, 2))
    seen = torch.cat([b["index"][b["sequence_valid"]] for b in batches]).sort().values
    torch.testing.assert_close(seen, torch.arange(18))
    assert any((~b["sequence_valid"]).any() for b in batches)
    for batch in batches:
        for row in batch:
            index = row["index"][row["sequence_valid"]]
            assert (index.diff() == 1).all()
            assert (index // 9 == index[0] // 9).all()


@pytest.mark.parametrize("mode", ["lidar_sru", "lidar_lstm"])
def test_collector_online_replay_partial_reset_and_rollout_boundary(mode):
    model = recurrent_policy(mode)
    collector, iterator = collect(model)
    try:
        first = next(iterator).clone()
        assert first.batch_size == torch.Size([4, 9])
        assert "_actor_feature" not in first.keys()
        assert {"rnn_h", "rnn_c", "rnn_reset", "rnn_update"} <= set(first.keys())
        assert_replay(model, first)
        runtime = tuple(t.clone() for t in collector.policy._runtime_memory)
        second = next(iterator).clone()
        torch.testing.assert_close(second["rnn_h"][:, 0], runtime[0], atol=0, rtol=0)
        torch.testing.assert_close(second["rnn_c"][:, 0], runtime[1], atol=0, rtol=0)
        assert_replay(model, second)
        for chunk in sequence_minibatches(second, 4, 2):
            assert_replay(model, chunk)
        both = torch.cat((first, second), 1)
        reset = both["rnn_reset"].squeeze(-1)
        torch.testing.assert_close(reset[:, 1:], both["next", "done"][:, :-1, 0])
        assert reset.sum() > 4  # Real partial episode resets occurred.
        assert not both["rnn_update"][reset].any()  # Delay warmup cannot write.
        ready = both["agents", "observation", "actor_scan_ready"].bool()
        packet = both["agents", "observation", "actor_scan_id"]
        expected = ready[:, 1:] & (packet[:, 1:] != packet[:, :-1])
        torch.testing.assert_close(both["rnn_update"][:, 1:], expected)
        # Timeout's next observation must be terminal, not next episode reset.
        timeout = both["next", "done"][..., 0] & ~both["next", "terminated"][..., 0]
        assert timeout.any()
        assert (both["next", "agents", "observation", "state"][timeout][:, 0] > 0).all()
    finally:
        collector.shutdown()


@pytest.mark.parametrize("mode", ["lidar_sru", "lidar_lstm"])
def test_real_recurrent_ppo_update_masks_padding_and_does_not_advance_runtime(mode):
    model = recurrent_policy(mode)
    collector, iterator = collect(model)
    try:
        rollout = next(iterator).clone()
        runtime = tuple(x.clone() for x in model._runtime_memory)
        memory_before = model.actor_memory.linear_all.weight.detach().clone()
        encoder_before = next(model.actor_feature_extractor.parameters()).detach().clone()
        seen = []
        update = model._update
        def checked_update(samples, **kwargs):
            assert samples["sequence_valid"].all()
            seen.append(samples.numel())
            return update(samples, **kwargs)
        model._update = checked_update
        stats = model.train(rollout)
        assert sum(seen) == rollout.numel() * model.cfg.training_epoch_num
        assert all(torch.isfinite(torch.tensor(v)) for v in stats.values())
        assert not torch.equal(memory_before, model.actor_memory.linear_all.weight)
        assert not torch.equal(encoder_before, next(model.actor_feature_extractor.parameters()))
        for old, new in zip(runtime, model._runtime_memory):
            torch.testing.assert_close(old, new, atol=0, rtol=0)
        collector.update_policy_weights_()
        following = next(iterator).clone()
        torch.testing.assert_close(following["rnn_h"][:, 0], runtime[0], atol=0, rtol=0)
        assert_replay(model, following)
    finally:
        collector.shutdown()


@pytest.mark.parametrize("mode", ["lidar_sru", "lidar_lstm"])
def test_replay_backpropagates_through_history_but_stops_at_reset(mode):
    model = recurrent_policy(mode)
    collector, iterator = collect(model, frames=7)
    try:
        data = next(iterator).clone()
        scan = data["agents", "observation", "actor_lidar"].detach().requires_grad_()
        data["agents", "observation", "actor_lidar"] = scan
        features = model.replay_actor(data)
        features[:, -1].square().sum().backward()
        assert scan.grad[:, 2].abs().sum() > 0  # Earlier delivered packet affects last action.
        assert scan.grad[:, 3].abs().sum() == 0  # Repeated read cannot alter memory.
        model.zero_grad(set_to_none=True)
        scan.grad.zero_()
        data["rnn_reset"][:, 5] = True
        model.replay_actor(data)[:, -1].square().sum().backward()
        assert scan.grad[:, :5].abs().sum() == 0
        assert scan.grad[:, 5].abs().sum() > 0
    finally:
        collector.shutdown()


@pytest.mark.parametrize("mode", ["lidar_sru", "lidar_lstm"])
def test_repeated_packet_holds_memory_and_actor_ignores_privileged_truth(mode):
    model = recurrent_policy(mode)
    env = PacketEnv()
    env.steps.fill_(5)
    raw = env._observation()
    with torch.no_grad(), set_exploration_type(ExplorationType.MEAN):
        first = model(raw.clone())
        before = tuple(x.clone() for x in model._runtime_memory)
        modified = raw.clone()
        for key in ("lidar", "state", "dynamic_obstacle"):
            modified["agents", "observation", key].fill_(12.)
        second = model(modified)
        assert not second["rnn_update"].any()
        for old, new in zip(before, model._runtime_memory):
            torch.testing.assert_close(old, new, atol=0, rtol=0)
        torch.testing.assert_close(first["alpha"], second["alpha"], atol=0, rtol=0)
        assert not torch.equal(first["state_value"], second["state_value"])
        for key in ("lidar", "state", "dynamic_obstacle"):
            modified.del_(("agents", "observation", key))
        torch.testing.assert_close(model.act(modified)["alpha"], first["alpha"], atol=0, rtol=0)
        model.reset_memory(torch.tensor([True, False, False, False]))
        assert not model._runtime_memory[0][0].any()
        torch.testing.assert_close(model._runtime_memory[0][1:], before[0][1:], atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA collector")
def test_cuda_collector_preserves_checkpoint_buffers():
    device = torch.device("cuda:0")
    cfg, sensor = config("lidar_sru")
    model = PPO(cfg, recurrent_spec().to(device),
                UnboundedContinuousTensorSpec((1, 3), device=device), device,
                step_dt=1 / 62, actor_sensor_cfg=sensor)
    keys = set(model.state_dict())
    assert "_actor_observation_signature" in keys
    assert all(buf.device == device for buf in model.buffers())
    collector = SyncDataCollector(PacketEnv(), model, frames_per_batch=16, total_frames=16,
                                    env_device="cpu", policy_device=device, storing_device="cpu")
    try:
        state = copy.deepcopy(model.state_dict())
        assert set(state) == keys
        model.load_state_dict(state)
    finally:
        collector.shutdown()

    
@pytest.mark.parametrize("mode", ["lidar_sru", "lidar_lstm"])
def test_checkpoint_runtime_isolation_and_eval_collector_reset(mode):
    model = recurrent_policy(mode)
    collector, iterator = collect(model)
    try:
        next(iterator)
        runtime = tuple(x.clone() for x in model._runtime_memory)
        state = copy.deepcopy(model.state_dict())
        assert not any("runtime" in key or "rnn_h" in key for key in state)
        replica = copy.deepcopy(model)
        replica.reset_memory()
        TensorDict.from_module(model).to_module(replica)
        assert replica._runtime_memory is None
        model.load_state_dict(state)
        assert model._runtime_memory is None
        attention, _ = policy()
        with pytest.raises(ValueError, match="signature mismatch"):
            model.load_state_dict(attention.state_dict(), strict=False)
        # Evaluation resets the same env; collector must refresh its shuttle.
        collector.env.reset()
        collector.reset()
        collector.policy.reset_memory()
        after = next(iterator).clone()
        assert after["rnn_reset"][:, 0].all()
        assert not after["rnn_h"][:, 0].any()
        assert not after["rnn_update"][:, 0].any()
        assert runtime[0].abs().sum() > 0
        assert_replay(model, after)
    finally:
        collector.shutdown()


def test_hydra_stage3_profile_keeps_sensor_reward_and_critic_settings():
    with initialize_config_dir(config_dir=str(SCRIPTS.parent / "cfg"), version_base=None):
        new = compose(config_name="train_actor_sru")
        baseline = compose(config_name="train_actor_lidar")
    assert new.algo.actor.observation_mode == "lidar_sru"
    assert new.algo.actor.recurrent.sequence_length == 128
    assert new.algo.training_frame_num == 256
    assert not new.wall_teacher.enabled
    assert not new.algo.feature_extractor.auxiliary.enabled
    assert not new.algo.feature_extractor.behavior_cloning.enabled
    assert new.sensor == baseline.sensor and new.reward == baseline.reward
    assert new.algo.critic.lidar_source == "privileged_clean" and not new.algo.critic.use_actor_memory
    assert baseline.algo.critic.lidar_source == "actor_shared" and not baseline.algo.critic.use_actor_memory


def test_ordinary_lstm_matches_torch_lstm_cell():
    cell = LSTMCell(5, 8)
    reference = torch.nn.LSTMCell(5, 8)
    # Our packed order is i,f,o,g; PyTorch's is i,f,g,o. Combine its two biases.
    order = torch.cat((torch.arange(16), torch.arange(24, 32), torch.arange(16, 24)))
    with torch.no_grad():
        reference.weight_ih.copy_(cell.linear_all.weight[order, :5])
        reference.weight_hh.copy_(cell.linear_all.weight[order, 5:])
        reference.bias_ih.copy_(cell.linear_all.bias[order])
        reference.bias_hh.zero_()
    x, h, c = torch.randn(3, 5), torch.randn(3, 8), torch.randn(3, 8)
    actual, expected = cell(x, h, c), reference(x, (h, c))
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b)


def test_lstm_sru_config_parity_and_cross_checkpoint_rejection():
    with initialize_config_dir(config_dir=str(SCRIPTS.parent / "cfg"), version_base=None):
        sru = compose(config_name="train_actor_sru")
        lstm = compose(config_name="train_actor_lstm")
    lstm.algo.actor.observation_mode = sru.algo.actor.observation_mode
    lstm.wandb.name = sru.wandb.name
    assert lstm == sru  # Deliberate differences are only cell type and run name.
    sru_model, lstm_model = recurrent_policy(), recurrent_policy("lidar_lstm")
    assert sru_model._actor_observation_signature[0] == 3
    assert lstm_model._actor_observation_signature[0] == 4
    for target, source in ((lstm_model, sru_model), (sru_model, lstm_model)):
        with pytest.raises(ValueError, match="signature mismatch"):
            target.load_state_dict(source.state_dict(), strict=False)


def test_augmented_sensor_packets_replay_without_resampling_noise():
    model = recurrent_policy()
    sensor = OmegaConf.to_container(OmegaConf.load(SCRIPTS.parent / "cfg" / "drone.yaml").sensor.actor_lidar)
    sensor.update(horizontal_bins=8, vertical_bins=4, burst_drop_prob=.2, repeat_prob=.1)
    stream = ActorLidarStream(sensor, 4, "cpu")
    stream.set_training(True)
    base = PacketEnv()._observation()
    frames = []
    for step in range(36):
        now = step * .016
        init = torch.zeros(4, 1, dtype=torch.bool)
        if step == 0:
            init.fill_(True)
        elif step == 18:
            stream.reset(torch.tensor([0]))
            init[0] = True
        ids = stream.due(now)
        stream.capture(ids, torch.full((len(ids), 32), 5. + step * .01),
                       torch.zeros(len(ids), 14), now, True)
        td = base.clone()
        td["agents", "observation"].update(stream.observation(now))
        td["agents", "observation", "actor_is_init"] = init
        with torch.no_grad(), set_exploration_type(ExplorationType.RANDOM):
            frame = model(td)
        for key in list(frame.keys()):
            if key.startswith("_"):
                frame.del_(key)
        frames.append(frame)
    data = torch.stack(frames, 1).to_tensordict()
    saved_noise_state = stream.generator.get_state().clone()
    assert data["rnn_update"].any()
    assert (data["agents", "observation", "actor_state"][..., 3:9].abs() > 0).any()
    assert_replay(model, data)
    for chunk in sequence_minibatches(data, 11, 2):
        assert_replay(model, chunk)
    assert torch.equal(saved_noise_state, stream.generator.get_state())
