"""Shared perception preserves PPO replay, gradients, resets and privilege boundaries."""
import copy

import pytest
import torch
from tensordict import TensorDict
from torchrl.data import UnboundedContinuousTensorSpec
from torchrl.envs.utils import ExplorationType, set_exploration_type

from test_actor_lidar_attention import config
from test_actor_sru import recurrent_spec, collect
from ppo import PPO
from smoke_actor import run_smoke_checks
from sru_memory import sequence_minibatches


def shared_policy(mode="lidar_sru", shared=True):
    cfg, sensor = config(mode)
    cfg.critic.lidar_source = "actor_shared" if shared else "legacy"
    cfg.critic.bootstrap_batch_size = 3
    cfg.actor.recurrent.hidden_size = 32
    cfg.actor.recurrent.sequence_length = 4
    return PPO(cfg, recurrent_spec(), UnboundedContinuousTensorSpec((1, 3)), "cpu",
               actor_sensor_cfg=sensor, step_dt=.02)


def packet_frame(step):
    """Four environments, 50 Hz control / 10 Hz packets, no random augmentation."""
    td = recurrent_spec().zero()
    obs = td["agents", "observation"]
    obs["direction"][..., 0] = 1
    obs["actor_scan_id"].fill_(step // 5 + 1)
    obs["actor_scan_ready"].fill_(1)
    obs["actor_is_init"].fill_(step == 0)
    obs["actor_scan_age"].fill_(.1 + (step % 5) * .02)
    obs["actor_lidar"][:, 0].fill_(.2 + .05 * (step // 5))
    obs["actor_lidar"][:, 1].fill_(1)
    return td


def dense_replay(model, sequence):
    """Reference: encode every control frame, retaining the original packet gate."""
    flat = sequence.reshape(-1)
    obs = flat["agents", "observation"]
    encoder = model.actor_feature_extractor.module
    tokens = encoder.encode_scan(obs["actor_lidar"])
    x = encoder.fuse_tokens(tokens, obs["actor_state"], obs["actor_scan_age"], obs["actor_scan_ready"])
    x = x.reshape(*sequence.batch_size, -1)
    if model.shared_lidar:
        sequence["_shared_lidar_feature"] = tokens.mean(-2).reshape(*sequence.batch_size, -1)
    h, c = sequence["rnn_h"][:, 0].detach(), sequence["rnn_c"][:, 0].detach()
    valid = sequence["sequence_valid"]
    features = []
    for t in range(sequence.shape[1]):
        h, c = model.actor_memory.masked_step(x[:, t], h, c,
            sequence["rnn_reset"][:, t] & valid[:, t, None],
            sequence["rnn_update"][:, t] & valid[:, t, None])
        features.append(model._memory_features(h, sequence[:, t]["agents", "observation"]))
    return torch.stack(features, 1)


@pytest.mark.parametrize("mode", ["lidar_sru", "lidar_lstm"])
@pytest.mark.parametrize("shared", [False, True])
def test_online_encoding_count_and_actions_match_dense_reference(mode, shared):
    model = shared_policy(mode, shared)
    reference = copy.deepcopy(model)
    encoded = []
    hook = model.actor_feature_extractor.module.cnn.register_forward_pre_hook(
        lambda module, args: encoded.append(args[0].shape[0]))
    h = torch.zeros(4, 32)
    c = h.clone()
    with torch.no_grad(), set_exploration_type(ExplorationType.MEAN):
        for step in range(20):
            frame = packet_frame(step)
            actual = model(frame.clone())
            reference.actor_feature_extractor(frame)
            reset = frame["agents", "observation", "actor_is_init"]
            update = torch.full((4, 1), step % 5 == 0)
            h, c = reference.actor_memory.masked_step(frame["_actor_embedding"], h, c, reset, update)
            frame["_actor_feature"] = reference._memory_features(h, frame["agents", "observation"])
            reference.actor(frame)
            reference._critic_features(frame)
            reference.critic(frame)
            for key in ("alpha", "beta", "state_value"):
                torch.testing.assert_close(actual[key], frame[key], atol=2e-6, rtol=2e-6)
    hook.remove()
    assert sum(encoded) == 4 * 4  # 16 encodings instead of 4 envs * 20 steps = 80.


@pytest.mark.parametrize("mode", ["lidar_sru", "lidar_lstm", "lidar_attention"])
def test_shared_real_collector_training_and_checkpoint(mode):
    model = shared_policy(mode)
    collector, _ = collect(model)
    try:
        result = run_smoke_checks(model, collector, batches=2)
        assert result["status"] == "passed"
        assert result["actor_only_checkpoint_round_trip"]
        assert model._shared_encoder_revision > 0
    finally:
        collector.shutdown()


@pytest.mark.parametrize("mode", ["lidar_sru", "lidar_lstm"])
@pytest.mark.parametrize("shared", [False, True])
def test_sparse_replay_matches_dense_outputs_and_parameter_gradients(mode, shared):
    model = shared_policy(mode, shared)
    collector, iterator = collect(model, frames=9)
    try:
        rollout = next(iterator).clone()
    finally:
        collector.shutdown()
    reference = copy.deepcopy(model)
    # Include tails, per-environment resets and starts halfway through a packet.
    for sequence in sequence_minibatches(rollout, 4, 2):
        model.zero_grad(set_to_none=True)
        reference.zero_grad(set_to_none=True)
        expected_data = sequence.clone()
        actual = model.replay_actor(sequence)
        expected = dense_replay(reference, expected_data)
        valid = sequence["sequence_valid"]
        torch.testing.assert_close(actual[valid], expected[valid], atol=2e-6, rtol=2e-6)
        losses = []
        for current, data, features in ((model, sequence, actual), (reference, expected_data, expected)):
            sample = data[valid]
            current._critic_features(sample, shared_precomputed=shared)
            value = current.critic(sample)["state_value"]
            losses.append(features[valid].square().mean() + value.square().mean())
        for loss in losses:
            loss.backward()
        for (name, p), (other_name, q) in zip(model.named_parameters(), reference.named_parameters()):
            assert name == other_name
            if p.grad is None and q.grad is None:
                continue
            pg = torch.zeros_like(p) if p.grad is None else p.grad
            qg = torch.zeros_like(q) if q.grad is None else q.grad
            torch.testing.assert_close(pg, qg, atol=3e-6, rtol=3e-5, msg=name)


def test_privileged_inputs_do_not_reach_actor_and_critic_uses_shared_scan():
    model = shared_policy()
    td = packet_frame(0)
    with torch.no_grad(), set_exploration_type(ExplorationType.MEAN):
        first = model(td.clone())
        changed = td.clone()
        changed["agents", "observation", "lidar"].fill_(99)
        same = model(changed)
        torch.testing.assert_close(first["state_value"], same["state_value"], atol=0, rtol=0)
        changed = td.clone()
        changed["agents", "observation", "dynamic_obstacle"].normal_()
        changed["agents", "observation", "state"].normal_()
        second = model(changed)
        torch.testing.assert_close(first["alpha"], second["alpha"], atol=0, rtol=0)
        assert not torch.equal(first["state_value"], second["state_value"])
        changed = td.clone()
        changed["agents", "observation", "actor_lidar"][:, 0].fill_(.9)
        third = model(changed)
        assert not torch.equal(first["state_value"], third["state_value"])
        for key in ("lidar", "state", "dynamic_obstacle"):
            td.del_(("agents", "observation", key))
        torch.testing.assert_close(model.act(td)["alpha"], first["alpha"], atol=2e-6, rtol=2e-6)

    model.zero_grad(set_to_none=True)
    td = packet_frame(0)
    model._critic_features(td)
    model.critic(td)["state_value"].square().sum().backward()
    encoder = model.actor_feature_extractor.module
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in encoder.cnn.parameters())
    assert all(p.grad is None for p in encoder.query.parameters())
    assert all(p.grad is None for p in model.actor_memory.parameters())
    ids = [id(p) for opt in (model.actor_optim, model.feature_extractor_optim, model.critic_optim)
           for group in opt.param_groups for p in group["params"]]
    assert len(ids) == len(set(ids))
    assert set(ids) == {id(p) for p in model.parameters() if p.requires_grad}
    assert not any(isinstance(m, torch.nn.Conv2d) for m in model.feature_extractor.modules())


def test_cache_invalidates_on_partial_reset_weight_sync_and_reload():
    model = shared_policy()
    encoded = []
    hook = model.actor_feature_extractor.module.cnn.register_forward_pre_hook(
        lambda module, args: encoded.append(args[0].shape[0]))
    with torch.no_grad():
        model(packet_frame(0))
        model(packet_frame(1))
        assert sum(encoded) == 4
        td = packet_frame(2)
        td["agents", "observation", "actor_is_init"][1] = True
        td["agents", "observation", "actor_lidar"][1, 0].fill_(.7)
        model(td)
        assert sum(encoded) == 5
        reference = copy.deepcopy(model)
        with torch.no_grad():
            reference.actor_feature_extractor.module.cnn[0].conv.weight.add_(.2)
            reference._shared_encoder_revision.add_(1)
        # Same .data update path as TorchRL collector weight synchronization.
        TensorDict.from_module(model).data.update_(TensorDict.from_module(reference).data)
        td["agents", "observation", "actor_is_init"].zero_()
        actual = model(td.clone())
        assert sum(encoded) == 9
        reference._critic_features(td)
        torch.testing.assert_close(actual["state_value"], reference.critic(td)["state_value"])
        model.load_state_dict(copy.deepcopy(model.state_dict()))
        assert model._spatial_cache is None
        assert model._runtime_memory is None
    hook.remove()


def test_bootstrap_is_chunked_exact_and_does_not_mutate_online_state():
    model = shared_policy()
    collector, iterator = collect(model, frames=9)
    try:
        rollout = next(iterator).clone()
        memory = tuple(x.clone() for x in model._runtime_memory)
        cache = tuple(x.clone() if isinstance(x, torch.Tensor) else x for x in model._spatial_cache)
        encoded = []
        hook = model.actor_feature_extractor.module.cnn.register_forward_pre_hook(
            lambda module, args: encoded.append(args[0].shape[0]))
        actual = model._next_values(rollout)
        hook.remove()
        assert max(encoded) <= model.bootstrap_batch_size
        assert sum(encoded) < rollout.numel()
        with torch.no_grad():
            flat = rollout["next"].reshape(-1).clone()
            model._critic_features(flat)
            expected = model.critic(flat)["state_value"].reshape_as(actual)
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)
        for old, new in zip(memory, model._runtime_memory):
            torch.testing.assert_close(old, new, atol=0, rtol=0)
        for old, new in zip(cache[:4], model._spatial_cache[:4]):
            torch.testing.assert_close(old, new, atol=0, rtol=0)
    finally:
        collector.shutdown()


def test_critic_checkpoint_contract_rejects_old_branch_in_both_directions():
    shared, old = shared_policy(), shared_policy(shared=False)
    for target, source in ((shared, old), (old, shared)):
        with pytest.raises(ValueError, match="Critic LiDAR signature mismatch"):
            target.load_state_dict(source.state_dict(), strict=False)
