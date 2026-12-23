import copy
from pathlib import Path
import sys

import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from tensordict import TensorDict
from torchrl.data import CompositeSpec, UnboundedContinuousTensorSpec
from torchrl.envs.utils import ExplorationType, set_exploration_type

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
from actor_lidar_attention import AngularConv, LidarAttentionEncoder
from ppo import PPO

torch.set_num_threads(1)


def config(mode="lidar_attention"):
    cfg = OmegaConf.load(SCRIPTS.parent / "cfg" / "ppo.yaml").algo
    cfg.actor.observation_mode = mode
    cfg.feature_extractor.auxiliary.enabled = False
    cfg.feature_extractor.behavior_cloning.enabled = False
    cfg.training_epoch_num = 2
    cfg.num_minibatches = 2
    sensor = dict(enabled=True, horizontal_bins=8, vertical_bins=4, max_range=20.,
                  vertical_fov=[-7., 52.], mount_position=[0., 0., .1])
    return cfg, sensor


def observation_spec(batch=4, new=True, h=8, v=4):
    shapes = dict(lidar=(1, 36, 4), state=(8,), dynamic_obstacle=(1, 5, 10), direction=(1, 3))
    if new:
        shapes.update(actor_lidar=(2, h, v), actor_state=(14,), actor_scan_age=(1,), actor_scan_ready=(1,))
    return CompositeSpec({"agents": CompositeSpec({"observation": CompositeSpec({
        k: UnboundedContinuousTensorSpec(shape) for k, shape in shapes.items()})})}).expand(batch)


def policy(mode="lidar_attention"):
    cfg, sensor = config(mode)
    spec = observation_spec(new=mode != "legacy")
    model = PPO(cfg, spec, UnboundedContinuousTensorSpec((1, 3)), "cpu", actor_sensor_cfg=sensor)
    td = spec.rand()
    td["agents", "observation", "direction"] = torch.tensor([[[1., 0, 0]]]).repeat(4, 1, 1)
    if mode != "legacy":
        td["agents", "observation", "actor_lidar"] = torch.rand(4, 2, 8, 4)
        td["agents", "observation", "actor_lidar"][:, 1] = 1
        td["agents", "observation", "actor_scan_ready"] = torch.ones(4, 1)
        td["agents", "observation", "actor_scan_age"] = torch.full((4, 1), .1)
    return model, td


def test_hydra_default_sru_and_explicit_baselines():
    with initialize_config_dir(config_dir=str(SCRIPTS.parent / "cfg"), version_base=None):
        new = compose(config_name="train_actor_lidar")
        old = compose(config_name="train_legacy")
        default = compose(config_name="train")
        sru = compose(config_name="train_actor_sru")
    assert default == sru
    assert default.sensor.actor_lidar.enabled and default.algo.actor.observation_mode == "lidar_sru"
    assert default.sensor.actor_lidar.horizontal_bins * default.sensor.actor_lidar.vertical_bins == 1152
    assert not default.wall_teacher.enabled
    assert not default.algo.feature_extractor.auxiliary.enabled
    assert not default.algo.feature_extractor.behavior_cloning.enabled
    assert default.algo.training_frame_num == 256 and default.algo.actor.recurrent.sequence_length == 128
    assert new.sensor.actor_lidar.enabled and new.algo.actor.observation_mode == "lidar_attention"
    assert not new.wall_teacher.enabled and not new.algo.feature_extractor.behavior_cloning.enabled
    assert not new.algo.feature_extractor.auxiliary.enabled
    assert old.algo.actor.observation_mode == "legacy" and not old.sensor.actor_lidar.enabled
    assert OmegaConf.to_container(old.reward) == OmegaConf.to_container(new.reward)
    assert OmegaConf.to_container(old.env_dyn) == OmegaConf.to_container(new.env_dyn)


def test_default_resolution_tokens_invalid_returns_and_backprop():
    sensor = dict(horizontal_bins=72, vertical_bins=16, max_range=20.)
    model = LidarAttentionEncoder(sensor)
    scan = torch.zeros(2, 2, 72, 16)
    scan[:, 0] = 1  # No returns, including initial delayed packet.
    assert model.spatial_tokens(scan).shape == (2, 72, 64)
    state = torch.zeros(2, 14)
    result = model(scan, state, torch.zeros(2, 1), torch.zeros(2, 1))
    assert result.shape == (2, 256) and torch.isfinite(result).all()
    result.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    seq = model(scan[:, None].expand(-1, 3, -1, -1, -1), state[:, None].expand(-1, 3, -1),
                torch.zeros(2, 3, 1), torch.zeros(2, 3, 1))
    torch.testing.assert_close(seq, result[:, None].expand(-1, 3, -1))


def test_azimuth_padding_wraps_but_elevation_does_not():
    layer = AngularConv(1, 1)
    with torch.no_grad():
        layer.conv.weight.fill_(1.)
        layer.conv.bias.zero_()
    x = torch.zeros(1, 1, 8, 4)
    x[0, 0, -1, 0] = 1
    assert layer(x)[0, 0, 0, 0] == 1  # -180/+180 azimuth seam is adjacent.
    x.zero_()
    x[0, 0, 0, -1] = 1
    assert layer(x)[0, 0, 0, 0] == 0  # Upper/lower elevation are not adjacent.


def test_actor_and_critic_observations_are_independent():
    model, original = policy()
    with torch.no_grad(), set_exploration_type(ExplorationType.MEAN):
        first = model(original.clone())
        changed_truth = original.clone()
        for key in ("dynamic_obstacle", "state", "lidar"):
            changed_truth["agents", "observation", key] = torch.randn_like(changed_truth["agents", "observation", key]) * 3
        second = model(changed_truth)
        torch.testing.assert_close(first["alpha"], second["alpha"], rtol=0, atol=0)
        torch.testing.assert_close(first["agents", "action"], second["agents", "action"], rtol=0, atol=0)
        assert not torch.equal(first["state_value"], second["state_value"])
        changed_scan = original.clone()
        changed_scan["agents", "observation", "actor_lidar"][:, 0] *= .1
        changed_scan["agents", "observation", "actor_state"] += .7
        third = model(changed_scan)
        torch.testing.assert_close(first["state_value"], third["state_value"], rtol=0, atol=0)
        assert not torch.equal(first["alpha"], third["alpha"])
        # Deployable Actor call does not require any privileged observation keys.
        actor_only = original.clone()
        for key in ("dynamic_obstacle", "state", "lidar"):
            actor_only.del_(("agents", "observation", key))
        output = model.act(actor_only)
        torch.testing.assert_close(first["alpha"], output["alpha"], rtol=0, atol=0)


def test_gradients_and_optimizer_parameter_ownership():
    model, td = policy()
    model.act(td)["alpha"].sum().backward()
    assert any(p.grad is not None for p in model.actor_feature_extractor.parameters())
    assert all(p.grad is None for p in model.feature_extractor.parameters())
    model.zero_grad(set_to_none=True)
    model.feature_extractor(td)
    model.critic(td)["state_value"].sum().backward()
    assert all(p.grad is None for p in model.actor_feature_extractor.parameters())
    assert all(p.grad is None for p in model.actor.parameters())
    parameter_ids = []
    for optimizer in (model.actor_optim, model.feature_extractor_optim, model.critic_optim):
        parameter_ids += [id(p) for group in optimizer.param_groups for p in group["params"]]
    assert len(parameter_ids) == len(set(parameter_ids))
    assert set(parameter_ids) == {id(p) for p in model.parameters() if p.requires_grad}


@pytest.mark.parametrize("mode", ["legacy", "lidar_attention"])
def test_real_ppo_update_recomputes_features_and_remains_finite(mode):
    model, raw = policy(mode)
    frames = []
    for _ in range(4):
        with torch.no_grad():
            frame = model(raw.clone())
        nxt = raw.clone()
        nxt["agents", "reward"] = torch.randn(4, 1)
        nxt["terminated"] = torch.zeros(4, 1, dtype=torch.bool)
        nxt["done"] = torch.zeros(4, 1, dtype=torch.bool)
        frame["next"] = nxt
        # Mimic collector: private feature keys are not persisted.
        for key in list(frame.keys()):
            if isinstance(key, str) and key.startswith("_"):
                frame.del_(key)
        frames.append(frame)
    rollout = torch.stack(frames, dim=1).to_tensordict()
    before = [p.detach().clone() for p in model.actor_params]
    stats = model.train(rollout)
    assert all(torch.isfinite(torch.tensor(v)) for v in stats.values())
    assert any(not torch.equal(a, b) for a, b in zip(before, model.actor_params))
    if mode != "legacy":
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.actor_feature_extractor.parameters())


def test_checkpoint_strict_schema_and_cross_architecture_rejection():
    model, td = policy()
    clone, _ = policy()
    state = copy.deepcopy(model.state_dict())
    clone.load_state_dict(state, strict=False)
    with torch.no_grad(), set_exploration_type(ExplorationType.MEAN):
        torch.testing.assert_close(model(td.clone())["alpha"], clone(td.clone())["alpha"], rtol=0, atol=0)
    old, _ = policy("legacy")
    with pytest.raises(ValueError, match="signature mismatch"):
        model.load_state_dict(old.state_dict(), strict=False)
    with pytest.raises(ValueError, match="requires actor"):
        old.load_state_dict(state, strict=False)
    bad = copy.deepcopy(state)
    bad["_actor_observation_signature"][4] += 1
    with pytest.raises(ValueError, match="signature mismatch"):
        model.load_state_dict(bad, strict=False)
    bad = copy.deepcopy(state)
    del bad[next(k for k in bad if k.startswith("actor_feature_extractor."))]
    with pytest.raises(RuntimeError, match="Missing key"):
        model.load_state_dict(bad, strict=False)
    old_clone, _ = policy("legacy")
    old_clone.load_state_dict(old.state_dict())


def test_eval_mode_includes_new_encoder():
    model, _ = policy()
    model.set_training_mode(False)
    assert not any(module.training for module in model.modules())
    model.set_training_mode(True)
    assert all(module.training for module in model.modules())


def test_rollout_log_probability_matches_recomputation_and_collector_copy():
    model, td = policy()
    with torch.no_grad(), set_exploration_type(ExplorationType.RANDOM):
        rollout = model(td.clone())
        old_log_prob = rollout["sample_log_prob"].clone()
        model.actor_feature_extractor(rollout)
        dist = model.actor.get_dist(rollout)
        torch.testing.assert_close(dist.log_prob(rollout["agents", "action_normalized"]), old_log_prob, atol=1e-6, rtol=1e-6)
        # Collector performs module copying and tensor-only parameter/buffer sync.
        replica = copy.deepcopy(model)
        params = TensorDict.from_module(model)
        params.to_module(replica)
        assert "_actor_observation_signature" in params.keys()
        model.actor_feature_extractor(td)
        replica.actor_feature_extractor(rollout)
        torch.testing.assert_close(td["_actor_feature"], rollout["_actor_feature"], atol=0, rtol=0)


@pytest.mark.parametrize("mismatch", ["range", "action_limit"])
def test_sensor_semantics_rejected_even_when_parameter_shapes_match(mismatch):
    model, _ = policy()
    cfg, sensor = config()
    if mismatch == "range":
        sensor["max_range"] = 10.
    else:
        cfg.actor.action_limit = 1.
    other = PPO(cfg, observation_spec(), UnboundedContinuousTensorSpec((1, 3)), "cpu", actor_sensor_cfg=sensor)
    with pytest.raises(ValueError, match="signature mismatch"):
        other.load_state_dict(model.state_dict(), strict=False)


@pytest.mark.parametrize("failure", ["sensor_disabled", "missing_spec", "auxiliary", "behavior_cloning"])
def test_incompatible_configuration_fails_early(failure):
    cfg, sensor = config()
    spec = observation_spec(new=failure != "missing_spec")
    if failure == "sensor_disabled":
        sensor["enabled"] = False
    elif failure in ("auxiliary", "behavior_cloning"):
        cfg.feature_extractor[failure].enabled = True
    with pytest.raises(ValueError):
        PPO(cfg, spec, UnboundedContinuousTensorSpec((1, 3)), "cpu", actor_sensor_cfg=sensor)
