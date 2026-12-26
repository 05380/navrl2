"""Timing and gradient contracts for the clean-scan, memory-conditioned value."""
import copy

import pytest
import torch
from torchrl.collectors import SyncDataCollector
from torchrl.data import UnboundedContinuousTensorSpec

from test_actor_sru import PacketEnv
from test_actor_lidar_attention import config
from ppo import PPO


class CleanPacketEnv(PacketEnv):
    def __init__(self):
        super().__init__()
        key = ("agents", "observation")
        self.observation_spec[key + ("critic_lidar",)] = self.observation_spec[key + ("actor_lidar",)].clone()

    def _observation(self):
        td = super()._observation()
        scan = td["agents", "observation", "critic_lidar"]
        scan[:, 0] = (.01 * self.steps + .1 * self.episode)[:, None, None]
        scan[:, 1] = 1
        return td


@pytest.mark.parametrize("memory", [True, False])
def test_values_match_rolled_actor_including_timeouts_and_chunk_end(memory):
    torch.manual_seed(19)
    env = CleanPacketEnv()
    cfg, sensor = config("lidar_sru")
    cfg.critic.lidar_source = "privileged_clean"
    cfg.critic.use_actor_memory = memory
    cfg.critic.bootstrap_batch_size = 2
    model = PPO(cfg, env.observation_spec, UnboundedContinuousTensorSpec((1, 3)), "cpu",
                step_dt=.02, actor_sensor_cfg=sensor)
    reference = copy.deepcopy(model)
    collector = SyncDataCollector(env, model, frames_per_batch=4 * 19, total_frames=4 * 19, device="cpu")
    try:
        data = next(iter(collector)).clone()
        saved = tuple(x.clone() for x in collector.policy._runtime_memory)
        nxt = data["next"]
        assert (nxt["done"] & ~nxt["terminated"]).any()
        values = model._next_values(data)
        with torch.no_grad():
            reference.reset_memory()
            for t in range(data.shape[1]):
                frame = data[:, t].select(("agents", "observation")).clone()
                decision = reference(frame)
                torch.testing.assert_close(decision["state_value"], data["state_value"][:, t])
                if memory:
                    torch.testing.assert_close(decision["decision_memory"], data["decision_memory"][:, t])
                # Step the reference one observation past the action, then restore
                # for the next iteration (which may start a different episode).
                prior = tuple(x.clone() for x in reference._runtime_memory)
                successor = reference(nxt[:, t].select(("agents", "observation")).clone())
                expected = successor["state_value"].masked_fill(nxt["terminated"][:, t], 0.)
                torch.testing.assert_close(values[:, t], expected, atol=1e-6, rtol=1e-5)
                reference._runtime_memory = prior
        for original, actual in zip(saved, collector.policy._runtime_memory):
            torch.testing.assert_close(original, actual)
        model.replay_actor(data)
        if memory:
            torch.testing.assert_close(data["_critic_memory"], data["decision_memory"], atol=1e-6, rtol=1e-5)
            assert not data["_critic_memory"].requires_grad
        flat = data.reshape(-1)
        model._critic_features(flat)
        model.critic(flat)["state_value"].sum().backward()
        assert all(p.grad is None for p in model.actor_memory.parameters())
        assert all(p.grad is None for p in model.actor_feature_extractor.module.query.parameters())
        assert any(p.grad is not None and p.grad.abs().sum() > 0
                   for p in model.actor_feature_extractor.module.cnn.parameters())
        probe = data[:, 0].select(("agents", "observation")).clone()
        with torch.no_grad():
            model.reset_memory()
            original = model(probe.clone())
            probe["agents", "observation", "critic_lidar"][:, 0].fill_(.95)
            model.reset_memory()
            altered = model(probe)
            torch.testing.assert_close(original["alpha"], altered["alpha"])
            assert not torch.equal(original["state_value"], altered["state_value"])
            for key in ("critic_lidar", "lidar", "dynamic_obstacle", "state"):
                probe.del_(("agents", "observation", key))
            model.reset_memory()
            torch.testing.assert_close(original["alpha"], model.act(probe)["alpha"])
    finally:
        collector.shutdown()
