"""Exercise the same smoke checker on real TorchRL collection without Isaac."""
from types import SimpleNamespace

import pytest
import torch
from hydra import compose, initialize_config_dir

from test_actor_lidar_attention import SCRIPTS, policy
from test_actor_sru import collect, recurrent_policy
from smoke_actor import run_smoke_checks, runtime_preflight, validate_smoke_config


@pytest.mark.parametrize("mode", ["lidar_attention", "lidar_lstm", "lidar_sru"])
def test_shared_smoke_checker_collects_replays_updates_and_reloads(mode):
    model = policy()[0] if mode == "lidar_attention" else recurrent_policy(mode)
    collector, _ = collect(model)
    try:
        report = run_smoke_checks(model, collector, batches=2)
        assert report["status"] == "passed"
        assert len(report["batches"]) == 2
        assert report["ended_episodes"] > 0
        assert report["all_envs_delivered_lidar"]
        assert report["actor_only_checkpoint_round_trip"]
        assert (report["recurrent_updates"] > 0) == model.is_recurrent
        assert (report["memory_parameters"] > 0) == model.is_recurrent
        assert all(b["max_logprob_replay_error"] < 1e-4 for b in report["batches"])
    finally:
        collector.shutdown()


def test_smoke_checker_rejects_sensor_that_never_publishes():
    model = recurrent_policy()
    collector, _ = collect(model)
    original = collector.env._observation
    def never_publishes():
        td = original()
        obs = td["agents", "observation"]
        obs["actor_scan_id"].zero_()
        obs["actor_scan_ready"].zero_()
        obs["actor_lidar"][:, 0].fill_(1.)
        obs["actor_lidar"][:, 1].zero_()
        return td
    collector.env._observation = never_publishes
    collector.reset()
    model.reset_memory()
    try:
        with pytest.raises(AssertionError, match="delivered a LiDAR packet"):
            run_smoke_checks(model, collector)
    finally:
        collector.shutdown()


@pytest.mark.parametrize("override, message", [
    ("device=cuda:1", "cuda:0"),
    ("smoke.batches=1", "two batches"),
    ("env.max_episode_length=1000", "full episode"),
    ("env.max_episode_length=2", "too short"),
    ("wall_teacher.enabled=true", "teacher"),
    ("sensor.actor_lidar.enabled=false", "sensor"),
    ("algo.actor.observation_mode=legacy", "three LiDAR"),
    ("sim.substeps=0", "positive integer"),
    ("sim.dt=nan", "sensor timing"),
    ("sensor.actor_lidar.frequency_hz=inf", "sensor timing"),
    ("env_dyn.num_obstacles=2", "eight-category"),
])
def test_smoke_configuration_rejects_misleading_checks(override, message):
    with initialize_config_dir(config_dir=str(SCRIPTS.parent / "cfg"), version_base=None):
        cfg = compose(config_name="smoke_actor", overrides=[override])
    with pytest.raises(ValueError, match=message):
        validate_smoke_config(cfg)


def test_smoke_profile_preserves_sensor_reward_and_dynamic_obstacles():
    with initialize_config_dir(config_dir=str(SCRIPTS.parent / "cfg"), version_base=None):
        smoke = compose(config_name="smoke_actor")
        sru = compose(config_name="train_actor_sru")
    validate_smoke_config(smoke)
    assert smoke.sensor == sru.sensor
    assert smoke.reward == sru.reward
    assert smoke.env_dyn == sru.env_dyn
    assert smoke.algo.training_epoch_num == 1
    assert smoke.env.max_episode_length < smoke.algo.training_frame_num * smoke.smoke.batches


def test_preflight_does_not_report_success_without_cuda_or_isaac(monkeypatch):
    monkeypatch.setenv("NAVRL_ISAAC", "legacy")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr("smoke_actor.discover", lambda name: None)
    result = runtime_preflight()
    assert result["status"] == "unavailable"
    assert any("CUDA" in item for item in result["errors"])
    assert any("omni.isaac.kit" in item for item in result["errors"])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr("smoke_actor.discover", lambda name: SimpleNamespace(origin="test-only"))
    assert runtime_preflight()["status"] == "ready_to_attempt"  # Discovery is not a simulation pass.


def test_51_preflight_does_not_require_legacy_kit(monkeypatch):
    monkeypatch.setenv("NAVRL_ISAAC", "5.1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr("smoke_actor.sys.version_info", (3, 11, 13))
    versions = {"isaacsim": "5.1.0.0", "torchrl": "0.6.0", "tensordict": "0.6.2"}
    monkeypatch.setattr("smoke_actor.metadata.version", versions.__getitem__)
    monkeypatch.setattr("smoke_actor.discover",
                        lambda name: None if name == "omni.isaac.kit" else SimpleNamespace(origin="test-only"))
    result = runtime_preflight()
    assert result["status"] == "ready_to_attempt" and result["backend"] == "5.1"
    assert "isaacsim" in result and "omni.isaac.kit" not in result
    versions["torchrl"] = "0.9.0"
    assert runtime_preflight()["status"] == "unavailable"
