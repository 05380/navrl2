"""Bounded Isaac integration check. --preflight does not launch the simulator.

Examples (original Isaac environment):
    python smoke_actor.py --preflight
    python smoke_actor.py
    python smoke_actor.py algo.actor.observation_mode=lidar_lstm
    python smoke_actor.py algo.actor.observation_mode=lidar_attention algo.critic.use_actor_memory=false
"""
import copy
from importlib import metadata
import json
import math
import platform
import sys
from pathlib import Path

from isaac_runtime import (ASSETS, ORBIT_GEOMETRY, backend,close_simulation,
                            discover, prepare_paths, start_simulation)


def runtime_preflight():
    """Report actual local capabilities; discovery alone is not an Isaac test."""
    report = {"platform": platform.system(), "python": sys.version.split()[0],
              "executable": sys.executable, "errors": []}
    prepare_paths()
    report["backend"] = backend()
    try:
        import torch
        report.update(torch=torch.__version__, cuda_available=torch.cuda.is_available())
        if not report["cuda_available"]:
            report["errors"].append("CUDA is unavailable in this Python environment.")
    except ImportError as exc:
        report["errors"].append("PyTorch import failed: " + str(exc))
    modules = ["torchrl", "tensordict", "hydra", "omni_drones", "trimesh", "einops", "wandb", "yaml", "tqdm"]
    if report["backend"] == "5.1":
        modules.append("isaacsim")
        report["packages"] = {}
        for package, expected in (("isaacsim", "5.1.0"), ("tensordict", "0.6.2"), ("torchrl", "0.6.0")):
            try:
                actual = metadata.version(package)
            except metadata.PackageNotFoundError:
                # Standalone Kit may provide modules without wheel metadata.
                continue
            report["packages"][package] = actual
            if actual.split("+")[0].split(".")[:3] != expected.split("."):
                report["errors"].append(f"Expected {package} {expected}, found {actual}.")
        if sys.version_info[:2] != (3, 11):
            report["errors"].append("Isaac Sim 5.1.0 requires Python 3.11.")
        for asset in (ASSETS / "hummingbird.usd", ASSETS / "hummingbird.yaml", ORBIT_GEOMETRY):
            if not asset.is_file():
                report["errors"].append("Missing repo file: " + str(asset))
    else:
        modules.append("omni.isaac.kit")
    for name in modules:
        spec = discover(name)
        report[name] = getattr(spec, "origin", None) if spec is not None else None
        if spec is None:
            report["errors"].append("Module not discoverable: " + name)
    report["status"] = "ready_to_attempt" if not report["errors"] else "unavailable"
    return report


def validate_smoke_config(cfg):
    """Reject incompatible runs before allocating a simulator."""
    if cfg.algo.actor.observation_mode not in ("lidar_attention", "lidar_sru", "lidar_lstm"):
        raise ValueError("Smoke checks require one of the three LiDAR Actor modes.")
    if not cfg.sensor.actor_lidar.enabled:
        raise ValueError("Smoke checks require the Actor LiDAR sensor.")
    if cfg.wall_teacher.enabled or any(cfg.algo.feature_extractor[name].enabled for name in
                                      ("auxiliary", "behavior_cloning")):
        raise ValueError("Smoke checks require teacher, auxiliary and BC disabled.")
    # Keep the bounded integration check on the first visible GPU.
    if str(cfg.device) != "cuda:0" or str(cfg.sim.device) != "cuda:0":
        raise ValueError("The current IsaacEnv requires device=sim.device=cuda:0.")
    if int(cfg.smoke.batches) < 2 or int(cfg.algo.training_frame_num) < 2:
        raise ValueError("Use at least two batches with at least two control steps each.")
    if int(cfg.env.num_envs) < 1 or int(cfg.algo.training_epoch_num) < 1 or int(cfg.algo.num_minibatches) < 1:
        raise ValueError("Environment count, epochs and minibatches must be positive.")
    substeps = int(cfg.sim.substeps)
    if substeps < 1 or substeps != cfg.sim.substeps:
        raise ValueError("sim.substeps must be a positive integer.")
    dt = float(cfg.sim.dt) * substeps
    sensor = cfg.sensor.actor_lidar
    frequency = float(sensor.frequency_hz)
    if not math.isfinite(dt) or not math.isfinite(frequency) or dt <= 0 or frequency <= 0 or int(sensor.latency_frames) < 0:
        raise ValueError("Invalid sensor timing.")
    count = int(cfg.env_dyn.num_obstacles)
    # NavigationEnv creates eight shape/size categories and rounds down.
    if count < 0 or (count > 0 and (count // 8) * 8 < max(8, int(cfg.algo.feature_extractor.dyn_obs_num))):
        raise ValueError("Dynamic obstacle count is too small after eight-category rounding.")
    warmup = (int(sensor.latency_frames) + 1) / float(sensor.frequency_hz)
    if int(cfg.env.max_episode_length) * dt <= warmup:
        raise ValueError("Episode is too short to observe delivered LiDAR packets.")
    if int(cfg.env.max_episode_length) >= int(cfg.smoke.batches) * int(cfg.algo.training_frame_num):
        raise ValueError("Smoke horizon must include a full episode and its following reset.")
    samples = int(cfg.env.num_envs) * int(cfg.algo.training_frame_num)
    minibatches = int(cfg.algo.num_minibatches)
    if samples // minibatches < 2 or (cfg.algo.actor.observation_mode == "lidar_attention" and samples % minibatches):
        raise ValueError("Use minibatches with >=2 samples and no feedforward batch remainder.")


def _require(condition, message):
    if not bool(condition):
        raise AssertionError(message)


def _validate_rollout(policy, data):
    import torch

    _require(len(data.batch_size) == 2, "Collector must return [environment,time].")
    obs = data["agents", "observation"]
    batch = tuple(data.batch_size)
    encoder = policy.actor_feature_extractor.module
    expected = {"actor_lidar": (*batch, 2, encoder.h, encoder.v), "actor_state": (*batch, 14),
                "actor_scan_age": (*batch, 1), "actor_scan_ready": (*batch, 1),
                "actor_scan_id": (*batch, 1), "actor_is_init": (*batch, 1)}
    for name, shape in expected.items():
        _require(tuple(obs[name].shape) == shape, "Incorrect observation shape: " + name)
        _require(torch.isfinite(obs[name]).all(), "Nonfinite observation: " + name)
    _require(obs["actor_scan_id"].dtype == torch.long, "Packet IDs must be int64.")
    _require(obs["actor_is_init"].dtype == torch.bool, "Reset flag must be bool.")
    scan = obs["actor_lidar"]
    _require(((scan >= 0) & (scan <= 1)).all(), "Scan range or validity outside [0,1].")
    _require(((scan[:, :, 1] == 0) | (scan[:, :, 1] == 1)).all(), "Validity must be binary.")
    _require((scan[:, :, 0][scan[:, :, 1] == 0] == 1).all(), "Invalid return must use normalized max range.")
    _require((obs["actor_scan_age"] >= 0).all(), "Negative scan age.")
    raw_ready = obs["actor_scan_ready"]
    _require(((raw_ready == 0) | (raw_ready == 1)).all(), "Packet ready flag must be binary.")
    ready = raw_ready.bool()
    packet = obs["actor_scan_id"]
    _require(torch.equal(ready, packet > 0), "Packet ID/ready disagreement.")
    init = obs["actor_is_init"]
    _require(torch.equal(init[:, 1:], data["next", "done"][:, :-1]), "Done/reset boundary mismatch.")
    for name in ("alpha", "beta", "sample_log_prob", "state_value"):
        _require(torch.isfinite(data[name]).all(), "Nonfinite policy output: " + name)
    _require(torch.isfinite(data["next", "agents", "reward"]).all(), "Nonfinite reward.")
    _require(torch.isfinite(data["agents", "action"]).all(), "Nonfinite world action.")
    action = data["agents", "action_normalized"]
    _require(((action >= 0) & (action <= 1)).all(), "Normalized action outside Beta support.")
    if policy.is_recurrent:
        for key in ("rnn_h", "rnn_c"):
            _require(torch.isfinite(data[key]).all(), "Nonfinite recurrent state: " + key)
        _require(torch.equal(data["rnn_reset"], init), "Recurrent reset metadata mismatch.")
        expected_update = ready[:, 1:] & (init[:, 1:] | (packet[:, 1:] != packet[:, :-1]))
        _require(torch.equal(data["rnn_update"][:, 1:], expected_update), "Packet gate mismatch.")
        _require(not data["rnn_update"][~ready].any(), "Memory updated before first delivered packet.")


def run_smoke_checks(policy, collector, batches=2):
    """Same finite-data/replay/optimizer checks for real Isaac and CPU mock envs.

    Mutates the policy by running PPO, then an in-memory checkpoint round trip.
    Caller owns collector/app cleanup. No W&B, video, checkpoint file or evaluate().
    """
    import torch
    from sru_memory import sequence_minibatches
    from torchrl.envs.utils import ExplorationType, set_exploration_type

    report = {"actor_mode": policy.actor_observation_mode, "batches": [],
              "actor_parameters": sum(p.numel() for p in policy.actor_params),
              "memory_parameters": sum(p.numel() for p in policy.actor_memory.parameters()) if policy.is_recurrent else 0}
    delivered, done_count, update_count, previous_done, previous_memory = None, 0, 0, None, None
    maximum_packet_ids = None
    iterator = iter(collector)
    for iteration in range(batches):
        data = next(iterator).clone()
        _validate_rollout(policy, data)
        obs = data["agents", "observation"]
        if previous_done is not None:
            _require(torch.equal(obs["actor_is_init"][:, 0], previous_done), "Cross-rollout reset mismatch.")
        if previous_memory is not None:
            for key, old in zip(("rnn_h", "rnn_c"), previous_memory[:2]):
                torch.testing.assert_close(data[key][:, 0], old, atol=0, rtol=0)
        previous_done = data["next", "done"][:, -1].clone()
        ready = obs["actor_scan_ready"].bool().any(1).squeeze(-1)
        delivered = ready if delivered is None else delivered | ready
        maximum = obs["actor_scan_id"].amax(1).squeeze(-1)
        maximum_packet_ids = maximum if maximum_packet_ids is None else torch.maximum(maximum_packet_ids, maximum)
        done_count += int(data["next", "done"].sum())
        runtime_owners = {id(owner): owner for owner in (policy, collector.policy)}
        snapshots = [(owner, tuple(x.clone() for x in owner._runtime_memory))
                     for owner in runtime_owners.values() if owner._runtime_memory is not None]
        with torch.no_grad():
            if policy.is_recurrent:
                replay_batches = sequence_minibatches(data, policy.sequence_length, policy.cfg.num_minibatches)
                update_count += int(data["rnn_update"].sum())
            else:
                replay_batches = [data]
            max_error = 0.
            for sequence in replay_batches:
                if policy.is_recurrent:
                    features = policy.replay_actor(sequence)
                    valid = sequence["sequence_valid"]
                    replay = sequence[valid].clone()
                    replay["_actor_feature"] = features[valid]
                else:
                    replay = sequence.reshape(-1).clone()
                    policy.actor_feature_extractor(replay)
                old_alpha, old_beta = replay["alpha"].clone(), replay["beta"].clone()
                dist = policy.actor.get_dist(replay)
                actual_logprob = dist.log_prob(replay["agents", "action_normalized"])
                # GPU batched GEMM/attention can use different accumulation order.
                torch.testing.assert_close(replay["alpha"], old_alpha, atol=2e-5, rtol=2e-5)
                torch.testing.assert_close(replay["beta"], old_beta, atol=2e-5, rtol=2e-5)
                torch.testing.assert_close(actual_logprob, replay["sample_log_prob"], atol=1e-4, rtol=2e-5)
                max_error = max(max_error, float((actual_logprob - replay["sample_log_prob"]).abs().max()))
        before = [p.detach().clone() for p in policy.actor_params]
        stats = policy.train(data)
        _require(all(math.isfinite(float(v)) for v in stats.values()), "Nonfinite PPO metrics.")
        _require(any(not torch.equal(old, new) for old, new in zip(before, policy.actor_params)), "PPO did not update Actor parameters.")
        _require(all(torch.isfinite(p).all() for p in policy.parameters()), "PPO produced nonfinite parameters.")
        collector.update_policy_weights_()
        for owner, snapshot in snapshots:
            for old, new in zip(snapshot, owner._runtime_memory):
                torch.testing.assert_close(old, new, atol=0, rtol=0)
        if policy.is_recurrent:
            previous_memory = tuple(x.clone() for x in collector.policy._runtime_memory)
        report["batches"].append({"index": iteration, "samples": data.numel(),
                                  "max_logprob_replay_error": max_error, "metrics": stats})
    _require(delivered.all(), "Not all environments delivered a LiDAR packet; increase the horizon or inspect reset/capture.")
    _require((maximum_packet_ids >= 2).all(), "Not all environments advanced past the first LiDAR packet.")
    _require(done_count > 0, "No episode ended; smoke test did not exercise resets.")
    if policy.is_recurrent:
        _require(update_count > 0, "No recurrent memory update was exercised.")
    # Also check deployable Actor-only input and checkpoint reload determinism.
    probe = data[:, -1].select(("agents", "observation")).clone()
    for name in ("lidar", "state", "dynamic_obstacle", "critic_lidar"):
        if name in probe["agents", "observation"].keys():
            probe.del_(("agents", "observation", name))
    probe["agents", "observation", "actor_is_init"].fill_(True)
    state = copy.deepcopy(policy.state_dict())
    policy.reset_memory()
    with torch.no_grad(), set_exploration_type(ExplorationType.MEAN):
        before = policy.act(probe.clone())
        policy.load_state_dict(state)
        after = policy.act(probe.clone())
        torch.testing.assert_close(before["alpha"], after["alpha"], atol=0, rtol=0)
        torch.testing.assert_close(before["agents", "action"], after["agents", "action"], atol=0, rtol=0)
    policy.reset_memory()
    report.update(status="passed", ended_episodes=done_count, recurrent_updates=update_count,
                  all_envs_delivered_lidar=True, maximum_packet_ids=maximum_packet_ids.tolist(),
                  actor_only_checkpoint_round_trip=True)
    return report


def check_51_physics(env):
    """Exercise the real simulator before trusting finite, but possibly frozen, rollouts."""
    import torch
    with torch.no_grad():
        env.reset()
        drone = env.drone
        initial = drone.get_state().clone()
        ids = torch.arange(env.num_envs, device=env.device)
        # Equal thrust, 15% above total hover thrust, away from the terrain.
        # Bypass policy noise and the controller to check only the plant.
        pos = initial[..., :3].clone()
        pos[..., 2] = 2.
        drone.set_world_poses(pos, initial[..., 3:7], ids)
        env.sim.physics_sim_view.update_articulations_kinematic()
        throttle_sq = 1.15 * drone.params["mass"] * 9.81 / drone.rotors.KF.sum()
        command = (2 * throttle_sq - 1).expand(env.num_envs, 1, 4)
        steps = max(2, round(.32 / env.dt))
        for _ in range(steps):
            drone.apply_action(command)
            env.sim.step(render=False)
        root = drone.get_state()
        delta = root[..., :3] - pos
        _require(torch.isfinite(root).all(), "Nonfinite PhysX drone state.")
        _require((root[..., 3:7].norm(dim=-1) - 1).abs().max() < .01, "Invalid PhysX quaternion.")
        _require((delta[..., 2] > .01).all() and (delta[..., 2] < .25).all(),
                 "Unexpected lift response. Check rotor forces, mass, gravity and physics clock.")
        _require(delta[..., :2].norm(dim=-1).max() < .05, "Asymmetric rotor response.")
        return {"steps": steps, "lift_m": delta[:, 0, 2].tolist()}


def run_isaac(cfg):
    from hydra.core.hydra_config import HydraConfig
    from omegaconf import OmegaConf

    validate_smoke_config(cfg)
    output = cfg.smoke.report_path
    path = Path(output).expanduser() if output else Path(HydraConfig.get().runtime.output_dir) / "actor_smoke_report.json"
    report = {"runtime": runtime_preflight(), "config": OmegaConf.to_container(cfg, resolve=True)}
    app, env, collector = None, None, None
    try:
        if report["runtime"]["status"] != "ready_to_attempt":
            raise RuntimeError("Isaac preflight failed: " + "; ".join(report["runtime"]["errors"]))
        app = start_simulation(cfg)
        # Isaac/OmniDrones modules requiring Kit are imported only after startup.
        import random
        import numpy as np
        import torch
        from env import NavigationEnv
        from omni_drones.controllers import LeePositionController
        from omni_drones.utils.torchrl import SyncDataCollector
        from omni_drones.utils.torchrl.transforms import VelController
        from torchrl.envs.transforms import Compose, TransformedEnv
        from torchrl.envs.utils import ExplorationType
        from ppo import PPO

        random.seed(int(cfg.seed))
        np.random.seed(int(cfg.seed))
        torch.manual_seed(int(cfg.seed))
        env = NavigationEnv(cfg)
        report["physics_dt"] = float(env.dt)
        if report["runtime"]["backend"] == "5.1":
            report["physics"] = check_51_physics(env)
        controller = LeePositionController(9.81, env.drone.params).to(cfg.device)
        control_dt = float(env.dt * env.substeps)
        env = TransformedEnv(env, Compose(VelController(controller, yaw_control=False))).train()
        env.set_seed(cfg.seed)
        policy = PPO(cfg.algo, env.observation_spec, env.action_spec, cfg.device,
                     step_dt=control_dt, actor_sensor_cfg=cfg.sensor.actor_lidar)
        if cfg.get("checkpoint"):
            policy.load_state_dict(torch.load(str(Path(cfg.checkpoint).expanduser()), map_location=cfg.device))
        frames = int(cfg.env.num_envs) * int(cfg.algo.training_frame_num)
        collector = SyncDataCollector(env, policy, frames_per_batch=frames,
            total_frames=frames * int(cfg.smoke.batches), device=cfg.device,
            return_same_td=True, exploration_type=ExplorationType.RANDOM)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(cfg.device)
        report.update(run_smoke_checks(policy, collector, int(cfg.smoke.batches)))
        report["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(cfg.device)
    except Exception as exc:
        report.update(status="failed", error=type(exc).__name__ + ": " + str(exc))
        raise
    finally:
        try:
            if collector is not None:
                collector.shutdown()
            elif env is not None:
                env.close()
        finally:
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
                print("[NavRL smoke] " + report.get("status", "failed") + ": " + str(path), flush=True)
            finally:
                if app is not None:
                    close_simulation(app)


if __name__ == "__main__":
    if sys.argv[1:] == ["--preflight"]:
        result = runtime_preflight()
        print(json.dumps(result, indent=2))
        sys.exit(0 if result["status"] == "ready_to_attempt" else 2)
    import hydra
    hydra.main(config_path=str(Path(__file__).resolve().parents[1] / "cfg"),
               config_name="smoke_actor", version_base=None)(run_isaac)()
