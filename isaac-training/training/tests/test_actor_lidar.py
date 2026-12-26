"""CPU tests for sensor geometry/timing and the real env adapter (without Isaac)."""
import ast
import math
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest
import torch

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
from actor_lidar import (ActorLidarStream, angular_grid, actor_body_state,
                         dynamic_first_returns, rotate_vectors)


def hit(origin, directions, center, size, cylinder=False):
    return dynamic_first_returns(torch.tensor([origin], dtype=torch.float32),
        torch.tensor([directions], dtype=torch.float32),
        torch.tensor([center], dtype=torch.float32), torch.tensor([size], dtype=torch.float32),
        torch.tensor([cylinder]), 20.)[0]


@pytest.mark.parametrize("cylinder", [False, True])
def test_surfaces_parallel_caps_inside_and_behind(cylinder):
    # A 2m-wide solid centered at x=3. Centerline entry=2, inside exit=1.
    torch.testing.assert_close(hit([0, 0, 0], [[1, 0, 0]], [3, 0, 0], [2, 2, 2], cylinder), torch.tensor([2.]))
    torch.testing.assert_close(hit([3, 0, 0], [[1, 0, 0]], [3, 0, 0], [2, 2, 2], cylinder), torch.tensor([1.]))
    torch.testing.assert_close(hit([3, 0, 3], [[0, 0, -1]], [3, 0, 0], [2, 2, 2], cylinder), torch.tensor([2.]))
    assert torch.isinf(hit([0, 0, 0], [[-1, 0, 0]], [3, 0, 0], [2, 2, 2], cylinder)).all()
    assert torch.isinf(hit([0, 0, 3], [[1, 0, 0]], [3, 0, 0], [2, 2, 2], cylinder)).all()
    assert torch.isinf(hit([0, 0, 3], [[0, 0, -1]], [3, 0, 0], [2, 2, 2], cylinder)).all()


def test_cylinder_curved_surface_and_tangent():
    expected = 3 - math.sqrt(1 - .5 ** 2)
    torch.testing.assert_close(hit([0, .5, 0], [[1, 0, 0]], [3, 0, 0], [2, 2, 2], True), torch.tensor([expected]))
    torch.testing.assert_close(hit([0, 1, 0], [[1, 0, 0]], [3, 0, 0], [2, 2, 2], True), torch.tensor([3.]))


def test_chunking_empty_scene_and_range_cutoff():
    origins = torch.zeros(3, 3)
    rays = torch.tensor([[[1., 0, 0], [0, 1., 0]]]).repeat(3, 1, 1)
    centers = torch.tensor([[3., 0, 0], [0, 4., 0]])
    sizes = torch.ones(2, 3)
    kinds = torch.tensor([False, True])
    a = dynamic_first_returns(origins, rays, centers, sizes, kinds, 20.)
    b = dynamic_first_returns(origins, rays, centers, sizes, kinds, 20., 1, 1)
    torch.testing.assert_close(a, b)
    torch.testing.assert_close(a, torch.tensor([[2.5, 3.5]]).repeat(3, 1))
    assert torch.isinf(dynamic_first_returns(origins, rays, centers[:0], sizes[:0], kinds[:0], 20.)).all()
    assert torch.isinf(dynamic_first_returns(origins, rays, centers, sizes, kinds, 2.)).all()


def test_grid_convention_and_attitude():
    rays = angular_grid(4, 2, [-7, 52]).reshape(4, 2, 3)
    torch.testing.assert_close(rays.norm(dim=-1), torch.ones(4, 2))
    assert rays[0, 0, 0] < 0 and rays[2, 0, 0] > 0
    assert rays[2, 0, 2] < 0 and rays[2, 1, 2] > 0
    q = torch.tensor([[math.sqrt(.5), 0, 0, math.sqrt(.5)]])
    torch.testing.assert_close(rotate_vectors(q, torch.tensor([1., 0, 0])), torch.tensor([[0., 1, 0]]), atol=1e-6, rtol=0)
    torch.testing.assert_close(rotate_vectors(q, rotate_vectors(q, rays.reshape(1, 8, 3)), inverse=True), rays.reshape(1, 8, 3), atol=1e-6, rtol=0)


def make_stream(**kwargs):
    cfg = dict(horizontal_bins=2, vertical_bins=2, max_range=20., min_range=.1,
               frequency_hz=10., latency_frames=0, noise_enabled=False)
    cfg.update(kwargs)
    return ActorLidarStream(cfg, 2, "cpu")


def capture(stream, now, value, training=True):
    ids = stream.due(now)
    stream.capture(ids, torch.full((len(ids), 4), value),
                   torch.full((len(ids), 14), value), now, training)


def test_exact_latency_state_pairing_and_partial_reset():
    stream = make_stream(latency_frames=1)
    capture(stream, 0., 2.)
    assert stream.observation(0.)["actor_scan_ready"].sum() == 0
    capture(stream, .1, 4.)
    obs = stream.observation(.12)
    torch.testing.assert_close(obs["actor_lidar"][:, 0], torch.full((2, 2, 2), .1))
    assert (obs["actor_state"] == 2).all()
    torch.testing.assert_close(obs["actor_scan_age"], torch.full((2, 1), .12))
    stream.reset(torch.tensor([0]))
    capture(stream, .13, 8.)
    obs = stream.observation(.13)
    assert obs["actor_scan_ready"][0] == 0 and obs["actor_scan_ready"][1] == 1
    assert (obs["actor_state"][0] == 0).all() and (obs["actor_state"][1] == 2).all()
    capture(stream, .23, 10.)
    assert (stream.state[0] == 8).all()


def test_packet_id_tracks_deliveries_not_reads_and_resets_per_environment():
    stream = make_stream(latency_frames=1)
    capture(stream, 0., 2.)
    assert (stream.observation(.05)["actor_scan_id"] == 0).all()
    capture(stream, .1, 3.)
    assert (stream.observation(.1)["actor_scan_id"] == 1).all()
    assert (stream.observation(.12)["actor_scan_id"] == 1).all()
    stream.reset(torch.tensor([0]))
    capture(stream, .13, 4.)
    torch.testing.assert_close(stream.frame_id, torch.tensor([0, 1]))
    capture(stream, .23, 5.)
    torch.testing.assert_close(stream.frame_id, torch.tensor([1, 2]))


def test_invalid_and_blind_returns_are_not_free_space_hits():
    stream = make_stream()
    ranges = torch.tensor([[float("inf"), float("nan"), .05, 20.]])
    stream.capture(torch.tensor([0]), ranges, torch.zeros(1, 14), 0., False)
    torch.testing.assert_close(stream.scan[0, 1].flatten(), torch.tensor([0., 0, 0, 1]))
    assert (stream.scan[0, 0] == 1).all()


def test_10hz_clock_on_16ms_physics_without_read_advancement():
    stream = make_stream()
    times = []
    for step in range(63):
        now = step * .016
        if len(stream.due(now)):
            times.append(now)
            capture(stream, now, 2.)
        before = stream.next_capture.clone()
        stream.observation(now)
        stream.observation(now)
        torch.testing.assert_close(before, stream.next_capture)
    assert len(times) == 10
    assert all(0 <= t - i * .1 < .016 + 1e-6 for i, t in enumerate(times))


def test_noise_is_actor_only_and_eval_mode_flushes_history():
    stream = make_stream(noise_enabled=True, dropout_prob=1., repeat_prob=0., velocity_noise_std=.1)
    stream.set_training(True)
    rng = torch.random.get_rng_state().clone()
    ranges, state = torch.ones(2, 4), torch.zeros(2, 14)
    stream.capture(torch.arange(2), ranges, state, 0., True)
    assert (stream.scan[:, 1] == 0).all()
    assert stream.state[:, 3:6].abs().sum() > 0
    assert torch.equal(rng, torch.random.get_rng_state())
    assert (ranges == 1).all() and (state == 0).all()
    stream.set_training(False)
    assert (stream.observation(.05)["actor_scan_ready"] == 0).all()
    stream.capture(torch.arange(2), ranges, state, .05, False)
    assert (stream.scan[:, 1] == 1).all() and (stream.state == 0).all()


def test_repeat_holds_state_and_increases_age():
    stream = make_stream(noise_enabled=True, repeat_prob=1., dropout_prob=0.)
    capture(stream, 0., 2.)
    initial = stream.scan.clone()
    capture(stream, .1, 10.)
    torch.testing.assert_close(stream.scan, initial)
    torch.testing.assert_close(stream.observation(.1)["actor_scan_age"], torch.full((2, 1), .1))
    assert (stream.observation(.1)["actor_scan_id"] == 1).all()


def augmented_stream(batch=2, **overrides):
    cfg = dict(horizontal_bins=2, vertical_bins=2, max_range=20., min_range=.1,
               frequency_hz=10., latency_frames=0, noise_enabled=True, seed=41,
               range_noise_std=0., frame_bias_std=0., dropout_prob=0., repeat_prob=0.,
               goal_noise_std=0., velocity_noise_std=0., angular_velocity_noise_std=0.,
               episode_noise_scale=[1., 1.], velocity_bias_std=.02,
               angular_velocity_bias_std=.005, state_bias_tau_seconds=2.,
               burst_drop_prob=0., burst_drop_frames=2)
    cfg.update(overrides)
    return ActorLidarStream(cfg, batch, "cpu")


def test_correlated_bias_has_stable_variance_and_decays_with_physical_time():
    stream = augmented_stream(batch=8192)
    capture(stream, 0., 2.)
    first = stream.state_bias.clone()
    capture(stream, .1, 2.)
    adjacent = stream.state_bias.clone()
    capture(stream, 4.1, 2.)
    later = stream.state_bias
    expected_std = torch.tensor([.02] * 3 + [.005] * 3)
    for sample in (first, adjacent, later):
        torch.testing.assert_close(sample.std(0), expected_std, rtol=.05, atol=0)
    def correlation(a, b):
        return torch.corrcoef(torch.stack((a[:, 0], b[:, 0])))[0, 1]
    assert abs(float(correlation(first, adjacent)) - math.exp(-.1 / 2.)) < .03
    assert abs(float(correlation(adjacent, later)) - math.exp(-4. / 2.)) < .04
    # Velocity/gyro bias is not an inconsistent pose/goal perturbation.
    torch.testing.assert_close(stream.state[:, :3], torch.full((8192, 3), 2.))
    torch.testing.assert_close(stream.state[:, 9:], torch.full((8192, 5), 2.))


def test_episode_scale_is_per_environment_persistent_and_reset_is_local():
    stream = augmented_stream(batch=32, episode_noise_scale=[.5, 1.25])
    capture(stream, 0., 2.)
    original_scale = stream.noise_scale.clone()
    assert (original_scale >= .5).all() and (original_scale <= 1.25).all()
    assert original_scale.unique().numel() > 1
    capture(stream, .1, 2.)
    torch.testing.assert_close(stream.noise_scale, original_scale, atol=0, rtol=0)
    other_bias = stream.state_bias[1:].clone()
    other_stamp = stream.bias_stamp[1:].clone()
    stream.burst_remaining[:] = 1
    stream.reset(torch.tensor([0]))
    assert not stream.state_bias[0].any() and stream.bias_stamp[0] == -1
    assert stream.noise_scale[0] == 1 and stream.burst_remaining[0] == 0
    assert (stream.burst_remaining[1:] == 1).all()
    # Only reset env is due; no time/noise changes leak into the other envs.
    capture(stream, .12, 3.)
    assert stream.noise_scale[0] != original_scale[0]
    torch.testing.assert_close(stream.noise_scale[1:], original_scale[1:], atol=0, rtol=0)
    torch.testing.assert_close(stream.state_bias[1:], other_bias, atol=0, rtol=0)
    torch.testing.assert_close(stream.bias_stamp[1:], other_stamp, atol=0, rtol=0)


def test_scale_controls_gaussian_amplitudes_without_touching_source_or_global_rng():
    kwargs = dict(range_noise_std=.02, frame_bias_std=.005, goal_noise_std=.02,
                  velocity_noise_std=.03, angular_velocity_noise_std=.01)
    full = augmented_stream(**kwargs)
    half = augmented_stream(episode_noise_scale=[.5, .5], **kwargs)
    rng = torch.random.get_rng_state().clone()
    ranges, states = torch.full((2, 4), 5.), torch.ones(2, 14)
    for stream in (full, half):
        stream.capture(torch.arange(2), ranges, states, 0., True)
    torch.testing.assert_close(half.scan[:, 0] - .25, (full.scan[:, 0] - .25) * .5, atol=5e-8, rtol=1e-4)
    torch.testing.assert_close(half.state - 1, (full.state - 1) * .5, atol=1e-7, rtol=1e-4)
    assert (ranges == 5).all() and (states == 1).all()
    assert torch.equal(rng, torch.random.get_rng_state())
    snapshot = (full.state_bias.clone(), full.noise_scale.clone(), full.generator.get_state().clone())
    full.observation(.05)
    full.observation(.06)
    for old, new in zip(snapshot, (full.state_bias, full.noise_scale, full.generator.get_state())):
        torch.testing.assert_close(old, new, atol=0, rtol=0)


def test_burst_holds_delayed_scan_state_and_id_then_recovers_without_backlog():
    stream = augmented_stream(latency_frames=1, velocity_bias_std=0., angular_velocity_bias_std=0.,
                              burst_drop_prob=1.)
    capture(stream, 0., 2.)
    assert not stream.observation(0.)["actor_scan_ready"].any()
    capture(stream, .1, 4.)
    assert (stream.frame_id == 1).all()  # First delivery is exempt.
    capture(stream, .2, 6.)
    assert (stream.burst_remaining == 1).all()
    stream.cfg["burst_drop_prob"] = 0.  # Prevent a new burst; existing burst must finish.
    capture(stream, .3, 8.)
    assert not stream.burst_remaining.any()
    assert (stream.frame_id == 1).all() and (stream.state == 2.).all()
    torch.testing.assert_close(stream.scan[:, 0], torch.full((2, 2, 2), .1))
    torch.testing.assert_close(stream.observation(.3)["actor_scan_age"], torch.full((2, 1), .3))
    capture(stream, .4, 10.)
    assert (stream.frame_id == 2).all() and (stream.state == 8.).all()
    torch.testing.assert_close(stream.scan[:, 0], torch.full((2, 2, 2), .4))
    torch.testing.assert_close(stream.observation(.4)["actor_scan_age"], torch.full((2, 1), .1))


def test_augmentation_mode_switch_flushes_bias_scale_and_outage():
    stream = augmented_stream(episode_noise_scale=[.5, 1.25], burst_drop_prob=1.)
    stream.set_training(True)
    capture(stream, 0., 2.)
    capture(stream, .1, 3.)
    assert stream.state_bias.abs().sum() > 0 and stream.burst_remaining.sum() > 0
    stream.set_training(False)
    assert not stream.state_bias.any() and not stream.burst_remaining.any()
    assert (stream.bias_stamp == -1).all() and (stream.noise_scale == 1).all()
    rng = stream.generator.get_state().clone()
    capture(stream, .12, 4., training=False)
    assert (stream.state == 4).all()
    torch.testing.assert_close(stream.scan[:, 0], torch.full((2, 2, 2), .2))
    assert torch.equal(rng, stream.generator.get_state())
    stream.set_training(True)
    capture(stream, .13, 5.)
    assert stream.state_bias.abs().sum() > 0
    assert (stream.frame_id == 1).all()


def test_noise_can_be_enabled_in_evaluation_for_robustness_comparison():
    stream = augmented_stream(train_only=False, burst_drop_prob=1.)
    stream.set_training(False)
    capture(stream, 0., 2., training=False)
    assert stream.state_bias.abs().sum() > 0
    capture(stream, .1, 3., training=False)
    assert (stream.frame_id == 1).all() and (stream.burst_remaining == 1).all()


def test_body_state_has_only_ego_and_goal_information():
    root = torch.zeros(1, 13)
    root[:, 3] = 1
    root[:, 7] = 2
    state = actor_body_state(root, torch.tensor([[3., 4, 5]]), torch.tensor([[1., 0, 0]]))
    torch.testing.assert_close(state, torch.tensor([[3., 4, 5, 2, 0, 0, 0, 0, 0, 0, 0, -1, 1, 0]]))


def env_method(name):
    tree = ast.parse((SCRIPTS / "env.py").read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "NavigationEnv")
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == name)
    namespace = dict(torch=torch, rotate_vectors=rotate_vectors, TensorDictBase=object,
                     dynamic_first_returns=dynamic_first_returns, actor_body_state=actor_body_state)
    exec(compile(ast.Module(body=[method], type_ignores=[]), "env.py", "exec"), namespace)
    return namespace[name]


def test_control_clock_includes_physics_substeps():
    legacy_updates = []
    env = SimpleNamespace(cfg=SimpleNamespace(env_dyn=SimpleNamespace(num_obstacles=0)),
        lidar=SimpleNamespace(update=legacy_updates.append), dt=.016, substeps=3,
        actor_lidar_enabled=True, actor_sensor_time=0.)
    env_method("_post_sim_step")(env, None)
    assert env.actor_sensor_time == pytest.approx(.048)
    assert legacy_updates == [.016]  # Preserve existing legacy sensor timing.


def test_adapter_rotates_mount_and_rays_with_full_attitude():
    # A 90-degree roll rotates body +Y rays to world +Z, and a +Z mount to -Y.
    q = torch.tensor([[math.sqrt(.5), math.sqrt(.5), 0, 0]]).repeat(2, 1)
    origins = torch.tensor([[0., -.1, 0]]).repeat(2, 1)
    rays_body = torch.tensor([[[0., 1, 0]]]).expand(2, 4, 3).clone()
    rays_world = rotate_vectors(q[:, None], rays_body)
    sensor = SimpleNamespace(ray_directions=rays_body,
        ray_starts=torch.tensor([[[0., 0, .1]]]).expand(2, 4, 3).clone(),
        data=SimpleNamespace(pos_w=torch.zeros(2, 3), quat_w=q,
                             ray_hits_w=origins[:, None] + rays_world * 6),
        update=lambda *args, **kwargs: None)
    root = torch.zeros(2, 1, 13)
    root[:, 0, 3:7] = q
    env = SimpleNamespace(clean_critic_lidar=False, num_envs=2, actor_lidar_stream=make_stream(), actor_sensor_time=0., training=False,
        actor_lidar_sensor=sensor, cfg=SimpleNamespace(env_dyn=SimpleNamespace(num_obstacles=2)),
        dyn_obs_state=torch.tensor([[0., -.1, 3.], [30., 0, 0]]), dyn_obs_size=torch.ones(2, 3),
        device="cpu", root_state=root, target_pos=torch.zeros(2, 1, 3),
        target_dir=torch.tensor([[[1., 0, 0]]]).repeat(2, 1, 1))
    obs = env_method("_compute_actor_sensor_observation")(env)
    torch.testing.assert_close(obs["actor_lidar"][:, 0], torch.full((2, 2, 2), 2.5 / 20))
    torch.testing.assert_close(obs["actor_state"][:, 9:12], torch.tensor([[0., -1, 0]]).repeat(2, 1), atol=1e-6, rtol=0)


def test_real_env_adapter_occlusion_motion_and_legacy_buffer_isolation():
    # Execute the actual adapter, without importing Isaac or duplicating its logic.
    adapter = env_method("_compute_actor_sensor_observation")
    ray = torch.tensor([[[1., 0, 0]]]).expand(2, 4, 3).clone()
    data = SimpleNamespace(pos_w=torch.zeros(2, 3), quat_w=torch.tensor([[1., 0, 0, 0]]).repeat(2, 1),
                           ray_hits_w=ray * torch.tensor([1., 10.])[:, None, None])
    sensor = SimpleNamespace(data=data, ray_starts=torch.zeros_like(ray), ray_directions=ray,
                             update=lambda *args, **kwargs: None)
    root = torch.zeros(2, 1, 13)
    root[:, :, 3] = 1
    env = SimpleNamespace(clean_critic_lidar=False, num_envs=2, actor_lidar_stream=make_stream(), actor_sensor_time=0., training=False,
        actor_lidar_sensor=sensor, cfg=SimpleNamespace(env_dyn=SimpleNamespace(num_obstacles=2)),
        dyn_obs_state=torch.tensor([[3., 0, 0], [30., 0, 0]]), dyn_obs_size=torch.ones(2, 3),
        device="cpu", root_state=root, target_pos=torch.zeros(2, 1, 3),
        target_dir=torch.tensor([[[1., 0, 0]]]).repeat(2, 1, 1), lidar_scan_clean=torch.randn(2, 1, 36, 4))
    old = env.lidar_scan_clean.clone()
    obs = adapter(env)
    # env0 wall at1 occludes moving box at2.5; env1 box occludes wall at10.
    torch.testing.assert_close(obs["actor_lidar"][:, 0, 0, 0], torch.tensor([.05, .125]))
    env.dyn_obs_state[0, 0] = 5
    env.actor_sensor_time = .1
    obs = adapter(env)
    torch.testing.assert_close(obs["actor_lidar"][:, 0, 0, 0], torch.tensor([.05, .225]))
    # The privileged scan follows movement between Actor captures.
    env.clean_critic_lidar = True
    env.actor_sensor_time += .02
    env.dyn_obs_state[0, 0] = 7
    current = adapter(env)
    torch.testing.assert_close(current["actor_scan_id"], obs["actor_scan_id"])
    torch.testing.assert_close(current["actor_lidar"], obs["actor_lidar"])
    torch.testing.assert_close(current["critic_lidar"][:, 0, 0, 0], torch.tensor([.05, .325]))
    torch.testing.assert_close(env.lidar_scan_clean, old)


@pytest.mark.parametrize("config", [{"frequency_hz": 0}, {"latency_frames": -1},
                                    {"dropout_prob": 1.1}, {"velocity_noise_std": -1},
                                    {"max_range": float("inf")}, {"horizontal_bins": 2.5},
                                    {"vertical_fov": [52, -7]}, {"mount_position": [0, 0]},
                                    {"range_noise_std": float("nan")}, {"velocity_bias_std": -.01},
                                    {"angular_velocity_bias_std": float("inf")},
                                    {"state_bias_tau_seconds": 0}, {"state_bias_tau_seconds": float("nan")},
                                    {"episode_noise_scale": [1.25, .5]}, {"episode_noise_scale": [-.5, 1.]},
                                    {"episode_noise_scale": [1., float("nan")]},
                                    {"burst_drop_prob": 1.1}, {"burst_drop_frames": 0},
                                    {"burst_drop_frames": 2.5}])
def test_invalid_configuration_rejected(config):
    with pytest.raises(ValueError):
        make_stream(**config)
