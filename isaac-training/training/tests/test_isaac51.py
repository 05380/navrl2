"""5.1 bridge tests with real Warp, TorchRL, controller and PPO, no Kit."""
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch
from hydra import compose, initialize_config_dir

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from isaac_runtime import backend, close_simulation


def test_auto_and_explicit_backend(monkeypatch):
    monkeypatch.delenv("NAVRL_ISAAC", raising=False)
    monkeypatch.setattr("isaac_runtime.discover", lambda name: None)
    assert backend() == "legacy"
    monkeypatch.setattr("isaac_runtime.discover", lambda name: object())
    assert backend() == "5.1"
    monkeypatch.setenv("NAVRL_ISAAC", "legacy")
    assert backend() == "legacy"


@pytest.mark.parametrize("backend_name", ["5.1", "legacy"])
def test_close_preserves_failure_status(monkeypatch, capsys, backend_name):
    monkeypatch.setenv("NAVRL_ISAAC", backend_name)
    calls = []
    app = SimpleNamespace(app=SimpleNamespace(post_uncancellable_quit=calls.append),
                        close=lambda: calls.append("close"))
    close_simulation(app)
    assert calls == ["close"]
    calls.clear()
    with pytest.raises(RuntimeError, match="startup failed"):
        try:
            raise RuntimeError("startup failed")
        finally:
            close_simulation(app)
    if backend_name == "5.1":
        assert calls == [1, "close"]
        assert "RuntimeError: startup failed" in capsys.readouterr().err
    else:
        assert calls == ["close"]


@pytest.fixture
def bridge(monkeypatch, tmp_path):
    wp = pytest.importorskip("warp")
    pytest.importorskip("trimesh")
    pytest.importorskip("tqdm")
    monkeypatch.setenv("NAVRL_ISAAC", "5.1")
    if not wp.config.kernel_cache_dir:
        monkeypatch.setattr(wp.config, "kernel_cache_dir", str(tmp_path))
    from isaac_runtime import prepare_paths
    prepare_paths()
    import isaac51
    return isaac51


@pytest.mark.parametrize("render_dt", [.016, 1 / 62])
def test_time_codes_are_aligned_before_physx_reset(bridge, render_dt):
    calls = []
    sim = SimpleNamespace(
        get_physics_dt=lambda: 1 / 62, get_rendering_dt=lambda: render_dt,
        set_simulation_dt=lambda *, rendering_dt: calls.append(("render", rendering_dt)),
        reset=lambda: calls.append("reset"), physics_sim_view=SimpleNamespace(is_valid=True),
    )
    env = SimpleNamespace(sim=sim, substeps=1)
    bridge.IsaacEnv._reset_simulation(env)
    assert env.dt == 1 / 62
    assert calls == ([("render", env.dt), "reset"] if render_dt != env.dt else ["reset"])


@pytest.mark.parametrize("view", [None, SimpleNamespace(is_valid=False)])
def test_invalid_physx_view_fails_before_drone_initialization(bridge, view):
    sim = SimpleNamespace(get_physics_dt=lambda: .02, get_rendering_dt=lambda: .02,
                reset=lambda: None, physics_sim_view=view)
    with pytest.raises(RuntimeError, match="PhysX simulation view is invalid"):
        bridge.IsaacEnv._reset_simulation(SimpleNamespace(sim=sim, substeps=1))


class View:
    """A PhysX tensor interface double. Deliberately permute links and joints."""
    def __init__(self, count):
        self.count = count
        self.shared_metatype = SimpleNamespace(
            fixed_base=False, dof_count=4, link_count=5,
            link_names=["base_link", "rotor_2", "rotor_1", "rotor_3", "rotor_0"],
            dof_names=[f"rotor_{i}_joint" for i in (3, 1, 0, 2)])
        self.vel = torch.zeros(count, 6)
        self.pose = torch.zeros(count, 7)
        self.pose[:, -1] = 1.
        self.joint_speed = torch.zeros(count, 4)

    def get_root_transforms(self):
        return self.pose

    def get_root_velocities(self):
        return self.vel

    def get_masses(self):
        return torch.tensor([[.68, .009, .009, .009, .009]]).repeat(self.count, 1)

    def set_root_transforms(self, value, ids):
        self.pose[ids] = value[ids]

    def set_root_velocities(self, value, ids):
        self.vel[ids] = value[ids]

    def set_dof_velocities(self, value, ids):
        self.joint_speed[ids] = value[ids]

    def apply_forces_and_torques_at_position(self, force_data, torque_data, position_data, indices, is_global):
        assert not is_global and position_data is None
        self.force = force_data.view(self.count, 5, 3).clone()
        self.torque = torque_data.view(self.count, 5, 3).clone()
        assert torch.isfinite(self.force).all() and torch.isfinite(self.torque).all()


def attach(env, bridge):
    view = View(env.num_envs)
    env.sim = SimpleNamespace(physics_sim_view=SimpleNamespace(
        create_articulation_view=lambda path: view, flush=lambda: None,
        update_articulations_kinematic=lambda: None), step=lambda **kwargs: None)
    env.drone = bridge.Hummingbird(env)
    return view


def test_hummingbird_usd_reference_and_joint_paths(bridge):
    pytest.importorskip("pxr")
    from pxr import Usd, UsdPhysics, UsdGeom
    stage = Usd.Stage.CreateInMemory()
    root, body = bridge.reference_hummingbird(stage)
    assert not root.HasAPI(UsdPhysics.ArticulationRootAPI)
    assert body.HasAPI(UsdPhysics.ArticulationRootAPI)
    pose = UsdGeom.Xformable(body).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    assert tuple(pose.ExtractTranslation()) == (0., 0., 2.)
    for i in range(4):
        joint = UsdPhysics.RevoluteJoint(body.GetChild(f"rotor_{i}_joint"))
        assert joint.GetBody0Rel().GetTargets() == [body.GetPath()]
        assert joint.GetBody1Rel().GetTargets() == [root.GetChild(f"rotor_{i}").GetPath()]


def test_rotor_order_and_partial_reset(bridge):
    env = SimpleNamespace(dt=.016, device=torch.device("cpu"), num_envs=2,
                          cfg=SimpleNamespace(drone=SimpleNamespace(model_name="hummingbird")))
    view = attach(env, bridge)
    drone = env.drone
    drone.initialize()
    drone._reset_idx(torch.arange(2), True)
    drone.apply_action(torch.tensor([[[1., -1., -1., -1.]], [[-1., 1., -1., -1.]]]))
    assert view.force[:, :, 2].argmax(-1).tolist() == [4, 2]
    assert view.joint_speed.abs().argmax(-1).tolist() == [2, 1]
    assert view.torque[0, 0, 2] > 0 > view.torque[1, 0, 2]
    before = drone.rotors.throttle[0].clone()
    ids = torch.tensor([1])
    drone._reset_idx(ids, True)
    drone.set_world_poses(torch.ones(1, 1, 3), torch.tensor([[[.5, .5, -.5, -.5]]]), ids)
    assert view.pose[1].tolist() == [1., 1., 1., .5, -.5, -.5, .5]
    assert drone.get_state()[1, 0, :7].tolist() == [1., 1., 1., .5, .5, -.5, -.5]
    torch.testing.assert_close(drone.rotors.throttle[0], before)
    assert view.pose[0].tolist() == [0., 0., 0., 0., 0., 0., 1.]


def test_warp_first_return_and_rotated_mount(bridge):
    import trimesh
    from isaac51_lidar import TerrainLidar, warp_mesh
    obstacle = trimesh.creation.box(extents=(1., .2, 1.))
    obstacle.apply_translation([0., 2., 0.])
    env = SimpleNamespace(num_envs=1, device="cpu", lidar_hbeams=4, lidar_vbeams=1,
        lidar_vfov=(0., 0.), lidar_range=4., terrain_mesh=warp_mesh(obstacle, "cpu"),
        actor_lidar_stream=SimpleNamespace(h=4, v=1, max_range=20.),
        actor_lidar_cfg=SimpleNamespace(mount_position=(.1, 0., 0.), vertical_fov=(0., 0.)),
        root_state=torch.tensor([[[0., 0., 0., 2**-.5, 0., 0., 2**-.5]]]))
    critic = TerrainLidar(env)
    actor = TerrainLidar(env, actor=True)
    for sensor in (critic, actor):
        sensor.update(0, force_recompute=True)
    assert critic.data.ray_hits_w[0, 0, 1].item() == pytest.approx(1.9, abs=1e-5)
    assert actor.data.ray_hits_w[0, 2, 1].item() == pytest.approx(1.9, abs=1e-5)
    assert actor.data.ray_hits_w[0, 0, 1] < -20


def test_real_env_collector_and_ppo_without_kit(bridge, monkeypatch):
    import numpy as np
    from env import NavigationEnv
    from omni_drones.controllers import LeePositionController
    from omni_drones.utils.torchrl import SyncDataCollector
    from omni_drones.utils.torchrl.transforms import VelController
    from torchrl.envs.transforms import Compose, TransformedEnv
    from ppo import PPO
    from smoke_actor import run_smoke_checks
    from utils import evaluate

    def cpu_scene(self):
        attach(self, bridge)
        self._design_scene()

    def install(self, meshes, origin):
        self.terrain_mesh = bridge.warp_mesh(bridge.world_mesh(meshes, origin), self.device)

    monkeypatch.setattr(bridge.IsaacEnv, "_create_scene", cpu_scene)
    monkeypatch.setattr(bridge.IsaacEnv, "install_terrain", install)
    np.random.seed(21)
    torch.manual_seed(21)
    with initialize_config_dir(config_dir=str(SCRIPTS.parent / "cfg"), version_base=None):
        cfg = compose(config_name="smoke_actor", overrides=[
            "device=cpu", "sim.device=cpu", "env_dyn.num_obstacles=8", "env.num_obstacles=4",
            "env.wall_style=1", "viewer.record_video=false", "env.max_episode_length=18",
            "algo.training_frame_num=24", "algo.actor.recurrent.sequence_length=12"])
    base = NavigationEnv(cfg)
    controller = LeePositionController(9.81, base.drone.params)
    env = TransformedEnv(base, Compose(VelController(controller, yaw_control=False))).train()
    policy = PPO(cfg.algo, env.observation_spec, env.action_spec, cfg.device,
                 step_dt=base.dt, actor_sensor_cfg=cfg.sensor.actor_lidar)
    collector = SyncDataCollector(env, policy, frames_per_batch=48, total_frames=144,
                                  device="cpu", return_same_td=True)
    try:
        report = run_smoke_checks(policy, collector)
        assert report["status"] == "passed"
        info = evaluate(env, policy, cfg, seed=0, eval_task_mode="opposite_crossing")
        assert "eval/success_rate" in info and "recording" not in info
        assert base.training
        collector.reset()
        collector.policy.reset_memory()
        policy.reset_memory()
        data = collector.rollout()
        assert data["agents", "observation", "actor_is_init"][:, 0].all()
    finally:
        collector.shutdown()
