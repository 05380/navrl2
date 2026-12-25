"""Isaac Sim 5.1 backend for NavRL's Hummingbird task.

Use Kit's PhysX tensor view directly. No legacy OmniDrones robot/view classes
or Orbit extensions are imported. Kit-only imports are local to scene setup.
"""
import math

import numpy as np
import torch
import yaml
from omegaconf import OmegaConf
from torchrl.data import BoundedTensorSpec
from torchrl.envs import EnvBase

from omni_drones.actuators.rotor_group import RotorGroup
from isaac_runtime import ASSETS
from isaac51_lidar import warp_mesh, world_mesh

ROOT = "/World/envs/env_0/Hummingbird_0"


def reference_hummingbird(stage):
    from pxr import UsdPhysics, UsdGeom, Gf
    root = UsdGeom.Xform.Define(stage, ROOT).GetPrim()
    root.GetReferences().AddReference((ASSETS / "hummingbird.usd").as_posix())
    body = stage.GetPrimAtPath(ROOT + "/base_link")
    if not body or not body.HasAPI(UsdPhysics.RigidBodyAPI):
        raise RuntimeError("Cannot compose Hummingbird USD base_link. Check the bundled USD asset.")
    # The 2023 asset declares the articulation on its parent Xform. Author the
    # floating root explicitly on the base body in this session's stage only.
    root.RemoveAPI(UsdPhysics.ArticulationRootAPI)
    UsdPhysics.ArticulationRootAPI.Apply(body)
    # The USD uses an orient op. XformCommonAPI cannot edit this op stack.
    if not root.GetAttribute("xformOp:translate").Set(Gf.Vec3d(0, 0, 2)):
        raise RuntimeError("Cannot set Hummingbird spawn translation.")
    return root, body


def spawn_hummingbird(stage):
    from pxr import UsdPhysics, PhysxSchema, Usd
    root, body = reference_hummingbird(stage)
    articulation = PhysxSchema.PhysxArticulationAPI.Apply(body)
    articulation.CreateEnabledSelfCollisionsAttr(False)
    articulation.CreateSolverPositionIterationCountAttr(4)
    articulation.CreateSolverVelocityIterationCountAttr(0)
    for prim in Usd.PrimRange(root):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            rigid = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
            rigid.CreateLinearDampingAttr(0.2)
            rigid.CreateAngularDampingAttr(0.2)
            rigid.CreateMaxLinearVelocityAttr(1000.)
            rigid.CreateMaxAngularVelocityAttr(math.degrees(1000.))
            rigid.CreateMaxDepenetrationVelocityAttr(10.)
            rigid.CreateEnableGyroscopicForcesAttr(True)
            rigid.CreateDisableGravityAttr(False)


class Hummingbird:
    n = 1

    def __init__(self, env):
        if env.cfg.drone.model_name.lower() != "hummingbird":
            raise ValueError("The 5.1 backend supports the project's Hummingbird USD only.")
        self.env = env
        with (ASSETS / "hummingbird.yaml").open(encoding="utf-8") as cfg:
            self.params = yaml.safe_load(cfg)
        self.action_spec = BoundedTensorSpec(-1., 1., (4,), device=env.device)

    def initialize(self):
        env = self.env
        self.view = env.sim.physics_sim_view.create_articulation_view(
            "/World/envs/env_*/Hummingbird_0/base_link")
        if self.view.count != env.num_envs:
            raise RuntimeError(f"PhysX resolved {self.view.count} drones, expected {env.num_envs}.")
        meta = self.view.shared_metatype
        if meta.fixed_base or meta.dof_count != 4 or meta.link_count != 5:
            raise RuntimeError(f"Unexpected Hummingbird articulation: {meta.link_names}, {meta.dof_names}")
        self.base = meta.link_names.index("base_link")
        # PhysX link order need not match the order in the controller YAML.
        self.rotor_ids = [meta.link_names.index(f"rotor_{i}") for i in range(4)]
        self.joint_ids = [meta.dof_names.index(f"rotor_{i}_joint") for i in range(4)]
        self.indices = torch.arange(env.num_envs, dtype=torch.int32, device=env.device)
        rc = self.params["rotor_configuration"]
        self.rotors = RotorGroup(rc, env.dt).to(env.device)
        # The original vmap had a separate state per vehicle. Broadcast only the
        # constant parameters, never the mutable motor speeds.
        self.rotors.throttle = torch.nn.Parameter(
            torch.zeros(env.num_envs, 4, device=env.device), requires_grad=False)
        self.max_speed = torch.as_tensor(rc["max_rotation_velocities"], device=env.device)
        mass = self.view.get_masses().to(env.device).reshape(env.num_envs, 5)
        self.initial_throttle = (mass[:, self.base:self.base+1] * 9.81 / self.rotors.KF.sum()).sqrt()
        self.forces = torch.zeros(env.num_envs, 5, 3, device=env.device)
        self.torques = torch.zeros_like(self.forces)
        self.joint_speed = torch.zeros_like(self.rotors.throttle)
        if self.view.get_root_transforms().device != env.device:
            raise RuntimeError("PhysX and policy tensors are on different devices. Check GPU physics settings.")

    def _reset_idx(self, ids, train):
        self.rotors.throttle[ids] = self.initial_throttle[ids]
        self.joint_speed[ids] = 0
        self.view.set_dof_velocities(self.joint_speed, ids.int())

    def set_world_poses(self, pos, quat, ids):
        # Indexed PhysX setters expect a full buffer, even for a partial reset.
        poses = self.view.get_root_transforms().clone()
        poses[ids, :3] = pos[:, 0]
        poses[ids, 3:] = quat[:, 0].roll(-1, -1)  # wxyz -> xyzw
        self.view.set_root_transforms(poses, ids.int())

    def set_velocities(self, velocities, ids):
        current = self.view.get_root_velocities().clone()
        current[ids] = velocities[:, 0]
        self.view.set_root_velocities(current, ids.int())

    def get_velocities(self):
        return self.view.get_root_velocities().unsqueeze(1)

    def get_state(self, env_frame=False):
        pose = self.view.get_root_transforms()
        self.pos = pose[:, None, :3]
        self.vel_w = self.get_velocities()
        return torch.cat((self.pos, pose[:, None, 3:].roll(1, -1), self.vel_w), -1)

    def apply_action(self, actions):
        thrust, moment = self.rotors(actions.reshape(self.env.num_envs, 4))
        self.joint_speed[:, self.joint_ids] = self.rotors.throttle * self.rotors.directions * self.max_speed
        self.view.set_dof_velocities(self.joint_speed, self.indices)
        # Local +Z on each real rotor supplies thrust and lever arm. The yaw
        # reaction acts around base +Z, parallel to the four revolute axes.
        self.forces[:, self.rotor_ids, 2] = thrust
        self.torques[:, self.base, 2] = moment.sum(-1)
        self.view.apply_forces_and_torques_at_position(
            force_data=self.forces.reshape(-1, 3), torque_data=self.torques.reshape(-1, 3),
            position_data=None, indices=self.indices, is_global=False)


def author_terrain(stage, mesh):
    from pxr import UsdGeom, UsdPhysics, Vt
    field = UsdGeom.Mesh.Define(stage, "/World/ground")
    field.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(mesh.vertices, dtype=np.float32)))
    field.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.asarray(mesh.faces, dtype=np.int32).reshape(-1)))
    field.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(mesh.faces), 3, dtype=np.int32)))
    field.CreateSubdivisionSchemeAttr("none")
    field.CreateDisplayColorAttr([(0.4, 0.45, 0.5)])
    UsdPhysics.CollisionAPI.Apply(field.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(field.GetPrim()).CreateApproximationAttr("none")


class IsaacEnv(EnvBase):
    def __init__(self, cfg, headless):
        super().__init__(device=cfg.sim.device, batch_size=[cfg.env.num_envs], run_type_checks=False)
        self.cfg = cfg
        self.num_envs = cfg.env.num_envs
        self.max_episode_length = cfg.env.max_episode_length
        self.substeps = cfg.sim.substeps
        self.dt = float(cfg.sim.dt)
        self.enable_render(not headless)
        self._visuals = []
        self._create_scene()
        self.progress_buf = torch.zeros(self.num_envs, device=self.device)
        self._set_specs()

    def _create_scene(self):
        from isaacsim.core.api import SimulationContext
        from isaacsim.core.cloner import GridCloner
        from isaacsim.core.utils.stage import get_current_stage
        from pxr import UsdGeom, UsdLux

        params = OmegaConf.to_container(self.cfg.sim, resolve=True)
        params["use_fabric"] = params.pop("use_flatcache", True)
        # NavRL steps multiple times explicitly; don't apply substeps twice.
        params.pop("substeps", None)
        self.sim = SimulationContext(physics_dt=self.dt, rendering_dt=self.dt,
            stage_units_in_meters=1., backend="torch", device=str(self.device), sim_params=params)
        self.stage = get_current_stage()
        cloner = GridCloner(spacing=float(self.cfg.env.env_spacing))
        cloner.define_base_env("/World/envs")
        UsdGeom.Xform.Define(self.stage, "/World/envs/env_0")
        self.drone = Hummingbird(self)
        spawn_hummingbird(self.stage)
        UsdLux.DomeLight.Define(self.stage, "/World/skyLight").CreateIntensityAttr(1000.)
        self._design_scene()
        paths = cloner.generate_paths("/World/envs/env", self.num_envs)
        cloner.clone(source_prim_path="/World/envs/env_0", prim_paths=paths,
                     replicate_physics=bool(self.cfg.sim.replicate_physics))
        cloner.filter_collisions("/physicsScene", "/World/collisions",
                                 prim_paths=paths, global_paths=["/World/ground"])
        if not self.cfg.headless:
            from isaacsim.core.utils.viewports import set_camera_view
            set_camera_view(eye=list(self.cfg.viewer.eye), target=list(self.cfg.viewer.lookat))
        if self.cfg.viewer.record_video:
            import omni.replicator.core as rep
            camera = rep.create.camera(position=tuple(self.cfg.viewer.eye), look_at=tuple(self.cfg.viewer.lookat))
            self._product = rep.create.render_product(camera, tuple(self.cfg.viewer.resolution))
            self._rgb = rep.AnnotatorRegistry.get_annotator("rgb", device="cpu")
            self._rgb.attach([self._product])
        self._reset_simulation()
        
    def _reset_simulation(self):



        self.dt = float(self.sim.get_physics_dt())
        if not math.isfinite(self.dt) or self.dt <= 0:
            raise RuntimeError("PhysX returned an invalid timestep.")
        if not math.isclose(self.dt, self.sim.get_rendering_dt(), rel_tol=1e-5):
            self.sim.set_simulation_dt(rendering_dt=self.dt)
        self.sim.reset()
        view=self.sim.physics_sim_view
        if view is None or not view.is_valid:
            raise RuntimeError("PhysX simulation view is invalid after reset.Check the Kit physics log.")
        print(f"[NavRL] PhysX dt = {self.dt:.8f}s, control dt = {self.dt * self.substeps:.8f}s")

    def install_terrain(self, meshes, origin):
        mesh = world_mesh(meshes, origin)
        author_terrain(self.stage, mesh)
        self.terrain_mesh = warp_mesh(mesh, self.device)

    def add_visuals(self, count, width, height, cylinder):
        # Moving obstacles were collision-disabled in Orbit. Their state tensor
        # remains authoritative for first returns, reward and termination.
        if self.cfg.headless and not self.cfg.viewer.record_video:
            return
        from pxr import UsdGeom
        for _ in range(count):
            path = f"/World/obstacles/obj_{len(self._visuals)}"
            if cylinder:
                shape = UsdGeom.Cylinder.Define(self.stage, path)
                shape.CreateRadiusAttr(width / 2)
                shape.CreateHeightAttr(height)
            else:
                shape = UsdGeom.Cube.Define(self.stage, path)
                shape.CreateSizeAttr(1.)
            shape.CreateDisplayColorAttr([(0., 1., 0.)])
            self._visuals.append(shape.AddTranslateOp())
            if not cylinder:
                shape.AddScaleOp().Set((width, width, height))

    def enable_render(self, enable=True):
        self._render_enabled = bool(enable)

    def _should_render(self, substep):
        return self._render_enabled

    def render(self, mode="human"):
        if mode == "human":
            return None
        if mode != "rgb_array" or not hasattr(self, "_rgb"):
            raise RuntimeError("Set viewer.record_video=true to create the Isaac 5.1 RGB camera.")
        image = self._rgb.get_data()
        if image is None or image.size == 0:
            raise RuntimeError("No RGB frames from Kit. Check RTX or use viewer.record_video=false.")
        return np.asarray(image)[..., :3].copy()

    def _set_seed(self, seed):
        torch.manual_seed(seed)
        return seed

    def _reset(self, tensordict=None, **kwargs):
        mask = tensordict.get("_reset", None) if tensordict is not None else None
        ids = (torch.arange(self.num_envs, device=self.device) if mask is None
               else mask.reshape(self.num_envs).nonzero().flatten())
        if ids.numel():
            self._reset_idx(ids)
            self.sim.physics_sim_view.update_articulations_kinematic()
            self.progress_buf[ids] = 0
        return self._compute_state_and_obs()

    def _step(self, tensordict):
        for _ in range(self.substeps):
            self._pre_sim_step(tensordict)
            if self._render_enabled and self._visuals:
                for op, pos in zip(self._visuals, self.dyn_obs_state[:, :3].tolist()):
                    op.Set(tuple(pos))
            self.sim.step(render=self._render_enabled)
        self._post_sim_step(tensordict)
        self.progress_buf += 1
        return self._compute_state_and_obs().update(self._compute_reward_and_done())
