"""Isaac Sim 5.1 static terrain and batched Torch/Warp ray queries."""
from importlib.util import module_from_spec, spec_from_file_location
from types import SimpleNamespace

import numpy as np
import torch
import trimesh
import warp as wp

from actor_lidar import angular_grid, rotate_vectors
from isaac_runtime import ORBIT_GEOMETRY


# Reuse the repo's NumPy height-field conversion without importing Orbit's Kit
# extensions or its old version of Warp.
_spec = spec_from_file_location("navrl_height_field", ORBIT_GEOMETRY)
_geometry = module_from_spec(_spec)
_spec.loader.exec_module(_geometry)
convert_height_field_to_mesh = _geometry.convert_height_field_to_mesh


def world_mesh(meshes, origin, border=5.0):
    """Center the single terrain tile and add Orbit's flat perimeter at z=0."""
    x, y = map(float, origin[:2])
    ground = trimesh.util.concatenate(meshes)
    ground.apply_translation(-origin)
    tiles = [ground]
    for sign in (-1, 1):
        for cx, cy, width, depth in (
            (sign * (x + border / 2), 0, border, 2 * (y + border)),
            (0, sign * (y + border / 2), 2 * x, border),
        ):
            vertices = [(cx + a * width / 2, cy + b * depth / 2, 0.)
                        for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            tiles.append(trimesh.Trimesh(vertices, [[0, 1, 2], [0, 2, 3]], process=False))
    return trimesh.util.concatenate(tiles)


def warp_mesh(mesh, device):
    wp.init()
    result = wp.Mesh(
        points=wp.array(np.asarray(mesh.vertices, dtype=np.float32), dtype=wp.vec3, device=str(device)),
        indices=wp.array(np.asarray(mesh.faces, dtype=np.int32).reshape(-1), dtype=wp.int32, device=str(device)),
    )
    # Mesh construction may use Warp's own stream. Queries below use Torch's.
    wp.synchronize_device(str(device))
    return result


@wp.kernel
def _cast(mesh: wp.uint64, origins: wp.array(dtype=wp.vec3),
          directions: wp.array(dtype=wp.vec3), ray_count: int, limit: float,
          hits: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    origin = origins[i // ray_count]
    direction = directions[i]
    hit = wp.mesh_query_ray(mesh, origin, direction, limit)
    # A finite miss beyond sensor range keeps downstream VO math finite.
    distance = limit + 1.0
    if hit.result:
        distance = hit.t
    hits[i] = origin + direction * distance


def cast(mesh, origins, directions, limit):
    origins = origins.contiguous()
    directions = directions.contiguous()
    hits = torch.empty_like(directions)
    stream = wp.stream_from_torch(torch.cuda.current_stream(origins.device)) if origins.is_cuda else None
    wp.launch(_cast, dim=directions.numel() // 3, device=mesh.device, stream=stream, inputs=[
        mesh.id, wp.from_torch(origins, dtype=wp.vec3),
        wp.from_torch(directions.view(-1, 3), dtype=wp.vec3), directions.shape[1], float(limit),
        wp.from_torch(hits.view(-1, 3), dtype=wp.vec3),
    ])
    return hits


class TerrainLidar:
    """Read the same post-physics root pose used by the controller and Actor."""
    def __init__(self, env, actor=False):
        self.env, self.actor = env, actor
        if actor:
            cfg = env.actor_lidar_cfg
            stream = env.actor_lidar_stream
            rays = angular_grid(stream.h, stream.v, cfg.vertical_fov, env.device)
            offset = cfg.mount_position
            self.limit = stream.max_range
        else:
            # The vendored Bpearl pattern starts at +X, not the Actor's -X.
            rays = angular_grid(env.lidar_hbeams, env.lidar_vbeams, env.lidar_vfov, env.device)
            rays[:, :2].neg_()
            offset = (0., 0., 0.)
            self.limit = env.lidar_range
        self.ray_directions = rays.expand(env.num_envs, -1, -1)
        self.ray_starts = rays.new_tensor(list(offset)).expand_as(self.ray_directions)
        self.data = SimpleNamespace()

    def reset(self, env_ids):
        # Stateless. The environment resets the per-slot Actor packet stream.
        pass

    def update(self, dt, force_recompute=False):
        # The Critic calls update before get_state; defer that read until the
        # new root state is available, including immediately after reset.
        if not force_recompute:
            return
        root = self.env.root_state[:, 0]
        pos, q = root[:, :3], root[:, 3:7]
        self.data.pos_w, self.data.quat_w = pos, q
        if not self.actor:
            w, x, y, z = q.unbind(-1)
            half_yaw = .5 * torch.atan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))
            zero = torch.zeros_like(half_yaw)
            q = torch.stack((half_yaw.cos(), zero, zero, half_yaw.sin()), -1)
        origins = pos + rotate_vectors(q, self.ray_starts[:, 0])
        directions = rotate_vectors(q[:, None], self.ray_directions)
        self.data.ray_hits_w = cast(self.env.terrain_mesh, origins, directions, self.limit)
