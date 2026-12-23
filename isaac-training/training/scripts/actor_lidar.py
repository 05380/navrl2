"""Actor-only, MID-360-inspired range grid. No Isaac imports.

This is a first-return angular-grid approximation, not Livox's scan pattern.
Only geometry is used to simulate returns; obstacle descriptors never leave here.
"""
import math
import torch


def angular_grid(horizontal_bins, vertical_bins, vertical_fov, device="cpu"):
    """[H*V, 3], azimuth-major; +X forward, +Y left, +Z up."""
    az = torch.arange(horizontal_bins, device=device) * (2 * math.pi / horizontal_bins) - math.pi
    el = torch.linspace(*vertical_fov, vertical_bins, device=device) * math.pi / 180
    az, el = torch.meshgrid(az, el, indexing="ij")
    return torch.stack((el.cos() * az.cos(), el.cos() * az.sin(), el.sin()), -1).reshape(-1, 3)


def actor_ray_pattern(cfg, device):
    # BpearlPatternCfg supplies configuration storage only; replace its pattern
    # function because its angle convention differs from the explicit grid above.
    rays = angular_grid(round(360 / cfg.horizontal_res), len(cfg.vertical_ray_angles),
                        (cfg.vertical_ray_angles[0], cfg.vertical_ray_angles[-1]), device)
    return torch.zeros_like(rays), rays


def rotate_vectors(q, vectors, inverse=False):
    """Rotate with unit wxyz quaternion, supporting broadcast batch dimensions."""
    xyz = -q[..., 1:] if inverse else q[..., 1:]
    xyz, vectors = torch.broadcast_tensors(xyz, vectors)
    uv = torch.cross(xyz, vectors, dim=-1)
    return vectors + 2 * (q[..., :1] * uv + torch.cross(xyz, uv, dim=-1))


def actor_body_state(root, target, navigation_direction):
    """14 scalars: body goal/linear velocity/angular velocity/gravity, yaw cos/sin.

    No world position or obstacle truth is exported. Goal xyz is relative to the
    drone body, not to the translated LiDAR origin. yaw is relative to the fixed
    navigation frame so the eventual action head can retain the existing bridge.
    """
    q = root[:, 3:7]
    gravity = torch.zeros_like(root[:, :3])
    gravity[:, 2] = -1
    heading = rotate_vectors(q, torch.tensor([1., 0., 0.], device=root.device))
    yaw = torch.atan2(heading[:, 1], heading[:, 0])
    nav_yaw = torch.atan2(navigation_direction[:, 1], navigation_direction[:, 0])
    relative_yaw = yaw - nav_yaw
    return torch.cat((rotate_vectors(q, target - root[:, :3], inverse=True),
                      rotate_vectors(q, root[:, 7:10], inverse=True),
                      rotate_vectors(q, root[:, 10:13], inverse=True),
                      rotate_vectors(q, gravity, inverse=True),
                      relative_yaw.cos()[:, None], relative_yaw.sin()[:, None]), -1)


def dynamic_first_returns(origins, directions, centers, sizes, cylinder_mask,
                          max_range, environment_chunk=32, obstacle_chunk=16):
    """Intersect rays with this project's axis-aligned boxes and vertical cylinders.

    origins [B,3], unit directions [B,R,3]; shared world obstacles [O,3].
    Includes finite cylinder caps; origins inside a solid return the exit surface.
    No velocity, ranking, visibility oracle, or obstacle identity is returned.
    """
    result = torch.full(directions.shape[:2], float("inf"), device=directions.device)
    eps = 1e-7
    for b in range(0, origins.shape[0], environment_chunk):
        d = directions[b:b + environment_chunk, :, None, :]
        for j in range(0, centers.shape[0], obstacle_chunk):
            p = origins[b:b + environment_chunk, None, None, :] - centers[None, None, j:j + obstacle_chunk]
            half = sizes[None, None, j:j + obstacle_chunk] / 2
            parallel = d.abs() < eps
            safe_d = torch.where(parallel, torch.ones_like(d), d)
            t1, t2 = (-half - p) / safe_d, (half - p) / safe_d
            lo = torch.where(parallel, -torch.inf, torch.minimum(t1, t2)).amax(-1)
            hi = torch.where(parallel, torch.inf, torch.maximum(t1, t2)).amin(-1)
            outside = (parallel & (p.abs() > half)).any(-1)
            box = torch.where(lo >= 0, lo, hi)
            box = torch.where((hi >= lo) & (hi >= 0) & ~outside, box, torch.inf)

            a = d[..., :2].square().sum(-1)
            bb = (p[..., :2] * d[..., :2]).sum(-1)
            cc = p[..., :2].square().sum(-1) - half[..., 0].square()
            disc = bb.square() - a * cc
            root = disc.clamp_min(0).sqrt()
            t_near = (-bb - root) / a.clamp_min(eps)
            t_far = (-bb + root) / a.clamp_min(eps)
            def side_hit(t):
                z = p[..., 2] + t * d[..., 2]
                valid = (a > eps) & (disc >= 0) & (t >= 0) & (z.abs() <= half[..., 2])
                return torch.where(valid, t, torch.inf)
            cylinder = torch.minimum(side_hit(t_near), side_hit(t_far))
            for sign in (-1, 1):
                t = (sign * half[..., 2] - p[..., 2]) / safe_d[..., 2]
                xy = p[..., :2] + t[..., None] * d[..., :2]
                valid = (~parallel[..., 2]) & (t >= 0) & (xy.square().sum(-1) <= half[..., 0].square())
                cylinder = torch.minimum(cylinder, torch.where(valid, t, torch.inf))
            hits = torch.where(cylinder_mask[None, None, j:j + obstacle_chunk], cylinder, box)
            nearest = hits.amin(-1)
            result[b:b + environment_chunk] = torch.minimum(result[b:b + environment_chunk], nearest)
    return torch.where(result <= max_range, result, torch.inf)


class ActorLidarStream:
    """Acquisition clock, sensor noise and frame-latency buffer, isolated per env.

    A delayed scan carries its acquisition-time state. Reset flushes all old
    frames; until the first delayed packet arrives, range=1, validity/state=0.
    A dedicated generator avoids consuming PPO/environment's random stream.
    """
    def __init__(self, cfg, num_envs, device):
        self.cfg, self.device = cfg, torch.device(device)
        self.h = int(cfg.get("horizontal_bins", 72))
        self.v = int(cfg.get("vertical_bins", 16))
        self.max_range = float(cfg.get("max_range", 20.))
        self.min_range = float(cfg.get("min_range", .1))
        frequency = float(cfg.get("frequency_hz", 10.))
        if not math.isfinite(frequency) or frequency <= 0:
            raise ValueError("frequency_hz must be finite and positive.")
        self.period = 1 / frequency
        self.delay = int(cfg.get("latency_frames", 1))
        for key, default in (("horizontal_bins", 72), ("vertical_bins", 16), ("latency_frames", 1)):
            if float(cfg.get(key, default)) != int(cfg.get(key, default)):
                raise ValueError(key + " must be an integer.")
        if not (self.h > 0 and self.v > 1 and 0 <= self.min_range < self.max_range
                and math.isfinite(self.max_range) and self.period > 0 and self.delay >= 0):
            raise ValueError("Invalid actor LiDAR grid, range, rate or latency.")
        fov = cfg.get("vertical_fov", [-7., 52.])
        if len(fov) != 2 or not (-90 < float(fov[0]) < float(fov[1]) < 90):
            raise ValueError("vertical_fov must be increasing and within (-90,90) degrees.")
        mount = cfg.get("mount_position", [0., 0., .1])
        if len(mount) != 3 or not all(math.isfinite(float(x)) for x in mount):
            raise ValueError("mount_position must contain three finite coordinates.")
        for key in ("dropout_prob", "repeat_prob", "burst_drop_prob"):
            if not 0 <= float(cfg.get(key, 0)) <= 1:
                raise ValueError(key + " must be in [0,1].")
        for key in ("range_noise_std", "frame_bias_std", "goal_noise_std", "velocity_noise_std",
                    "angular_velocity_noise_std", "velocity_bias_std", "angular_velocity_bias_std"):
            if not math.isfinite(float(cfg.get(key, 0))) or float(cfg.get(key, 0)) < 0:
                raise ValueError(key + " must be non-negative.")
        scales = cfg.get("episode_noise_scale", [1., 1.])
        if len(scales) != 2 or not all(math.isfinite(float(x)) for x in scales) or not 0 <= float(scales[0]) <= float(scales[1]):
            raise ValueError("episode_noise_scale must contain finite non-negative [min,max].")
        self.scale_min, self.scale_max = float(scales[0]), float(scales[1])
        self.bias_tau = float(cfg.get("state_bias_tau_seconds", 2.))
        if not math.isfinite(self.bias_tau) or self.bias_tau <= 0:
            raise ValueError("state_bias_tau_seconds must be finite and positive.")
        self.burst_frames = int(cfg.get("burst_drop_frames", 2))
        if self.burst_frames < 1 or self.burst_frames != float(cfg.get("burst_drop_frames", 2)):
            raise ValueError("burst_drop_frames must be a positive integer.")
        self.bias_std = torch.tensor([float(cfg.get("velocity_bias_std", 0.))] * 3 +
            [float(cfg.get("angular_velocity_bias_std", 0.))] * 3, device=self.device)
        self.bias_enabled = bool((self.bias_std > 0).any())
        self.generator = torch.Generator(device=self.device).manual_seed(int(cfg.get("seed", 20261222)))
        shape = (num_envs, 2, self.h, self.v)
        self.scan = torch.zeros(shape, device=self.device)
        self.scan[:, 0] = 1
        self.state = torch.zeros(num_envs, 14, device=self.device)
        self.stamp = torch.full((num_envs,), -1., device=self.device, dtype=torch.float64)
        self.next_capture = torch.zeros(num_envs, device=self.device, dtype=torch.float64)
        self.pending_reset = torch.ones(num_envs, dtype=torch.bool, device=self.device)
        self.queue_scan = self.scan[None].repeat(self.delay + 1, 1, 1, 1, 1)
        self.queue_state = self.state[None].repeat(self.delay + 1, 1, 1)
        self.queue_stamp = self.stamp[None].repeat(self.delay + 1, 1)
        self._training = None
        self.frame_id = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        # Sensor-only runtime: never exposed as observations or policy buffers.
        self.noise_scale = torch.ones(num_envs, device=self.device)
        self.state_bias = torch.zeros(num_envs, 6, device=self.device)
        self.bias_stamp = torch.full_like(self.stamp, -1.)
        self.burst_remaining = torch.zeros(num_envs, dtype=torch.long, device=self.device)

    def set_training(self, training):
        if self._training is not None and self._training != bool(training):
            self.reset(torch.arange(self.scan.shape[0], device=self.device))
        self._training = bool(training)

    def reset(self, ids):
        self.scan[ids] = 0
        self.scan[ids, 0] = 1
        self.state[ids] = 0
        self.stamp[ids] = -1
        self.next_capture[ids] = 0
        self.pending_reset[ids] = True
        self.frame_id[ids] = 0
        self.noise_scale[ids] = 1
        self.state_bias[ids] = 0
        self.bias_stamp[ids] = -1
        self.burst_remaining[ids] = 0
        self.queue_scan[:, ids] = self.scan[ids]
        self.queue_state[:, ids] = 0
        self.queue_stamp[:, ids] = -1

    def due(self, now):
        return torch.nonzero(self.pending_reset | (self.next_capture <= now + 1e-7)).flatten()

    def _update_state_bias(self, ids, now):
        """Stationary Gaussian bias with physical-time, rather than step-count, decay.

        Only velocity/angular-velocity channels are affected. This is not a
        position or orientation drift model, nor a full odometry simulator.
        """
        previous = self.bias_stamp[ids]
        elapsed = (now - previous).clamp_min(0)
        decay = torch.where(previous >= 0, torch.exp(-elapsed / self.bias_tau), torch.zeros_like(previous))
        innovation = (-torch.expm1(-2 * elapsed / self.bias_tau)).clamp(0, 1).sqrt()
        innovation = torch.where(previous >= 0, innovation, torch.ones_like(innovation))
        sample = torch.randn((len(ids), 6), device=self.device, generator=self.generator)
        self.state_bias[ids] = (decay[:, None] * self.state_bias[ids] +
            innovation[:, None] * sample * self.bias_std).to(self.state_bias.dtype)
        self.bias_stamp[ids] = now

    def _publication_mask(self, ids, noisy):
        """Hold the last delivered pair during repeats/outages; keep acquiring.

        A burst counts publication opportunities, including its start. The first
        valid packet is exempt so startup cannot stay blank due to outages.
        """
        if not noisy:
            return torch.ones(len(ids), dtype=torch.bool, device=self.device)
        repeat = torch.rand(len(ids), device=self.device, generator=self.generator) < float(self.cfg.get("repeat_prob", .03))
        ready = self.stamp[ids] >= 0
        remaining = self.burst_remaining[ids]
        burst_prob = float(self.cfg.get("burst_drop_prob", 0.))
        if burst_prob > 0:
            start = (remaining == 0) & ready & (
                torch.rand(len(ids), device=self.device, generator=self.generator) < burst_prob)
            remaining = torch.where(start, torch.full_like(remaining, self.burst_frames), remaining)
        blocked = remaining > 0
        self.burst_remaining[ids] = (remaining - 1).clamp_min(0)
        return ~ready | (~repeat & ~blocked)

    def capture(self, ids, ranges, states, now, training):
        if ids.numel() == 0:
            return
        initial = self.pending_reset[ids].clone()
        clean = ranges.reshape(-1, self.h, self.v)
        valid = torch.isfinite(clean) & (clean >= self.min_range) & (clean <= self.max_range)
        distance = torch.nan_to_num(clean, nan=self.max_range, posinf=self.max_range, neginf=self.max_range)
        state = states.clone()
        noisy = bool(self.cfg.get("noise_enabled", True)) and (training or not self.cfg.get("train_only", True))
        if noisy:
            starting = ids[initial]
            if len(starting):
                if self.scale_min == self.scale_max:
                    self.noise_scale[starting] = self.scale_min
                else:
                    self.noise_scale[starting] = self.scale_min + (self.scale_max - self.scale_min) * torch.rand(
                        len(starting), device=self.device, generator=self.generator)
            scale = self.noise_scale[ids]
            def normal(shape):
                return torch.randn(shape, device=self.device, generator=self.generator)
            distance = distance + normal(distance.shape) * float(self.cfg.get("range_noise_std", .02)) * scale[:, None, None]
            distance = distance + normal((len(ids), 1, 1)) * float(self.cfg.get("frame_bias_std", .005)) * scale[:, None, None]
            valid &= torch.rand(valid.shape, device=self.device, generator=self.generator) >= float(self.cfg.get("dropout_prob", .01))
            for sl, key in ((slice(0, 3), "goal_noise_std"), (slice(3, 6), "velocity_noise_std"),
                            (slice(6, 9), "angular_velocity_noise_std")):
                state[:, sl] += normal((len(ids), 3)) * float(self.cfg.get(key, 0)) * scale[:, None]
            if self.bias_enabled:
                self._update_state_bias(ids, now)
                state[:, 3:9] += self.state_bias[ids] * scale[:, None]
        distance = distance.clamp(self.min_range, self.max_range) / self.max_range
        distance = torch.where(valid, distance, torch.ones_like(distance))
        packet = torch.stack((distance, valid.float()), 1)
        # Shift before inserting: latency_frames=1 delivers exactly previous capture.
        self.queue_scan[:-1, ids] = self.queue_scan[1:, ids].clone()
        self.queue_state[:-1, ids] = self.queue_state[1:, ids].clone()
        self.queue_stamp[:-1, ids] = self.queue_stamp[1:, ids].clone()
        self.queue_scan[-1, ids], self.queue_state[-1, ids] = packet, state
        self.queue_stamp[-1, ids] = now
        publish = self._publication_mask(ids, noisy)
        chosen = ids[publish]
        changed = (self.queue_stamp[0, chosen] >= 0) & (self.queue_stamp[0, chosen] != self.stamp[chosen])
        self.frame_id[chosen] += changed.long()
        self.scan[chosen] = self.queue_scan[0, chosen]
        self.state[chosen] = self.queue_state[0, chosen]
        self.stamp[chosen] = self.queue_stamp[0, chosen]
        old_next = self.next_capture[ids]
        self.next_capture[ids] = torch.where(initial, now + self.period,
            old_next + ((now - old_next).clamp_min(0) / self.period).floor().add(1) * self.period)
        self.pending_reset[ids] = False

    def observation(self, now):
        age = torch.where(self.stamp >= 0, now - self.stamp, torch.zeros_like(self.stamp))
        return {"actor_lidar": self.scan.clone(), "actor_state": self.state.clone(),
                "actor_scan_age": age[:, None].float(), "actor_scan_ready": (self.stamp >= 0)[:, None].float(),
                "actor_scan_id": self.frame_id[:, None].clone()}
