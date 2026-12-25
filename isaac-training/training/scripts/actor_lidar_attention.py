"""Observable spatial encoder shared by the new Actor and privileged Critic.

Adapted from the user's SRU design: spatial self-attention, scalar-query
cross-attention, then concatenate scalars. SRU mode consumes the fused encoding.
The shared spatial trunk never consumes obstacle truth or recurrent state.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F

from actor_lidar import angular_grid


class AngularConv(nn.Module):
    """Wrap azimuth (height axis), but never wrap elevation (width axis)."""
    def __init__(self, inputs, outputs):
        super().__init__()
        self.conv = nn.Conv2d(inputs, outputs, kernel_size=3, stride=2)

    def forward(self, x):
        x = F.pad(x, (0, 0, 1, 1), mode="circular")
        return self.conv(F.pad(x, (1, 1, 0, 0)))


class SpatialBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, heads, dropout=0., batch_first=True)
        self.ffn = nn.Sequential(nn.Linear(width, 2 * width), nn.ELU(),
                                 nn.Linear(2 * width, width), nn.ELU())

    def forward(self, tokens):
        z = self.norm1(tokens)
        tokens = tokens + self.attention(z, z, z, need_weights=False)[0]
        return tokens + self.ffn(self.norm2(tokens))


class LidarAttentionEncoder(nn.Module):
    """Input range+validity [B,2,H,V] and acquisition-state [B,14].

    Geometry is derived exclusively from measured ranges and configured rays.
    No-return cells have zero hit xyz, but retain direction and hit fraction.
    Empty-space/no-return tokens are intentionally not masked out of attention.
    """
    def __init__(self, sensor_cfg, d_model=64, num_heads=4, num_layers=1):
        super().__init__()
        self.h = int(sensor_cfg.get("horizontal_bins", 72))
        self.v = int(sensor_cfg.get("vertical_bins", 16))
        self.max_range = float(sensor_cfg.get("max_range", 20.))
        if self.h < 4 or self.v < 4 or self.h % 4 or self.v % 4:
            raise ValueError("Attention LiDAR grid must have H,V >=4 divisible by4.")
        if d_model < 1 or num_heads < 1 or d_model % num_heads or num_layers < 1:
            raise ValueError("Invalid attention width, heads or layers.")
        directions = angular_grid(self.h, self.v, sensor_cfg.get("vertical_fov", [-7., 52.]))
        self.register_buffer("directions", directions.reshape(self.h, self.v, 3).permute(2, 0, 1)[None])
        self.register_buffer("mount", torch.tensor(sensor_cfg.get("mount_position", [0., 0., .1])).view(1, 3, 1, 1))
        # Goal xyz/range; body velocity/2m/s; angular velocity/pi; gravity/yaw unitless.
        self.register_buffer("state_scale", torch.tensor([self.max_range] * 3 + [2.] * 3 + [math.pi] * 3 + [1.] * 5))
        self.cnn = nn.Sequential(AngularConv(2, 32), nn.ELU(), AngularConv(32, d_model), nn.ELU())
        self.position = nn.Sequential(nn.Linear(7, d_model), nn.ELU(), nn.Linear(d_model, d_model))
        self.spatial = nn.Sequential(*(SpatialBlock(d_model, num_heads) for _ in range(num_layers)))
        self.query = nn.Sequential(nn.Linear(16, 128), nn.ELU(), nn.Linear(128, d_model), nn.ELU())
        self.cross_attention = nn.MultiheadAttention(d_model, num_heads, dropout=0., batch_first=True)
        self.fused_dim = d_model + 16
        # Feedforward baseline adapter; SRU mode replaces it with Identity.
        self.output = nn.Sequential(nn.Linear(self.fused_dim, 256), nn.ELU(), nn.LayerNorm(256),
                                    nn.Linear(256, 256), nn.ELU(), nn.LayerNorm(256))

    def spatial_tokens(self, scan):
        features = self.cnn(scan)
        shape = features.shape[-2:]
        validity = scan[:, 1:2].clamp(0, 1)
        distance = scan[:, :1].clamp(0, 1)
        coverage = F.adaptive_avg_pool2d(validity, shape)
        # Cell geometry summarizes aligned 4x4 angular bins, not a true mesh.
        # CNN receptive fields overlap adjacent bins; positional cell anchors do not.
        hit_xyz = (distance * self.directions + self.mount / self.max_range) * validity
        hit_xyz = F.adaptive_avg_pool2d(hit_xyz, shape) / coverage.clamp_min(1e-6)
        direction = F.normalize(F.adaptive_avg_pool2d(self.directions, shape), dim=1)
        geometry = torch.cat((direction.expand(scan.shape[0], -1, -1, -1), hit_xyz, coverage), 1)
        tokens = features.flatten(2).transpose(1, 2)
        return tokens + self.position(geometry.flatten(2).transpose(1, 2))

    def encode_scan(self, scan):
        """Shared spatial trunk; independent of state, scan age and policy memory."""
        if tuple(scan.shape[-3:]) != (2, self.h, self.v):
            raise ValueError("Actor LiDAR shape does not match sensor configuration.")
        leading = scan.shape[:-3]
        tokens = self.spatial(self.spatial_tokens(scan.reshape(-1, 2, self.h, self.v)))
        return tokens.reshape(*leading, *tokens.shape[-2:])

    def fuse_tokens(self, tokens, state, age, ready):
        """Actor query stays current even when spatial tokens are reused."""
        leading = tokens.shape[:-2]
        if state.shape != (*leading, 14) or age.shape != (*leading, 1) or ready.shape != (*leading, 1):
            raise ValueError("Actor state/age/ready must match scan batch dimensions.")
        tokens = tokens.reshape(-1, *tokens.shape[-2:])
        state, age, ready = state.reshape(-1, 14), age.reshape(-1, 1), ready.reshape(-1, 1)
        scalars = torch.cat((state / self.state_scale, torch.log1p(age.clamp_min(0)), ready), -1)
        query = self.query(scalars)[:, None]
        summary = self.cross_attention(query, tokens, tokens, need_weights=False)[0][:, 0]
        # No query residual, as in the provided design; retain raw scaled scalars.
        return torch.cat((scalars, summary), -1).reshape(*leading, self.fused_dim)

    def encode(self, scan, state, age, ready):
        return self.fuse_tokens(self.encode_scan(scan), state, age, ready)

    def forward(self, scan, state, age, ready):
        return self.output(self.encode(scan, state, age, ready))
