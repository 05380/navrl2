import torch
import torch.nn as nn


class ObstacleTokenTransformer(nn.Module):
    """Encode an unordered set of dynamic-obstacle descriptors."""

    def __init__(
        self,
        descriptor_dim=10,
        output_dim=64,
        d_model=32,
        num_heads=4,
        num_layers=2,
        ffn_dim=64,
        dropout=0.0,
        mask_epsilon=1e-6,
    ):
        super().__init__()
        descriptor_dim = int(descriptor_dim)
        output_dim = int(output_dim)
        d_model = int(d_model)
        num_heads = int(num_heads)
        num_layers = int(num_layers)
        ffn_dim = int(ffn_dim)
        dropout = float(dropout)
        mask_epsilon = float(mask_epsilon)

        if descriptor_dim <= 0 or output_dim <= 0 or d_model <= 0:
            raise ValueError("Obstacle encoder dimensions must be positive.")
        if num_heads <= 0 or d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by a positive num_heads.")
        if num_layers <= 0 or ffn_dim <= 0:
            raise ValueError("Transformer depth and feed-forward dimension must be positive.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("Transformer dropout must be in [0, 1).")
        if mask_epsilon < 0.0:
            raise ValueError("mask_epsilon must be non-negative.")

        self.descriptor_dim = descriptor_dim
        self.output_dim = output_dim
        self.mask_epsilon = mask_epsilon
        self.input_projection = nn.Linear(descriptor_dim, d_model)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=ffn_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(d_model),
        )
        self.output_projection = nn.Sequential(
            nn.Linear(d_model, output_dim),
            nn.LayerNorm(output_dim),
        )
        nn.init.normal_(self.cls_token, mean=0.0, std=0.02)

    def forward(self, obstacle_descriptors):
        if obstacle_descriptors.ndim < 3:
            raise ValueError(
                "Dynamic-obstacle input must end with [channel, obstacles, descriptor]."
            )
        if obstacle_descriptors.shape[-1] != self.descriptor_dim:
            raise ValueError(
                "Unexpected dynamic-obstacle descriptor size: "
                f"expected {self.descriptor_dim}, got {obstacle_descriptors.shape[-1]}."
            )
        if obstacle_descriptors.shape[-3] != 1:
            raise ValueError(
                "Dynamic-obstacle input must have a singleton channel dimension."
            )

        obstacles = obstacle_descriptors.squeeze(-3)
        batch_shape = obstacles.shape[:-2]
        obstacle_count = obstacles.shape[-2]
        obstacles = obstacles.reshape(-1, obstacle_count, self.descriptor_dim)

        invalid_obstacles = obstacles.abs().amax(dim=-1) <= self.mask_epsilon
        tokens = self.input_projection(obstacles)
        cls = self.cls_token.expand(tokens.shape[0], -1, -1)
        tokens = torch.cat((cls, tokens), dim=1)
        cls_is_valid = torch.zeros(
            tokens.shape[0],
            1,
            dtype=torch.bool,
            device=tokens.device,
        )
        padding_mask = torch.cat((cls_is_valid, invalid_obstacles), dim=1)

        encoded = self.encoder(tokens, src_key_padding_mask=padding_mask)
        output = self.output_projection(encoded[:, 0])
        return output.reshape(*batch_shape, self.output_dim)
