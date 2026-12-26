import torch
import torch.nn as nn
import torch.nn.functional as F
from tensordict.tensordict import TensorDict
from tensordict.nn import TensorDictModuleBase, TensorDictSequential, TensorDictModule
from einops.layers.torch import Rearrange
from torchrl.modules import ProbabilisticActor
from torchrl.envs.transforms import CatTensors
from multi_horizon import MultiHorizonSequenceBuffer, horizon_seconds_to_steps
from obstacle_transformer import ObstacleTokenTransformer
from actor_lidar_attention import LidarAttentionEncoder
from lidar_packets import packet_groups
from sru_memory import LSTMCell, SRULSTMCell, recurrent_gae, sequence_minibatches
from utils import ValueNorm, make_mlp, IndependentNormal, Actor, GAE, make_batch, IndependentBeta, BetaActor, vec_to_world

class PPO(TensorDictModuleBase):
    def __init__(self, cfg, observation_spec, action_spec, device, step_dt=None, actor_sensor_cfg=None):
        super().__init__()
        self.cfg = cfg
        self.device = device
        self.n_agents, self.action_dim = action_spec.shape
        self.actor_observation_mode = str(cfg.actor.get("observation_mode", "legacy"))
        if self.actor_observation_mode not in ("legacy", "lidar_attention", "lidar_sru", "lidar_lstm"):
            raise ValueError("actor.observation_mode must be legacy, lidar_attention, lidar_sru or lidar_lstm.")
        self.is_recurrent = self.actor_observation_mode in ("lidar_sru", "lidar_lstm")
        self.actor_memory = None
        self.actor_memory_head = None
        self._runtime_memory = None  # Not a buffer: never copied by weight synchronization.
        self._spatial_cache = None  # Local inference cache, never checkpointed/copied as weights.
        lidar_source = str(cfg.critic.get("lidar_source", "legacy"))
        if lidar_source not in ("legacy", "actor_shared", "privileged_clean"):
            raise ValueError("critic.lidar_source must be legacy, actor_shared or privileged_clean.")
        self.shared_lidar = lidar_source == "actor_shared"
        self.clean_lidar = lidar_source == "privileged_clean"
        self.use_actor_memory = bool(cfg.critic.get("use_actor_memory", False))
        if self.use_actor_memory and not (self.clean_lidar and self.is_recurrent):
            raise ValueError("critic.use_actor_memory requires privileged_clean and a recurrent Actor.")
        if self.clean_lidar and ("agents", "observation", "critic_lidar") not in observation_spec.keys(True, True):
            raise ValueError("privileged_clean requires current critic_lidar observations.")
        if (self.shared_lidar or self.clean_lidar) and self.actor_observation_mode == "legacy":
            raise ValueError("actor_shared Critic requires a LiDAR Actor.")
        self.bootstrap_batch_size = int(cfg.critic.get("bootstrap_batch_size", 256))
        if self.bootstrap_batch_size < 1:
            raise ValueError("critic.bootstrap_batch_size must be positive.")
        recurrent_cfg = cfg.actor.get("recurrent", {})
        self.sequence_length = int(recurrent_cfg.get("sequence_length", 128))
        if self.sequence_length < 1:
            raise ValueError("sequence_length must be positive.")
        self.actor_feature_extractor = None
        if self.actor_observation_mode != "legacy":
            if not actor_sensor_cfg or not actor_sensor_cfg.get("enabled", False):
                raise ValueError("LiDAR Actor requires sensor.actor_lidar.enabled=true.")
            for name in ("auxiliary", "behavior_cloning"):
                if cfg.feature_extractor.get(name, {}).get("enabled", False):
                    raise ValueError("LiDAR Actor requires feature_extractor." + name + ".enabled=false.")
            attention = cfg.actor.get("attention", {})
            d_model = int(attention.get("d_model", 64))
            heads = int(attention.get("num_heads", 4))
            layers = int(attention.get("num_layers", 1))
            encoder = LidarAttentionEncoder(actor_sensor_cfg, d_model, heads, layers)
            if self.is_recurrent:
                hidden = int(recurrent_cfg.get("hidden_size", 256))
                if hidden < 1:
                    raise ValueError("hidden_size must be positive.")
                encoder.output = nn.Identity()  # spatial+scalar fusion directly into memory
                memory_cell = SRULSTMCell if self.actor_observation_mode == "lidar_sru" else LSTMCell
                self.actor_memory = memory_cell(encoder.fused_dim, hidden).to(device)
                # Age/ready remain visible between 10Hz packets at control rate.
                self.actor_memory_head = nn.Sequential(
                    nn.Linear(hidden + 2, 256), nn.ELU(), nn.Linear(256, 256), nn.ELU()).to(device)
            keys = [("agents", "observation", k) for k in
                    ("actor_lidar", "actor_state", "actor_scan_age", "actor_scan_ready")]
            required = keys + ([("agents", "observation", k) for k in
                               ("actor_scan_id", "actor_is_init")] if self.is_recurrent else [])
            for key in required:
                if key not in observation_spec.keys(True, True):
                    raise ValueError("Missing actor observation spec: " + str(key))
            self.actor_feature_extractor = TensorDictModule(
                encoder, keys, ["_actor_embedding" if self.is_recurrent else "_actor_feature"]).to(device)
            # Tensor-only metadata survives collector copying. Legacy state_dicts
            # remain unchanged; new checkpoints must match input semantics too.
            signature = [2, encoder.h, encoder.v, encoder.max_range,
                         *actor_sensor_cfg.get("vertical_fov", [-7., 52.]),
                         *actor_sensor_cfg.get("mount_position", [0., 0., .1]),
                         float(actor_sensor_cfg.get("min_range", .1)),
                         float(actor_sensor_cfg.get("frequency_hz", 10.)),
                         int(actor_sensor_cfg.get("latency_frames", 1)), d_model, heads, layers,
                         float(cfg.actor.action_limit)]
            self.register_buffer("_actor_observation_signature", torch.tensor(signature, dtype=torch.float64, device=device))
            if self.is_recurrent:
                # Keep existing SRU signatures/checkpoints unchanged; LSTM is v4.
                signature[0] = 3 if self.actor_observation_mode == "lidar_sru" else 4
                # Version, hidden dimension, packet-gated updates, control dt.
                signature += [hidden, 1, float(step_dt if step_dt is not None else .016)]
                self._actor_observation_signature = torch.tensor(signature, dtype=torch.float64, device=device)

            if self.clean_lidar:
                self.register_buffer("_critic_observation_signature",
                                     torch.tensor([2, d_model, int(self.use_actor_memory)], device=device))
            if self.shared_lidar:
                self.register_buffer("_critic_observation_signature",
                                     torch.tensor([1, d_model], device=device))
                # Explicit revision also survives TorchRL's .data weight copies,
                # which do not necessarily bump Parameter._version.
                self.register_buffer("_shared_encoder_revision", torch.zeros((), dtype=torch.long, device=device))

        
        # Feature extractor for LiDAR
        feature_extractor_network = nn.Sequential(
            nn.LazyConv2d(out_channels=4, kernel_size=[5, 3], padding=[2, 1]), nn.ELU(),
            nn.LazyConv2d(out_channels=16, kernel_size=[5, 3], stride=[2, 1], padding=[2, 1]), nn.ELU(),
            nn.LazyConv2d(out_channels=16, kernel_size=[5, 3], stride=[2, 2], padding=[2, 1]), nn.ELU(),
            Rearrange("n c w h -> n (c w h)"),
            nn.LazyLinear(128), nn.LayerNorm(128),
        ).to(self.device)
        
        # Dynamic obstacle information extractor
        dynamic_encoder_cfg = cfg.feature_extractor.get("dynamic_encoder", {})
        self.dynamic_encoder_type = str(
            dynamic_encoder_cfg.get("type", "mlp")
        ).strip().lower()
        if self.dynamic_encoder_type == "mlp":
            dynamic_obstacle_network = nn.Sequential(
                Rearrange("n c w h -> n (c w h)"),
                make_mlp([128, 64]),
            ).to(self.device)
        elif self.dynamic_encoder_type == "obstacle_transformer":
            dynamic_obstacle_network = ObstacleTokenTransformer(
                descriptor_dim=10,
                output_dim=64,
                d_model=int(dynamic_encoder_cfg.get("d_model", 32)),
                num_heads=int(dynamic_encoder_cfg.get("num_heads", 4)),
                num_layers=int(dynamic_encoder_cfg.get("num_layers", 2)),
                ffn_dim=int(dynamic_encoder_cfg.get("ffn_dim", 64)),
                dropout=float(dynamic_encoder_cfg.get("dropout", 0.0)),
                mask_epsilon=float(dynamic_encoder_cfg.get("mask_epsilon", 1e-6)),
            ).to(self.device)
        else:
            raise ValueError(
                "algo.feature_extractor.dynamic_encoder.type must be either "
                f"'mlp' or 'obstacle_transformer', got {self.dynamic_encoder_type!r}."
            )

        # Feature extractor
        lidar_modules = [] if self.shared_lidar or self.clean_lidar else [
            TensorDictModule(feature_extractor_network, [("agents", "observation", "lidar")], ["_cnn_feature"])]
        self.feature_extractor = TensorDictSequential(
            *lidar_modules,
            TensorDictModule(dynamic_obstacle_network, [("agents", "observation", "dynamic_obstacle")], ["_dynamic_obstacle_feature"]),
            CatTensors(["_shared_lidar_feature" if self.shared_lidar or self.clean_lidar else "_cnn_feature",
                        ("agents", "observation", "state"), "_dynamic_obstacle_feature"]
                       + (["_critic_timing"] if self.clean_lidar else [])
                       + (["_critic_memory"] if self.use_actor_memory else []), "_feature", del_keys=False),
            TensorDictModule(make_mlp([256, 256]), ["_feature"], ["_feature"]),
        ).to(self.device)

        auxiliary_cfg = cfg.feature_extractor.get("auxiliary", {})
        self.auxiliary_enabled = bool(auxiliary_cfg.get("enabled", False))
        self.auxiliary_loss_weight = float(auxiliary_cfg.get("loss_weight", 0.0))
        self.auxiliary_dt = float(
            step_dt if step_dt is not None else auxiliary_cfg.get("step_dt", 0.016)
        )
        if self.auxiliary_dt <= 0.0:
            raise ValueError("algo.feature_extractor.auxiliary.step_dt must be positive.")
        self.auxiliary_horizon_seconds = []
        self.auxiliary_future_horizons = []
        configured_horizon_seconds = auxiliary_cfg.get("future_horizons_seconds", None)
        if configured_horizon_seconds is not None:
            for seconds in configured_horizon_seconds:
                seconds = float(seconds)
                horizon = horizon_seconds_to_steps(seconds, self.auxiliary_dt)
                if horizon not in self.auxiliary_future_horizons:
                    self.auxiliary_horizon_seconds.append(seconds)
                    self.auxiliary_future_horizons.append(horizon)
        else:
            for horizon in auxiliary_cfg.get("future_horizons", [1]):
                horizon = int(horizon)
                if horizon >= 1 and horizon not in self.auxiliary_future_horizons:
                    self.auxiliary_horizon_seconds.append(horizon * self.auxiliary_dt)
                    self.auxiliary_future_horizons.append(horizon)
        if self.auxiliary_enabled and not self.auxiliary_future_horizons:
            self.auxiliary_horizon_seconds = [self.auxiliary_dt]
            self.auxiliary_future_horizons = [1]
        self.auxiliary_future_collision_weight = float(auxiliary_cfg.get("future_collision_weight", 1.0))
        self.auxiliary_future_trap_weight = float(
            auxiliary_cfg.get(
                "future_trap_weight",
                auxiliary_cfg.get("future_stuck_weight", 1.0),
            )
        )
        self.auxiliary_future_clearance_weight = float(auxiliary_cfg.get("future_clearance_weight", 1.0))
        self.auxiliary_future_progress_weight = float(auxiliary_cfg.get("future_progress_weight", 1.0))
        self.auxiliary_output_dim = 4 * len(self.auxiliary_future_horizons)
        if self.auxiliary_enabled and self.auxiliary_loss_weight > 0.0:
            auxiliary_hidden_dim = int(auxiliary_cfg.get("hidden_dim", 128))
            self.auxiliary_predictor = nn.Sequential(
                nn.Linear(256 + self.action_dim, auxiliary_hidden_dim),
                nn.ELU(),
                nn.LayerNorm(auxiliary_hidden_dim),
                nn.Linear(auxiliary_hidden_dim, self.auxiliary_output_dim),
            ).to(self.device)
        else:
            self.auxiliary_predictor = None
        if self.auxiliary_predictor is not None:
            self.auxiliary_sequence_buffer = MultiHorizonSequenceBuffer(
                horizons=self.auxiliary_future_horizons,
                dt=self.auxiliary_dt,
                blockage_distance=float(auxiliary_cfg.get("blockage_distance", 1.5)),
                blockage_ratio=float(auxiliary_cfg.get("blockage_ratio", 0.8)),
                max_net_speed=float(auxiliary_cfg.get("max_net_speed", 0.15)),
                max_progress_speed=float(auxiliary_cfg.get("max_progress_speed", 0.10)),
            )
        else:
            self.auxiliary_sequence_buffer = None

        behavior_cloning_cfg = cfg.feature_extractor.get("behavior_cloning", {})
        self.behavior_cloning_enabled = bool(behavior_cloning_cfg.get("enabled", False))
        self.behavior_cloning_loss_weight = float(behavior_cloning_cfg.get("loss_weight", 0.0))
        self.behavior_cloning_batch_size = max(int(behavior_cloning_cfg.get("batch_size", 256)), 1)
        self.behavior_cloning_min_buffer_size = max(
            int(behavior_cloning_cfg.get("min_buffer_size", self.behavior_cloning_batch_size)),
            1,
        )
        self.behavior_cloning_updates_per_iteration = max(
            int(behavior_cloning_cfg.get("updates_per_iteration", 8)),
            0,
        )
        self.behavior_cloning_max_log_prob = float(
            behavior_cloning_cfg.get("max_log_prob", 10.0)
        )
        self.behavior_cloning_max_nll = max(
            float(behavior_cloning_cfg.get("max_nll", 30.0)),
            1.0,
        )

        # Actor etwork
        self.actor = ProbabilisticActor(
            TensorDictModule(BetaActor(self.action_dim),
                             ["_actor_feature" if self.actor_feature_extractor is not None else "_feature"],
                             ["alpha", "beta"]),
            in_keys=["alpha", "beta"],
            out_keys=[("agents", "action_normalized")], 
            distribution_class=IndependentBeta,
            return_log_prob=True
        ).to(self.device)

        # Critic network
        self.critic = TensorDictModule(
            nn.LazyLinear(1), ["_feature"], ["state_value"] 
        ).to(self.device)
        self.value_norm = ValueNorm(1).to(self.device)

        # Loss related


        
        self.gae = GAE(0.99, 0.95).to(self.device) # generalized adavantage esitmation
        self.critic_loss_fn = nn.HuberLoss(delta=10) # huberloss (L1+L2): https://pytorch.org/docs/stable/generated/torch.nn.HuberLoss.html

        # Optimizer
        feature_extractor_params = list(self.feature_extractor.parameters())
        if self.auxiliary_predictor is not None:
            feature_extractor_params += list(self.auxiliary_predictor.parameters())
        self.feature_extractor_params = feature_extractor_params
        self.feature_extractor_optim = torch.optim.Adam(self.feature_extractor_params, lr=cfg.feature_extractor.learning_rate)
        self.actor_params = list(self.actor.parameters())
        if self.actor_feature_extractor is not None:
            self.actor_params += list(self.actor_feature_extractor.parameters())
        if self.is_recurrent:
            self.actor_params += list(self.actor_memory.parameters()) + list(self.actor_memory_head.parameters())
        self.actor_optim = torch.optim.Adam(self.actor_params, lr=cfg.actor.learning_rate)
        self.critic_optim = torch.optim.Adam(self.critic.parameters(), lr=cfg.critic.learning_rate,)

        # Dummy Input for nn lazymodule
        dummy_input = observation_spec.zero()
        # print("dummy_input: ", dummy_input)


        self.__call__(dummy_input)
        self.reset_memory()
        self.dynamic_encoder_parameter_count = sum(
            parameter.numel() for parameter in dynamic_obstacle_network.parameters()
        )

        # Initialize network
        def init_(module):
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, 0.01)
                nn.init.constant_(module.bias, 0.)
        self.actor.apply(init_)
        self.critic.apply(init_)
        if self.auxiliary_predictor is not None:
            self._init_auxiliary_predictor()

    def __call__(self, tensordict):
        if self.actor_feature_extractor is not None:
            self._actor_features_online(tensordict, with_critic=self.shared_lidar, save_memory=self.use_actor_memory)
        self._critic_features(tensordict, shared_precomputed=self.shared_lidar)
        self.actor(tensordict)
        self.critic(tensordict)
        return self._world_action(tensordict)

    def act(self, tensordict):
        """Actor-only inference: the new path needs no privileged critic inputs."""
        if self.actor_feature_extractor is not None:
            if self.is_recurrent:
                # This path skips spatial work on held packets altogether. Do
                # not leave a Critic cache alive across actor-only resets.
                self._spatial_cache = None
            self._actor_features_online(tensordict, with_critic=self.shared_lidar and not self.is_recurrent)
        else:
            self.feature_extractor(tensordict)
        self.actor(tensordict)
        return self._world_action(tensordict)

    def reset_memory(self, mask=None):
        # Cache invalidation does not reset other environments' recurrent state.
        self._spatial_cache = None
        if mask is None:
            self._runtime_memory = None
        elif self._runtime_memory is not None:
            mask = mask.reshape(-1).bool()
            h, c, packet = self._runtime_memory
            h[mask], c[mask], packet[mask] = 0, 0, -1

    def _critic_features(self, td, shared_precomputed=False):
        if self.clean_lidar:
            obs = td["agents", "observation"]
            encoder = self.actor_feature_extractor.module
            td["_shared_lidar_feature"] = encoder.encode_scan(obs["critic_lidar"]).mean(-2)
            td["_critic_timing"] = torch.cat((torch.log1p(obs["actor_scan_age"].clamp_min(0)),
                                             obs["actor_scan_ready"]), dim=-1)
        if self.shared_lidar and not shared_precomputed:
            scan = td["agents", "observation", "actor_lidar"]
            td["_shared_lidar_feature"] = self.actor_feature_extractor.module.encode_scan(scan).mean(-2)
        self.feature_extractor(td)

    def _online_spatial(self, obs):
        """Cache only weight-current, detached tokens from the same delivered packet."""
        encoder = self.actor_feature_extractor.module
        scan = obs["actor_lidar"]
        if (torch.is_grad_enabled() or "actor_scan_id" not in obs.keys()
                or "actor_is_init" not in obs.keys()):
            return encoder.encode_scan(scan)
        versions = tuple((id(p), p._version) for part in (encoder.cnn, encoder.position, encoder.spatial)
                         for p in part.parameters())
        packet, ready = obs["actor_scan_id"], obs["actor_scan_ready"]
        cache = self._spatial_cache
        if (cache is None or cache[1].shape != packet.shape or cache[0].device != scan.device
                or cache[0].dtype != scan.dtype or cache[4] != versions):
            tokens = encoder.encode_scan(scan)
        else:
            tokens, old_packet, old_ready, revision, _ = cache
            changed = ((packet != old_packet) | (ready != old_ready) | obs["actor_is_init"].bool()
                       | (revision != self._shared_encoder_revision)).squeeze(-1)
            ids = changed.nonzero(as_tuple=True)[0]
            if ids.numel():
                tokens.index_copy_(0, ids, encoder.encode_scan(scan[ids]))
        self._spatial_cache = (tokens.detach(), packet.clone(), ready.clone(),
                               self._shared_encoder_revision.clone(), versions)
        return tokens

    def _actor_features_online(self, td, with_critic=False, save_memory=False):
        obs = td["agents", "observation"]
        encoder = self.actor_feature_extractor.module
        if not self.is_recurrent:
            if with_critic:
                tokens = self._online_spatial(obs)
                td["_shared_lidar_feature"] = tokens.mean(-2)
                td["_actor_feature"] = encoder.output(encoder.fuse_tokens(
                    tokens, obs["actor_state"], obs["actor_scan_age"], obs["actor_scan_ready"]))
            else:
                self.actor_feature_extractor(td)
            return
        state = obs["actor_state"]
        if state.ndim != 2:
            raise ValueError("Online recurrent policy requires one step [environment,feature]. Use sequence replay for training.")
        if self._runtime_memory is None or self._runtime_memory[0].shape[0] != state.shape[0]:
            h = state.new_zeros(state.shape[0], self.actor_memory.hidden_size)
            self._runtime_memory = (h, h.clone(), torch.full((state.shape[0], 1), -1, device=state.device, dtype=torch.long))
        h, c, last_packet = self._runtime_memory
        reset = obs["actor_is_init"].bool()
        packet = obs["actor_scan_id"]
        last_packet = torch.where(reset, torch.full_like(last_packet, -1), last_packet)
        update = obs["actor_scan_ready"].bool() & (packet != last_packet)
        ids = update.squeeze(-1).nonzero(as_tuple=True)[0]
        tokens = None
        if with_critic:
            tokens = self._online_spatial(obs)
            td["_shared_lidar_feature"] = tokens.mean(-2)
        x = state.new_zeros(state.shape[0], encoder.fused_dim)
        if ids.numel():
            selected = encoder.encode_scan(obs["actor_lidar"][ids]) if tokens is None else tokens[ids]
            x = x.index_copy(0, ids, encoder.fuse_tokens(selected, state[ids],
                obs["actor_scan_age"][ids], obs["actor_scan_ready"][ids]))
        # Public keys survive collector's private-feature exclusion.
        td["rnn_h"], td["rnn_c"] = h.detach().clone(), c.detach().clone()
        td["rnn_reset"], td["rnn_update"] = reset.clone(), update.clone()
        h, c = self.actor_memory.masked_step(x, h, c, reset, update)
        if save_memory:
            # Public key survives collection for timeout / rollout-end bootstrap.
            td["decision_memory"] = torch.cat((h.detach(), c.detach()), -1)
            td["_critic_memory"] = td["decision_memory"]
        td["_actor_feature"] = self._memory_features(h, obs)
        self._runtime_memory = (h.detach(), c.detach(), torch.where(update, packet, last_packet).detach().clone())

    def _memory_features(self, h, obs):
        timing = torch.cat((torch.log1p(obs["actor_scan_age"].clamp_min(0)), obs["actor_scan_ready"]), -1)
        return self.actor_memory_head(torch.cat((h, timing), -1))

    def replay_actor(self, sequence):
        """Differentiable chunk replay; never reads/writes online runtime state."""
        batch, steps = sequence.batch_size
        flat = sequence.reshape(-1)
        encoder = self.actor_feature_extractor.module
        obs = flat["agents", "observation"]
        valid = sequence.get("sequence_valid", torch.ones(batch, steps, dtype=torch.bool,
                                                         device=obs["actor_state"].device))
        active = (sequence["rnn_update"].squeeze(-1) & valid).reshape(-1)
        ids = active.nonzero(as_tuple=True)[0]
        x = obs["actor_state"].new_zeros(batch * steps, encoder.fused_dim)
        if self.shared_lidar:
            # Every unique packet also serves the feedforward Critic, including
            # a sequence's first held packet and startup's no-return scan.
            representatives, inverse = packet_groups(sequence["agents", "observation"], valid,
                                                       sequence["rnn_reset"])
            tokens = encoder.encode_scan(obs["actor_lidar"][representatives])
            pooled = tokens.mean(-2)[inverse].reshape(batch, steps, -1)
            sequence["_shared_lidar_feature"] = pooled * valid.unsqueeze(-1)
            selected = tokens[inverse[ids]]
        else:
            selected = encoder.encode_scan(obs["actor_lidar"][ids]) if ids.numel() else None
        if ids.numel():
            x = x.index_copy(0, ids, encoder.fuse_tokens(selected, obs["actor_state"][ids],
                obs["actor_scan_age"][ids], obs["actor_scan_ready"][ids]))
        x = x.reshape(batch, steps, -1)
        h, c = sequence["rnn_h"][:, 0].detach(), sequence["rnn_c"][:, 0].detach()
        features = []
        critic_memory = []
        for t in range(steps):
            active = valid[:, t, None]
            h, c = self.actor_memory.masked_step(x[:, t], h, c,
                sequence["rnn_reset"][:, t] & active, sequence["rnn_update"][:, t] & active)
            if self.use_actor_memory:
                critic_memory.append(torch.cat((h.detach(), c.detach()), -1))
            features.append(self._memory_features(h, sequence[:, t]["agents", "observation"]))
        if self.use_actor_memory:
            sequence["_critic_memory"] = torch.stack(critic_memory, dim=1)
        return torch.stack(features, 1)

    def _world_action(self, tensordict):
        # Cooridnate change: transform local to world
        actions = (2 * tensordict["agents", "action_normalized"] * self.cfg.actor.action_limit) - self.cfg.actor.action_limit
        actions_world = vec_to_world(actions, tensordict["agents", "observation", "direction"])
        tensordict["agents", "action"] = actions_world
        return tensordict

    def set_training_mode(self, training):
        # PPO.train is the optimization API, not nn.Module.train(bool).
        self._spatial_cache = None
        for child in self.children():
            child.train(training)
        self.training = bool(training)

    def load_state_dict(self, state_dict, strict=True):
        incoming = state_dict.get("_actor_observation_signature")
        has_actor_encoder = any(k.startswith("actor_feature_extractor.") for k in state_dict)
        if self.actor_feature_extractor is not None:
            expected = self._actor_observation_signature
            if incoming is None or incoming.shape != expected.shape or not torch.equal(incoming.to(expected), expected):
                raise ValueError("Actor architecture/sensor signature mismatch; use matching config and checkpoint. Legacy weights cannot initialize this Actor implicitly.")
            strict = True  # Never leave a randomly initialized Actor in evaluation.
        elif incoming is not None or has_actor_encoder:
            raise ValueError("LiDAR checkpoint requires actor.observation_mode matching its attention/SRU/LSTM architecture.")
        critic_signature = state_dict.get("_critic_observation_signature")
        if ((critic_signature is not None) != (self.shared_lidar or self.clean_lidar)
                or ((self.shared_lidar or self.clean_lidar) and not torch.equal(
                    critic_signature.to(self._critic_observation_signature), self._critic_observation_signature))):
            raise ValueError("Critic LiDAR signature mismatch; match critic.lidar_source and use_actor_memory to the checkpoint.")
        self.validate_checkpoint_dynamic_encoder(state_dict)
        result = super().load_state_dict(state_dict, strict=strict)
        self.reset_memory()
        return result

    def validate_checkpoint_dynamic_encoder(self, state_dict):
        checkpoint_uses_transformer = any(
            "feature_extractor" in key and key.endswith("cls_token")
            for key in state_dict
        )
        checkpoint_encoder_type = (
            "obstacle_transformer" if checkpoint_uses_transformer else "mlp"
        )
        if checkpoint_encoder_type != self.dynamic_encoder_type:
            raise ValueError(
                "Dynamic-obstacle encoder mismatch: checkpoint uses "
                f"{checkpoint_encoder_type!r}, but the current config selects "
                f"{self.dynamic_encoder_type!r}. Set "
                "algo.feature_extractor.dynamic_encoder.type to match the checkpoint."
            )

    def _init_auxiliary_predictor(self):
        for module in self.auxiliary_predictor.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, 0.1)
                nn.init.constant_(module.bias, 0.0)
        output_layer = self.auxiliary_predictor[-1]
        nn.init.zeros_(output_layer.weight)
        nn.init.zeros_(output_layer.bias)

    @staticmethod
    def _symlog(x):
        return torch.sign(x) * torch.log1p(x.abs())

    def _auxiliary_input(self, tensordict):
        features = tensordict["_feature"]
        action = tensordict[("agents", "action_normalized")]
        action = action.reshape(*features.shape[:-1], -1)
        return torch.cat([features, action], dim=-1)

    def _compute_auxiliary_loss(self, auxiliary_batch, reference_feature):
        if self.auxiliary_predictor is None or auxiliary_batch is None:
            zero = reference_feature.sum() * 0.0
            return zero, TensorDict({
                "auxiliary_loss": zero.detach(),
                "auxiliary_future_progress_loss": zero.detach(),
                "auxiliary_future_clearance_loss": zero.detach(),
                "auxiliary_future_collision_loss": zero.detach(),
                "auxiliary_future_trap_loss": zero.detach(),
            }, [])

        self.feature_extractor(auxiliary_batch)
        predictions = self.auxiliary_predictor(self._auxiliary_input(auxiliary_batch))
        future_predictions = predictions.reshape(
            *predictions.shape[:-1],
            len(self.auxiliary_future_horizons),
            4,
        )
        pred_future_collision = future_predictions[..., 0]
        pred_future_trap = future_predictions[..., 1]
        pred_future_clearance = future_predictions[..., 2]
        pred_future_progress = future_predictions[..., 3]

        target_future_collision = auxiliary_batch["_aux_future_collision"].detach().clamp(0.0, 1.0)
        target_future_trap = auxiliary_batch["_aux_future_trap"].detach().clamp(0.0, 1.0)
        target_future_clearance = self._symlog(auxiliary_batch["_aux_future_clearance"].detach())
        target_future_progress = self._symlog(auxiliary_batch["_aux_future_progress"].detach())

        future_collision_loss = F.binary_cross_entropy_with_logits(
            pred_future_collision,
            target_future_collision,
        )
        future_trap_loss = F.binary_cross_entropy_with_logits(
            pred_future_trap,
            target_future_trap,
        )
        future_clearance_loss = F.smooth_l1_loss(pred_future_clearance, target_future_clearance)
        future_progress_loss = F.smooth_l1_loss(pred_future_progress, target_future_progress)

        raw_auxiliary_loss = (
            self.auxiliary_future_collision_weight * future_collision_loss
            + self.auxiliary_future_trap_weight * future_trap_loss
            + self.auxiliary_future_clearance_weight * future_clearance_loss
            + self.auxiliary_future_progress_weight * future_progress_loss
        )
        auxiliary_loss = self.auxiliary_loss_weight * raw_auxiliary_loss

        return auxiliary_loss, TensorDict({
            "auxiliary_loss": auxiliary_loss.detach(),
            "auxiliary_future_progress_loss": future_progress_loss.detach(),
            "auxiliary_future_clearance_loss": future_clearance_loss.detach(),
            "auxiliary_future_collision_loss": future_collision_loss.detach(),
            "auxiliary_future_trap_loss": future_trap_loss.detach(),
        }, [])

    def _compute_behavior_cloning_loss(self, demonstration_batch, reference_feature):
        zero = reference_feature.sum() * 0.0
        if (
            not self.behavior_cloning_enabled
            or self.behavior_cloning_loss_weight <= 0.0
            or demonstration_batch is None
        ):
            return zero, TensorDict({
                "behavior_cloning_loss": zero.detach(),
                "behavior_cloning_nll": zero.detach(),
                "behavior_cloning_confidence": zero.detach(),
                "behavior_cloning_active": zero.detach(),
            }, [])

        self.feature_extractor(demonstration_batch)
        action_dist = self.actor.get_dist(demonstration_batch)
        target_action = demonstration_batch["teacher_action_normalized"].detach()
        confidence = demonstration_batch["teacher_confidence"].detach().clamp(0.0, 1.0)
        log_prob = action_dist.log_prob(target_action)

        # Beta densities can exceed one, while boundary targets can also produce
        # very small densities. Bound both tails to keep this auxiliary term stable.
        nll = -log_prob.clamp(
            min=-self.behavior_cloning_max_nll,
            max=self.behavior_cloning_max_log_prob,
        )
        confidence_sum = confidence.sum().clamp_min(1e-6)
        raw_loss = (confidence * nll).sum() / confidence_sum
        behavior_cloning_loss = self.behavior_cloning_loss_weight * raw_loss
        active = torch.ones((), device=behavior_cloning_loss.device)
        return behavior_cloning_loss, TensorDict({
            "behavior_cloning_loss": behavior_cloning_loss.detach(),
            "behavior_cloning_nll": raw_loss.detach(),
            "behavior_cloning_confidence": confidence.mean().detach(),
            "behavior_cloning_active": active,
        }, [])

    @staticmethod
    def _make_auxiliary_batches(auxiliary_batch, num_minibatches):
        if auxiliary_batch is None or auxiliary_batch.batch_size[0] == 0:
            return [None] * num_minibatches
        sample_count = int(auxiliary_batch.batch_size[0])
        indices = torch.randperm(sample_count, device=auxiliary_batch.device)
        chunks = torch.tensor_split(indices, num_minibatches)
        return [
            auxiliary_batch[chunk] if chunk.numel() > 0 else None
            for chunk in chunks
        ]

    @torch.no_grad()
    def _privileged_next_values(self, rollout):
        # Adjacent transitions within a trajectory already contain V(next)
        # under the collection weights. True terminals have zero bootstrap.
        nxt = rollout["next"]
        values = torch.zeros_like(rollout["state_value"])
        done = nxt["done"].squeeze(-1)
        values[:, :-1] = torch.where(done[:, :-1, None], 0., rollout["state_value"][:, 1:])
        boundary = done.clone()
        boundary[:, -1] = True
        rows, steps = (boundary & ~nxt["terminated"].squeeze(-1)).nonzero(as_tuple=True)
        for start in range(0, rows.numel(), self.bootstrap_batch_size):
            i = rows[start:start + self.bootstrap_batch_size]
            t = steps[start:start + self.bootstrap_batch_size]
            sample = nxt[i, t]
            if self.use_actor_memory:
                # Advance a local copy to the terminal/last next observation.
                # The collector's live SRU must not consume this packet twice.
                h, c = rollout["decision_memory"][i, t].chunk(2, -1)
                obs = sample["agents", "observation"]
                reset = obs["actor_is_init"].bool()
                current_packet = rollout["agents", "observation", "actor_scan_id"][i, t]
                update = obs["actor_scan_ready"].bool() & (reset | (obs["actor_scan_id"] != current_packet))
                self.actor_feature_extractor(sample)
                h, c = self.actor_memory.masked_step(sample["_actor_embedding"], h, c, reset, update)
                sample["_critic_memory"] = torch.cat((h, c), -1)
            self._critic_features(sample)
            values[i, t] = self.critic(sample)["state_value"]
        return values

    @torch.no_grad()
    def _next_values(self, tensordict):
        """Bootstrap without mutating online Actor memory or its token cache."""
        if self.clean_lidar:
            return self._privileged_next_values(tensordict)
        nxt = tensordict["next"]
        flat = nxt.reshape(-1)
        if not self.shared_lidar:
            self._critic_features(flat)
            value = self.critic(flat)["state_value"]
            return value.reshape(*nxt.batch_size, *value.shape[1:])
        valid = torch.ones(nxt.batch_size, dtype=torch.bool, device=nxt["done"].device)
        reset = torch.zeros_like(valid)
        # next observations at a timeout are terminal, not the following reset.
        reset[:, 1:] = nxt["done"][:, :-1].squeeze(-1)
        representatives, inverse = packet_groups(nxt["agents", "observation"], valid, reset)
        encoder = self.actor_feature_extractor.module
        scans = flat["agents", "observation", "actor_lidar"]
        pooled = torch.cat([encoder.encode_scan(scans[ids]).mean(-2)
                            for ids in representatives.split(self.bootstrap_batch_size)])
        values = []
        for start in range(0, flat.numel(), self.bootstrap_batch_size):
            end = start + self.bootstrap_batch_size
            sample = flat[start:end].clone(False)
            sample["_shared_lidar_feature"] = pooled[inverse[start:end]]
            self._critic_features(sample, shared_precomputed=True)
            values.append(self.critic(sample)["state_value"])
        value = torch.cat(values)
        return value.reshape(*nxt.batch_size, *value.shape[1:])

    def train(self, tensordict, demonstration_buffer=None):
        # tensordict: (num_env, num_frames, dim), batchsize = num_env * num_frames
        next_tensordict = tensordict["next"]
        next_values = self._next_values(tensordict)
        rewards = tensordict["next", "agents", "reward"] # Reward obtained by state transition
        dones = tensordict["next", "terminated"] # Whether the next states are terminal states

        values = tensordict["state_value"] # This is calculated stored when we called forward to obtain actions
        values = self.value_norm.denormalize(values) # denomalize values based on running mean and var of return
        next_values = self.value_norm.denormalize(next_values)

        # calculate GAE: Generalized Advantage Estimation
        if self.is_recurrent:
            adv, ret = recurrent_gae(rewards, dones, tensordict["next", "done"], values, next_values,
                                     float(self.gae.gamma), float(self.gae.lmbda))
        else:
            adv, ret = self.gae(rewards, dones, values, next_values)
        adv_mean = adv.mean()
        adv_std = adv.std()
        adv = (adv - adv_mean) / adv_std.clip(1e-7)
        self.value_norm.update(ret) # update running mean and var for return
        ret = self.value_norm.normalize(ret)  # normalize return
        tensordict.set("adv", adv)
        tensordict.set("ret", ret)
        if self.is_recurrent:
            infos = []
            for epoch in range(self.cfg.training_epoch_num):
                for sequence in sequence_minibatches(tensordict, self.sequence_length, self.cfg.num_minibatches):
                    features = self.replay_actor(sequence)
                    valid = sequence["sequence_valid"]
                    samples = sequence[valid]
                    samples["_actor_feature"] = features[valid]
                    infos.append(self._update(samples, actor_features_precomputed=True))
            result = {key: value.item() for key, value in
                      torch.stack(infos).to_tensordict().apply(torch.mean, batch_size=[]).items()}
            result["recurrent_updates"] = float(tensordict["rnn_update"].sum())
            result["auxiliary_mature_samples"] = result["auxiliary_pending_samples"] = 0
            return result
        auxiliary_batch = None
        if self.auxiliary_sequence_buffer is not None:
            auxiliary_batch = self.auxiliary_sequence_buffer.append(tensordict)
        auxiliary_mature_samples = (
            int(auxiliary_batch.batch_size[0]) if auxiliary_batch is not None else 0
        )
        auxiliary_pending_samples = (
            self.auxiliary_sequence_buffer.pending_count
            if self.auxiliary_sequence_buffer is not None
            else 0
        )

        # Training
        infos = []
        total_updates = self.cfg.training_epoch_num * self.cfg.num_minibatches
        bc_update_count = min(self.behavior_cloning_updates_per_iteration, total_updates)
        if bc_update_count <= 0:
            bc_update_indices = set()
        elif bc_update_count == 1:
            bc_update_indices = {0}
        else:
            bc_update_indices = {
                int(round(index * (total_updates - 1) / (bc_update_count - 1)))
                for index in range(bc_update_count)
            }
        update_index = 0
        for epoch in range(self.cfg.training_epoch_num):
            batch = make_batch(tensordict, self.cfg.num_minibatches)
            auxiliary_batches = self._make_auxiliary_batches(
                auxiliary_batch,
                self.cfg.num_minibatches,
            )
            for minibatch, auxiliary_minibatch in zip(
                batch,
                auxiliary_batches,
            ):
                demonstration_batch = None
                if (
                    update_index in bc_update_indices
                    and self.behavior_cloning_enabled
                    and demonstration_buffer is not None
                    and len(demonstration_buffer) >= self.behavior_cloning_min_buffer_size
                ):
                    demonstration_batch = demonstration_buffer.sample(
                        self.behavior_cloning_batch_size,
                        self.device,
                    )
                infos.append(
                    self._update(
                        minibatch,
                        demonstration_batch,
                        auxiliary_minibatch,
                    )
                )
                update_index += 1
        infos = torch.stack(infos).to_tensordict()
        
        infos = infos.apply(torch.mean, batch_size=[])
        result = {k: v.item() for k, v in infos.items()}
        result["auxiliary_mature_samples"] = auxiliary_mature_samples
        result["auxiliary_pending_samples"] = auxiliary_pending_samples
        return result

    
    def _update(
        self,
        tensordict,
        demonstration_batch=None,
        auxiliary_batch=None,
        actor_features_precomputed=False,
    ): # tensordict shape (batch_size, )
        if self.is_recurrent and not actor_features_precomputed:
            raise ValueError("Recurrent PPO updates require contiguous sequence replay.")
        if self.actor_feature_extractor is not None and not actor_features_precomputed:
            # Recompute from raw actor observations, not cached rollout features.
            if self.shared_lidar:
                obs = tensordict["agents", "observation"]
                encoder = self.actor_feature_extractor.module
                tokens = encoder.encode_scan(obs["actor_lidar"])
                tensordict["_shared_lidar_feature"] = tokens.mean(-2)
                tensordict["_actor_feature"] = encoder.output(encoder.fuse_tokens(
                    tokens, obs["actor_state"], obs["actor_scan_age"], obs["actor_scan_ready"]))
            else:
                self.actor_feature_extractor(tensordict)
        self._critic_features(tensordict, shared_precomputed=self.shared_lidar)

        # Get action from the current policy
        action_dist = self.actor.get_dist(tensordict) # this does an actor forward to get "loc" and "scale" and use them to build multivariate normal distribution
        log_probs = action_dist.log_prob(tensordict[("agents", "action_normalized")]) # based on the gaussian, we can calculate the log prob of the action from the current policy

        # Entropy Loss
        action_entropy = action_dist.entropy()
        entropy_loss = -self.cfg.entropy_loss_coefficient * torch.mean(action_entropy)

        # Actor Loss
        advantage = tensordict["adv"] # the advantage is calculated based on GAE in hte previous step
        ratio = torch.exp(log_probs - tensordict["sample_log_prob"]).unsqueeze(-1)
        surr1 = advantage * ratio
        surr2 = advantage * ratio.clamp(1.-self.cfg.actor.clip_ratio, 1.+self.cfg.actor.clip_ratio)
        actor_loss = -torch.mean(torch.min(surr1, surr2)) * self.action_dim 

        # Critic Loss 
        b_value = tensordict["state_value"]
        ret = tensordict["ret"] # Return G
        value = self.critic(tensordict)["state_value"] 
        value_clipped = b_value + (value - b_value).clamp(-self.cfg.critic.clip_ratio, self.cfg.critic.clip_ratio) # this guarantee that critic update is clamped
        critic_loss_clipped = self.critic_loss_fn(ret, value_clipped)
        critic_loss_original = self.critic_loss_fn(ret, value)
        critic_loss = torch.max(critic_loss_clipped, critic_loss_original)
        auxiliary_loss, auxiliary_info = self._compute_auxiliary_loss(
            auxiliary_batch,
            tensordict["_feature"],
        )
        behavior_cloning_loss, behavior_cloning_info = self._compute_behavior_cloning_loss(
            demonstration_batch,
            tensordict["_feature"],
        )

        # Total Loss
        loss = entropy_loss + actor_loss + critic_loss + auxiliary_loss + behavior_cloning_loss

        # Optimize
        self.feature_extractor_optim.zero_grad()
        self.actor_optim.zero_grad()
        self.critic_optim.zero_grad()
        loss.backward()

        feature_grad_norm = nn.utils.clip_grad.clip_grad_norm_(self.feature_extractor_params, max_norm=5.)
        actor_grad_norm = nn.utils.clip_grad.clip_grad_norm_(self.actor_params, max_norm=5.)
        critic_grad_norm = nn.utils.clip_grad.clip_grad_norm_(self.critic.parameters(), max_norm=5.)
        self.feature_extractor_optim.step()
        self.actor_optim.step()
        self.critic_optim.step()
        if self.shared_lidar:
            self._shared_encoder_revision.add_(1)
            self._spatial_cache = None
        explained_var = 1 - F.mse_loss(value, ret) / ret.var()
        info = TensorDict({
            "actor_loss": actor_loss,
            "critic_loss": critic_loss,
            "entropy": entropy_loss,
            "feature_grad_norm": feature_grad_norm,
            "actor_grad_norm": actor_grad_norm,
            "critic_grad_norm": critic_grad_norm,
            "explained_var": explained_var,
        }, [])
        info.update(auxiliary_info)
        info.update(behavior_cloning_info)
        return info
