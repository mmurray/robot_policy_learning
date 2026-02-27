"""
DSRL: Diffusion Policy RL via Noise-Space Control.

The pretrained diffusion model stays frozen. A separate SAC-style actor-critic
learns in the noise space: the actor outputs noise vectors, the frozen diffusion
model denoises them into actions, and the critic evaluates (obs, noise) pairs.

Reference: https://arxiv.org/abs/2410.02169
"""

import torch
import torch.nn as nn
import torch.distributions as D
import logging
from copy import deepcopy

from rpl.models.common.mlp import MLP, ResidualMLP

log = logging.getLogger(__name__)


class NoiseActor(nn.Module):
    """MLP that maps observations to noise vectors for the diffusion policy."""

    def __init__(
        self,
        cond_dim,
        noise_dim,
        mlp_dims=[256, 256, 256],
        activation_type="Tanh",
        use_layernorm=True,
        fixed_std=None,
        std_min=0.01,
        std_max=1.5,
    ):
        super().__init__()
        self.noise_dim = noise_dim
        self.use_fixed_std = fixed_std is not None
        self.fixed_std = fixed_std

        self.mlp_base = MLP(
            [cond_dim] + mlp_dims,
            activation_type=activation_type,
            out_activation_type=activation_type,
            use_layernorm=use_layernorm,
            use_layernorm_final=use_layernorm,
        )
        self.mean_head = MLP(
            mlp_dims[-1:] + [noise_dim],
            out_activation_type="Identity",
        )
        if fixed_std is None:
            self.logvar_head = MLP(
                mlp_dims[-1:] + [noise_dim],
                out_activation_type="Identity",
            )

        self.logvar_min = nn.Parameter(
            torch.log(torch.tensor(std_min**2)), requires_grad=False
        )
        self.logvar_max = nn.Parameter(
            torch.log(torch.tensor(std_max**2)), requires_grad=False
        )

    def forward(self, cond):
        if isinstance(cond, dict):
            B = cond["state"].shape[0]
            state = cond["state"].view(B, -1)
        else:
            state = cond

        feat = self.mlp_base(state)
        mean = self.mean_head(feat)

        if self.use_fixed_std:
            scale = torch.ones_like(mean) * self.fixed_std
        else:
            logvar = self.logvar_head(feat)
            logvar = torch.tanh(logvar)
            logvar = self.logvar_min + 0.5 * (self.logvar_max - self.logvar_min) * (logvar + 1)
            scale = torch.exp(0.5 * logvar)

        return mean, scale


class DSRLModel(nn.Module):
    """
    SAC actor-critic that operates in diffusion noise space.

    The actor outputs noise vectors, which are passed through a frozen
    diffusion model to produce actions. The critic evaluates (obs, noise) pairs.
    """

    def __init__(
        self,
        base_policy,
        actor,
        critic,
        n_critics=2,
        backup_entropy=False,
        action_magnitude=1.5,
        horizon_steps=2,
        action_dim=2,
        base_policy_path=None,
        network_path=None,
        model_name="dsrl",
        device="cuda:0",
        **kwargs,
    ):
        super().__init__()
        self.model_name = model_name
        self.device = device
        self.n_critics = n_critics
        self.backup_entropy = backup_entropy
        self.action_magnitude = action_magnitude
        self.horizon_steps = horizon_steps
        self.action_dim = action_dim
        self.noise_dim = horizon_steps * action_dim

        # Frozen base diffusion policy
        self.base_policy = base_policy.to(device)
        if base_policy_path is not None:
            checkpoint = torch.load(base_policy_path, map_location=device)
            if "ema" in checkpoint:
                self.base_policy.load_state_dict(checkpoint["ema"], strict=False)
            else:
                self.base_policy.load_state_dict(checkpoint["model"], strict=False)
            log.info("Loaded base policy from %s", base_policy_path)
        for param in self.base_policy.parameters():
            param.requires_grad = False
        self.base_policy.eval()

        # Noise actor
        self.actor = actor.to(device)

        # Ensemble critics (evaluate obs, noise pairs)
        self.critic_networks = nn.ModuleList()
        for i in range(n_critics):
            critic_copy = deepcopy(critic).to(device)
            with torch.no_grad():
                for param in critic_copy.parameters():
                    param.add_(torch.randn_like(param) * 0.01)
            self.critic_networks.append(critic_copy)

        # Target networks
        self.target_networks = nn.ModuleList([
            deepcopy(c).to(device) for c in self.critic_networks
        ])

        # For vmap
        self.base_critic_model = deepcopy(self.critic_networks[0])
        self.ensemble_params, self.ensemble_buffers = torch.func.stack_module_state(
            self.critic_networks
        )

        # Load full DSRL checkpoint (for evaluation of finetuned model)
        if network_path is not None:
            checkpoint = torch.load(network_path, map_location=device)
            self.load_state_dict(checkpoint["model"], strict=False)
            log.info("Loaded DSRL checkpoint from %s", network_path)
            # Re-freeze base policy after loading
            for param in self.base_policy.parameters():
                param.requires_grad = False

        log.info(
            f"DSRL model: {sum(p.numel() for p in self.actor.parameters())} actor params, "
            f"{sum(p.numel() for p in self.critic_networks.parameters())} critic params, "
            f"{sum(p.numel() for p in self.base_policy.parameters())} frozen base policy params"
        )

    def critic_wrapper(self, params, buffers, data):
        """for vmap"""
        return torch.func.functional_call(self.base_critic_model, (params, buffers), data)

    def sample_noise(self, cond, deterministic=False, reparameterize=False, get_logprob=False):
        """Sample noise from the actor using tanh squashing (matches SB3 SAC)."""
        mean, scale = self.actor(cond)

        if deterministic:
            scale = torch.ones_like(scale) * 1e-4

        dist = D.Normal(mean, scale)
        if reparameterize:
            raw_noise = dist.rsample()
        else:
            raw_noise = dist.sample()

        # Tanh squashing to bound noise to [-action_magnitude, action_magnitude]
        noise = torch.tanh(raw_noise) * self.action_magnitude

        if get_logprob:
            # Log probability with tanh squashing correction (Jacobian)
            log_prob = dist.log_prob(raw_noise).sum(-1)
            # Correction: log |det(d tanh / d raw)| = sum log(1 - tanh^2)
            log_prob -= torch.log(1 - (noise / self.action_magnitude) ** 2 + 1e-6).sum(-1)
            return noise, log_prob
        return noise

    def noise_to_action(self, cond, noise):
        """Convert noise to actions via frozen diffusion model."""
        noise_reshaped = noise.view(-1, self.horizon_steps, self.action_dim)
        with torch.no_grad():
            actions = self.base_policy(cond, deterministic=True, initial_noise=noise_reshaped)
        return actions

    def forward(self, cond, deterministic=True):
        """Full forward: sample noise, denoise to actions."""
        noise = self.sample_noise(cond, deterministic=deterministic)
        actions = self.noise_to_action(cond, noise)
        return actions

    def loss_critic(self, obs, next_obs, noise, rewards, terminated, gamma, alpha):
        """SAC critic loss on (obs, noise) pairs."""
        with torch.no_grad():
            next_noise, next_logprobs = self.sample_noise(
                next_obs, deterministic=False, reparameterize=False, get_logprob=True
            )

            next_qs = []
            for critic in self.target_networks:
                q = critic(next_obs, next_noise)
                next_qs.append(q[0] if isinstance(q, tuple) else q)
            next_q = torch.min(torch.stack(next_qs, dim=0), dim=0).values

            target_q = rewards + gamma * (1 - terminated) * next_q
            if self.backup_entropy:
                target_q = target_q + gamma * (1 - terminated) * alpha * (-next_logprobs)

            max_possible_q = 1.0 / (1.0 - gamma)
            target_q = torch.clamp(target_q, -1.0, max_possible_q)

        # Run all critics in batch
        current_q = torch.vmap(self.critic_wrapper, in_dims=(0, 0, None))(
            self.ensemble_params, self.ensemble_buffers, (obs, noise)
        )
        if isinstance(current_q, tuple):
            current_q = torch.min(current_q[0], current_q[1])

        loss_critic = torch.mean((current_q - target_q[None]) ** 2)
        return loss_critic

    def loss_actor(self, obs, alpha):
        """SAC actor loss: maximize Q(obs, noise) + entropy."""
        noise, logprob = self.sample_noise(
            obs, deterministic=False, reparameterize=True, get_logprob=True
        )

        current_q = torch.vmap(self.critic_wrapper, in_dims=(0, 0, None))(
            self.ensemble_params, self.ensemble_buffers, (obs, noise)
        )
        if isinstance(current_q, tuple):
            current_q = torch.min(current_q[0], current_q[1])

        current_q = current_q.min(dim=0).values + alpha * (-logprob)
        loss_actor = -torch.mean(current_q)
        return loss_actor

    def loss_temperature(self, obs, alpha, target_entropy):
        """SAC temperature loss."""
        with torch.no_grad():
            _, logprob = self.sample_noise(
                obs, deterministic=False, get_logprob=True
            )
        loss_alpha = -torch.mean(alpha * (logprob + target_entropy))
        return loss_alpha

    def update_target_critic(self, tau):
        """EMA update of target critics."""
        for target_ind, target_critic in enumerate(self.target_networks):
            for target_param_name, target_param in target_critic.named_parameters():
                source_param = self.ensemble_params[target_param_name][target_ind]
                target_param.data.copy_(
                    target_param.data * (1.0 - tau) + source_param.data * tau
                )

    def get_q_value(self, obs, noise):
        """Get mean Q-value across ensemble."""
        with torch.no_grad():
            current_q = torch.vmap(self.critic_wrapper, in_dims=(0, 0, None))(
                self.ensemble_params, self.ensemble_buffers, (obs, noise)
            )
            if isinstance(current_q, tuple):
                current_q = torch.min(current_q[0], current_q[1])
            return current_q.mean(dim=0)
