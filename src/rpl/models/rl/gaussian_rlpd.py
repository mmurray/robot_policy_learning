"""
Reinforcement learning with prior data (RLPD) for Gaussian policy.

Use ensemble of critics.

"""

import torch
import torch.nn as nn
import logging
from copy import deepcopy
import wandb

from rpl.models.common.gaussian import GaussianModel

log = logging.getLogger(__name__)


class RLPD_Gaussian(GaussianModel):
    def __init__(
        self,
        actor,
        critic,
        n_critics,
        backup_entropy=False,
        **kwargs,
    ):
        super().__init__(network=actor, **kwargs)
        self.n_critics = n_critics
        self.backup_entropy = backup_entropy

        # # initialize critic networks
        # self.critic_networks = [
        #     deepcopy(critic).to(self.device) for _ in range(n_critics)
        # ]
        # Initialize critic networks with different random seeds
        self.critic_networks = []
        for i in range(n_critics):
            critic_copy = deepcopy(critic).to(self.device)
            
            # Add random noise to break symmetry
            with torch.no_grad():
                for param in critic_copy.parameters():
                    param.add_(torch.randn_like(param) * 0.01)  # Small random noise
            
            self.critic_networks.append(critic_copy)
        self.critic_networks = nn.ModuleList(self.critic_networks)

        # initialize target networks
        self.target_networks = [
            deepcopy(critic).to(self.device) for _ in range(n_critics)
        ]
        self.target_networks = nn.ModuleList(self.target_networks)

        # Construct a "stateless" version of one of the models. It is "stateless" in the sense that the parameters are meta Tensors and do not have storage.
        self.base_model = deepcopy(self.critic_networks[0])  # leave it on same device as critics


        self.ensemble_params, self.ensemble_buffers = torch.func.stack_module_state(
            self.critic_networks
        )



    def critic_wrapper(self, params, buffers, data):
        """for vmap"""
        return torch.func.functional_call(self.base_model, (params, buffers), data)

    def get_random_indices(self, sz=None, num_ind=2):
        """get num_ind random indices from a set of size sz (used for getting critic targets)"""
        if sz is None:
            sz = len(self.critic_networks)
        perm = torch.randperm(sz)
        ind = perm[:num_ind].to(self.device)
        return ind

    def loss_critic(
        self,
        obs,
        next_obs,
        actions,
        rewards,
        terminated,
        gamma,
        alpha,
    ):

        # get random critic index
        q1_ind, q2_ind = self.get_random_indices()
        with torch.no_grad():
            next_actions, next_logprobs = self.forward(
                cond=next_obs,
                deterministic=False,
                get_logprob=True,
            )
            # next_q1 = self.target_networks[q1_ind](next_obs, next_actions)
            # next_q2 = self.target_networks[q2_ind](next_obs, next_actions)
            # # next_q = torch.min(next_q1, next_q2)

            # next_q1 = next_q1[0] if isinstance(next_q1, tuple) else next_q1
            # next_q2 = next_q2[0] if isinstance(next_q2, tuple) else next_q2
            # next_q = torch.min(next_q1, next_q2)

            next_qs = [critic(next_obs, next_actions)[0] for critic in self.target_networks]
            next_q = torch.min(torch.stack(next_qs, dim=0), dim=0).values


            # target value
            target_q = rewards + gamma * (1 - terminated) * next_q  # (B,)

            # add entropy term to the target
            if self.backup_entropy:
                target_q = target_q + gamma * (1 - terminated) * alpha * (
                    -next_logprobs
                )
            
            # Clip Q-targets to avoid value explosion
            # target_q = torch.clamp(target_q, -1.0, 1.0)  # adjust range based on your task

            # # Add debugging for Q-target scale
            # print(f"Q-target range: {target_q.min().item():.3f} to {target_q.max().item():.3f}")
            # print(f"Reward range: {rewards.min().item():.3f} to {rewards.max().item():.3f}")
            # print(f"Next Q range: {next_q.min().item():.3f} to {next_q.max().item():.3f}")

            # Reasonable clamping for sparse (success gives +1, so Q-values should be in [0, 1/(1-gamma)])
            max_possible_q = 1.0 / (1.0 - gamma)  # ≈ 100 for gamma=0.99
            target_q = torch.clamp(target_q, -1.0, max_possible_q)

        # run all critics in batch
        current_q = torch.vmap(self.critic_wrapper, in_dims=(0, 0, None))(
            self.ensemble_params, self.ensemble_buffers, (obs, actions)
        )  # (n_critics, B)
        if isinstance(current_q, tuple):
            current_q = torch.min(current_q[0], current_q[1])
        if isinstance(target_q, tuple):
            target_q = torch.min(target_q[0], target_q[1])

        loss_critic = torch.mean((current_q - target_q[None]) ** 2)
        # import torch.nn.functional as F
        # loss_critic = F.smooth_l1_loss(current_q, target_q[None])

        return loss_critic

    def loss_actor(self, obs, alpha):
        action, logprob = self.forward(
            obs,
            deterministic=False,
            reparameterize=True,
            get_logprob=True,
        )
        current_q = torch.vmap(self.critic_wrapper, in_dims=(0, 0, None))(
            self.ensemble_params, self.ensemble_buffers, (obs, action)
        )  # (n_critics, B)
        if isinstance(current_q, tuple):
            current_q = torch.min(current_q[0], current_q[1])
        current_q = current_q.mean(dim=0) + alpha * (-logprob)
        loss_actor = -torch.mean(current_q)
        return loss_actor

    def loss_temperature(self, obs, alpha, target_entropy):
        with torch.no_grad():
            _, logprob = self.forward(
                obs,
                deterministic=False,
                get_logprob=True,
            )
        loss_alpha = -torch.mean(alpha * (logprob + target_entropy))
        return loss_alpha

    def update_target_critic(self, tau):
        """need to use ensemble_params instead of critic_networks"""
        for target_ind, target_critic in enumerate(self.target_networks):
            for target_param_name, target_param in target_critic.named_parameters():
                source_param = self.ensemble_params[target_param_name][target_ind]
                target_param.data.copy_(
                    target_param.data * (1.0 - tau) + source_param.data * tau
                )
    
    def get_q_value(self, obs, actions):
        with torch.no_grad():
            current_q = torch.vmap(self.critic_wrapper, in_dims=(0, 0, None))(
                self.ensemble_params, self.ensemble_buffers, (obs, actions)
            )
            if isinstance(current_q, tuple):
                current_q = torch.min(current_q[0], current_q[1])
            return current_q.mean(dim=0)