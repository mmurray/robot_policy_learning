"""
Inverse noise mapping for DDIM diffusion models.

Given a target action sequence, finds the initial noise w* such that
the DDIM denoising path produces actions close to the target:

    w* = argmin_w  ||denoise(obs, w) - a_target||^2 + lambda * ||w||^2

Supports three inversion strategies:
- 'adam': Random init + Adam optimization (original, slower but works for any target)
- 'ddim': DDIM inversion only (fastest, ~1.8ms, best for on-manifold targets)
- 'hybrid': DDIM inversion init + Adam refinement (best quality, ~30ms)
"""

import logging
import torch
import torch.nn.functional as F

from rpl.models.diffusion.sampling import extract, make_timesteps

log = logging.getLogger(__name__)


class InverseNoiseMapper:
    """Optimizes initial noise to reconstruct target actions via DDIM.

    Parameters
    ----------
    diffusion_model : DiffusionModel
        Pretrained frozen diffusion model (must use DDIM with eta=0).
    device : str or torch.device
        Device for optimization tensors.
    lr : float
        Adam learning rate for noise optimization.
    optimizer_steps : int
        Number of Adam steps per optimization call.
    n_restarts : int
        Number of random restarts; best per-sample result is kept.
        Ignored when inversion_method is 'hybrid' (DDIM gives deterministic init).
    regularization_weight : float
        Weight on ||w||^2 regularization term.
    clip_value : float
        Clamp initial noise to [-clip_value, clip_value].
    grad_clip : float
        Max gradient norm for noise parameter.
    ddim_steps_override : int or None
        Use fewer DDIM steps during Adam optimization for speed.
        None means use half the model's ddim_steps.
    compile_model : bool
        Whether to torch.compile the denoising network.
    inversion_method : str
        Strategy for noise inversion: 'adam', 'ddim', or 'hybrid'.
    ddim_inversion_steps : int or None
        Number of DDIM steps for inversion. None means use model's ddim_steps.
    """

    def __init__(
        self,
        diffusion_model,
        device,
        lr=0.01,
        optimizer_steps=20,
        n_restarts=1,
        regularization_weight=0.01,
        clip_value=3.0,
        grad_clip=1.0,
        ddim_steps_override=None,
        compile_model=True,
        inversion_method='hybrid',
        ddim_inversion_steps=None,
    ):
        self.model = diffusion_model
        self.device = device
        self.lr = lr
        self.optimizer_steps = optimizer_steps
        self.n_restarts = n_restarts
        self.regularization_weight = regularization_weight
        self.clip_value = clip_value
        self.grad_clip = grad_clip
        self.compile_model = compile_model
        self.inversion_method = inversion_method

        assert self.model.use_ddim, "InverseNoiseMapper requires DDIM (eta=0)."
        assert inversion_method in ('adam', 'ddim', 'hybrid'), \
            f"Unknown inversion_method: {inversion_method}"

        # Build DDIM schedule for Adam optimization (reduced steps)
        if ddim_steps_override is not None:
            self.optim_ddim_steps = ddim_steps_override
        else:
            self.optim_ddim_steps = max(self.model.ddim_steps // 2, 1)

        self._build_optim_schedule()

        # Build DDIM schedule for inversion
        if ddim_inversion_steps is not None:
            self.inversion_ddim_steps = ddim_inversion_steps
        else:
            self.inversion_ddim_steps = self.model.ddim_steps

        if inversion_method in ('ddim', 'hybrid'):
            self._build_inversion_schedule()

        # Optionally compile the network for repeated calls
        self._compiled_network = None
        if compile_model:
            try:
                self._compiled_network = torch.compile(self.model.network)
                log.info("InverseNoiseMapper: torch.compiled denoising network")
            except Exception as e:
                log.warning(f"InverseNoiseMapper: torch.compile failed ({e}), using eager mode")
                self._compiled_network = None

        log.info(
            f"InverseNoiseMapper: method={inversion_method}, "
            f"inversion_steps={self.inversion_ddim_steps}, "
            f"optim_steps={self.optim_ddim_steps}, "
            f"adam_steps={optimizer_steps}, lr={lr}"
        )

    def _build_optim_schedule(self):
        """Build a reduced DDIM timestep schedule for optimization."""
        denoising_steps = self.model.denoising_steps
        n = self.optim_ddim_steps
        step_ratio = denoising_steps // n
        ddim_t = torch.arange(0, n, device=self.device) * step_ratio

        alphas_cumprod = self.model.alphas_cumprod
        ddim_alphas = alphas_cumprod[ddim_t].clone().to(torch.float32)
        ddim_alphas_prev = torch.cat([
            torch.tensor([1.0], dtype=torch.float32, device=self.device),
            alphas_cumprod[ddim_t[:-1]],
        ])
        ddim_sqrt_one_minus_alphas = (1.0 - ddim_alphas) ** 0.5

        # Flip to go from T -> 0
        self._optim_t = torch.flip(ddim_t, [0])
        self._optim_alphas = torch.flip(ddim_alphas, [0])
        self._optim_alphas_prev = torch.flip(ddim_alphas_prev, [0])
        self._optim_sqrt_one_minus_alphas = torch.flip(ddim_sqrt_one_minus_alphas, [0])

    def _build_inversion_schedule(self):
        """Build DDIM timestep schedule for DDIM inversion."""
        denoising_steps = self.model.denoising_steps
        n = self.inversion_ddim_steps
        step_ratio = denoising_steps // n
        ddim_t = torch.arange(0, n, device=self.device) * step_ratio

        alphas_cumprod = self.model.alphas_cumprod
        ddim_alphas = alphas_cumprod[ddim_t].clone().to(torch.float32)
        ddim_alphas_prev = torch.cat([
            torch.tensor([1.0], dtype=torch.float32, device=self.device),
            alphas_cumprod[ddim_t[:-1]],
        ])
        ddim_sqrt_one_minus_alphas = (1.0 - ddim_alphas) ** 0.5

        # Flip to go from T -> 0 (same convention as forward denoising)
        self._inv_t = torch.flip(ddim_t, [0])
        self._inv_alphas = torch.flip(ddim_alphas, [0])
        self._inv_alphas_prev = torch.flip(ddim_alphas_prev, [0])
        self._inv_sqrt_one_minus_alphas = torch.flip(ddim_sqrt_one_minus_alphas, [0])

    @torch.no_grad()
    def ddim_invert(self, cond, clean_actions):
        """Run DDIM denoising schedule in reverse (clean -> noisy).

        At each step, predicts noise at the current level and moves to a
        noisier level, inverting the deterministic DDIM denoising path.

        Parameters
        ----------
        cond : dict
            Conditioning dict with key 'state': (B, obs_dim).
        clean_actions : torch.Tensor
            (B, T, D) target action sequences to invert.

        Returns
        -------
        noise : torch.Tensor
            (B, T, D) inverted noise that approximately reconstructs clean_actions.
        """
        network = self._compiled_network if self._compiled_network is not None else self.model.network
        x = clean_actions.clone()
        B = x.shape[0]

        t_schedule = self._inv_t
        alphas = self._inv_alphas
        alphas_prev = self._inv_alphas_prev
        N = len(t_schedule)

        # Iterate from clean -> noisy (backwards through the flipped schedule)
        for i in range(N - 1, -1, -1):
            t_b = make_timesteps(B, t_schedule[i], self.device)
            index_b = make_timesteps(B, i, self.device)

            # Predict noise at current timestep
            eps = network(x, t_b, cond=cond)

            # Reconstruct x_0 from current noise level (alpha_prev)
            alpha_prev_val = extract(alphas_prev, index_b, x.shape)
            sqrt_one_minus_alpha_prev = (1.0 - alpha_prev_val) ** 0.5
            x_recon = (x - sqrt_one_minus_alpha_prev * eps) / (alpha_prev_val ** 0.5)

            # Apply clipping (matching forward pass)
            if self.model.denoised_clip_value is not None:
                x_recon = x_recon.clamp(
                    -self.model.denoised_clip_value,
                    self.model.denoised_clip_value,
                )
                # Recompute eps after clipping, but guard against div-by-zero
                # at the clean end where alpha_prev=1.0 → sqrt_one_minus=0
                if sqrt_one_minus_alpha_prev.abs().min() > 1e-6:
                    eps = (x - alpha_prev_val ** 0.5 * x_recon) / sqrt_one_minus_alpha_prev

            if self.model.eps_clip_value is not None:
                eps = eps.clamp(-self.model.eps_clip_value, self.model.eps_clip_value)

            # Move to noisier level: x_t = sqrt(alpha_t) * x_0 + sqrt(1-alpha_t) * eps
            alpha_val = extract(alphas, index_b, x.shape)
            x = alpha_val ** 0.5 * x_recon + (1.0 - alpha_val) ** 0.5 * eps

        return x

    def _denoise_with_grad(self, cond, initial_noise, use_reduced_steps=False):
        """Run DDIM denoising loop with gradients enabled.

        Reimplements DiffusionModel.forward() without @torch.no_grad(),
        using the same p_mean_var() internals.  Since DDIM has eta=0,
        std=0 at every step, so the path is fully deterministic and
        differentiable.

        Parameters
        ----------
        cond : dict
            Conditioning dict with key 'state': (B, obs_dim) or (B, 1, obs_dim).
        initial_noise : torch.Tensor
            (B, T, D) starting noise (requires_grad should be True).
        use_reduced_steps : bool
            If True, use the reduced DDIM schedule for faster approximate
            gradients during optimization.

        Returns
        -------
        x : torch.Tensor
            (B, T, D) denoised actions.
        """
        network = self._compiled_network if self._compiled_network is not None else self.model.network
        x = initial_noise
        B = x.shape[0]

        if use_reduced_steps:
            t_schedule = self._optim_t
            alphas = self._optim_alphas
            alphas_prev = self._optim_alphas_prev
            sqrt_one_minus_alphas = self._optim_sqrt_one_minus_alphas
        else:
            t_schedule = self.model.ddim_t
            alphas = self.model.ddim_alphas
            alphas_prev = self.model.ddim_alphas_prev
            sqrt_one_minus_alphas = self.model.ddim_sqrt_one_minus_alphas

        for i, t in enumerate(t_schedule):
            t_b = make_timesteps(B, t, self.device)
            index_b = make_timesteps(B, i, self.device)

            # Predict noise (epsilon)
            eps = network(x, t_b, cond=cond)

            # Reconstruct x_0
            alpha = extract(alphas, index_b, x.shape)
            sqrt_one_minus_alpha = extract(sqrt_one_minus_alphas, index_b, x.shape)
            x_recon = (x - sqrt_one_minus_alpha * eps) / (alpha ** 0.5)

            # Clip denoised prediction
            if self.model.denoised_clip_value is not None:
                x_recon = x_recon.clamp(
                    -self.model.denoised_clip_value,
                    self.model.denoised_clip_value,
                )
                eps = (x - alpha ** 0.5 * x_recon) / sqrt_one_minus_alpha

            # Clip epsilon
            if self.model.eps_clip_value is not None:
                eps = eps.clamp(-self.model.eps_clip_value, self.model.eps_clip_value)

            # DDIM update: x_{t-1} = sqrt(alpha_prev) * x_0 + sqrt(1-alpha_prev) * eps
            # (sigma=0 for eta=0, so no stochastic term)
            alpha_prev_val = extract(alphas_prev, index_b, x.shape)
            dir_xt = (1.0 - alpha_prev_val) ** 0.5 * eps
            x = alpha_prev_val ** 0.5 * x_recon + dir_xt

        # Final action clip
        if self.model.final_action_clip_value is not None:
            x = x.clamp(-self.model.final_action_clip_value, self.model.final_action_clip_value)

        return x

    def map(self, obs, target_actions):
        """Find noise w* such that denoise(obs, w*) ≈ target_actions.

        Dispatches to the appropriate strategy based on inversion_method.

        Parameters
        ----------
        obs : torch.Tensor
            (B, obs_dim) observation tensor.
        target_actions : torch.Tensor
            (B, T, D) expert action sequences.

        Returns
        -------
        best_noise : torch.Tensor
            (B, T, D) optimized noise vectors.
        reconstruction_error : torch.Tensor
            (B,) per-sample MSE of the best reconstruction.
        """
        obs = obs.to(self.device)
        target_actions = target_actions.to(self.device)
        cond = {"state": obs}

        if self.inversion_method == 'adam':
            return self._map_adam(cond, target_actions)
        elif self.inversion_method == 'ddim':
            return self._map_ddim(cond, target_actions)
        elif self.inversion_method == 'hybrid':
            return self._map_hybrid(cond, target_actions)
        else:
            raise ValueError(f"Unknown inversion_method: {self.inversion_method}")

    def _map_adam(self, cond, target_actions):
        """Original Adam-based optimization with random restarts."""
        B, T, D = target_actions.shape

        best_noise = torch.zeros(B, T, D, device=self.device)
        best_error = torch.full((B,), float('inf'), device=self.device)

        use_reduced = self.optim_ddim_steps < self.model.ddim_steps

        for restart in range(self.n_restarts):
            # Initialize noise from N(0, 1), clamped
            w = torch.randn(B, T, D, device=self.device)
            w = w.clamp(-self.clip_value, self.clip_value)
            w = w.detach().requires_grad_(True)

            optimizer = torch.optim.Adam([w], lr=self.lr)

            for step in range(self.optimizer_steps):
                optimizer.zero_grad()

                with torch.enable_grad():
                    denoised = self._denoise_with_grad(cond, w, use_reduced_steps=use_reduced)
                    mse_loss = F.mse_loss(denoised, target_actions, reduction='none')
                    per_sample_mse = mse_loss.mean(dim=(1, 2))  # (B,)
                    reg_loss = self.regularization_weight * (w ** 2).mean(dim=(1, 2))  # (B,)
                    loss = (per_sample_mse + reg_loss).mean()

                loss.backward()

                # Gradient clipping
                if self.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_([w], self.grad_clip)

                optimizer.step()

                # Project back into clip range
                with torch.no_grad():
                    w.clamp_(-self.clip_value, self.clip_value)

            # Final evaluation at full DDIM steps for quality measurement
            with torch.no_grad():
                final_denoised = self._denoise_with_grad(cond, w.detach(), use_reduced_steps=False)
                final_mse = F.mse_loss(
                    final_denoised, target_actions, reduction='none'
                ).mean(dim=(1, 2))  # (B,)

            # Keep best per sample
            improved = final_mse < best_error
            best_noise[improved] = w.detach()[improved]
            best_error[improved] = final_mse[improved]

        return best_noise, best_error

    def _map_ddim(self, cond, target_actions):
        """Pure DDIM inversion (no Adam refinement)."""
        noise = self.ddim_invert(cond, target_actions)

        # Final eval at full DDIM steps for error measurement
        with torch.no_grad():
            final_denoised = self._denoise_with_grad(cond, noise, use_reduced_steps=False)
            error = F.mse_loss(
                final_denoised, target_actions, reduction='none'
            ).mean(dim=(1, 2))

        return noise, error

    def _map_hybrid(self, cond, target_actions):
        """DDIM inversion init + Adam refinement steps."""
        B, T, D = target_actions.shape

        # DDIM inversion for deterministic init
        w = self.ddim_invert(cond, target_actions)
        w = w.clamp(-self.clip_value, self.clip_value)
        w = w.detach().requires_grad_(True)

        # Adam refinement
        use_reduced = self.optim_ddim_steps < self.model.ddim_steps
        optimizer = torch.optim.Adam([w], lr=self.lr)

        for step in range(self.optimizer_steps):
            optimizer.zero_grad()

            with torch.enable_grad():
                denoised = self._denoise_with_grad(cond, w, use_reduced_steps=use_reduced)
                mse_loss = F.mse_loss(denoised, target_actions, reduction='none')
                per_sample_mse = mse_loss.mean(dim=(1, 2))
                reg_loss = self.regularization_weight * (w ** 2).mean(dim=(1, 2))
                loss = (per_sample_mse + reg_loss).mean()

            loss.backward()

            if self.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_([w], self.grad_clip)

            optimizer.step()

            with torch.no_grad():
                w.clamp_(-self.clip_value, self.clip_value)

        # Final eval at full DDIM steps for quality measurement
        with torch.no_grad():
            final_denoised = self._denoise_with_grad(cond, w.detach(), use_reduced_steps=False)
            error = F.mse_loss(
                final_denoised, target_actions, reduction='none'
            ).mean(dim=(1, 2))

        return w.detach(), error
