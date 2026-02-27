"""
MLP models for diffusion policies - Updated for flexible observations.

"""

import torch
import torch.nn as nn
import logging
import einops
from copy import deepcopy

from rpl.models.common.mlp import MLP, ResidualMLP
from rpl.models.diffusion.modules import SinusoidalPosEmb
from rpl.models.common.modules import SpatialEmb, RandomShiftsAug

log = logging.getLogger(__name__)


class SpatialEmbWithNorm(nn.Module):
    def __init__(self, spatial_emb_module, norm_dim):
        super().__init__()
        self.spatial_emb = spatial_emb_module
        self.norm = nn.LayerNorm(norm_dim)

    def forward(self, x, prop):
        x = self.spatial_emb(x, prop)
        return self.norm(x)


class VisionDiffusionMLP(nn.Module):
    """With ViT backbone - Updated for flexible observations"""

    def __init__(
        self,
        backbone,
        action_dim,
        horizon_steps,
        cond_dim,
        img_cond_steps=1,
        time_dim=16,
        mlp_dims=[256, 256],
        activation_type="Mish",
        out_activation_type="Identity",
        use_layernorm=False,
        residual_style=False,
        spatial_emb=0,
        visual_feature_dim=128,
        dropout=0,
        num_img=1,
        augment=False,
        state_key="state",
        img_key="d405_rgb"
    ):
        super().__init__()

        # vision
        self.backbone = backbone
        if augment:
            self.aug = RandomShiftsAug(pad=4)
        self.augment = augment
        self.num_img = num_img
        self.img_cond_steps = img_cond_steps
        self.state_key = state_key
        self.img_key = img_key
        if spatial_emb > 0:
            assert spatial_emb > 1, "this is the dimension"
            if num_img > 1:
                self.compress1 = SpatialEmb(
                    num_patch=self.backbone.num_patch,
                    patch_dim=self.backbone.patch_repr_dim,
                    prop_dim=cond_dim,
                    proj_dim=spatial_emb,
                    dropout=dropout,
                )
                self.compress2 = deepcopy(self.compress1)
            else:  # TODO: clean up
                self.compress = SpatialEmbWithNorm(
                    SpatialEmb(
                        num_patch=self.backbone.num_patch,
                        patch_dim=self.backbone.patch_repr_dim,
                        prop_dim=cond_dim,
                        proj_dim=spatial_emb,
                        dropout=dropout,
                    ),
                    norm_dim=spatial_emb,
                )
            visual_feature_dim = spatial_emb * num_img
        else:
            self.compress = nn.Sequential(
                nn.Linear(self.backbone.repr_dim, visual_feature_dim),
                nn.LayerNorm(visual_feature_dim),
                nn.Dropout(dropout),
                nn.ReLU(),
            )

        # diffusion
        input_dim = (
            time_dim + action_dim * horizon_steps + visual_feature_dim + cond_dim
        )
        output_dim = action_dim * horizon_steps
        self.time_embedding = nn.Sequential(
            SinusoidalPosEmb(time_dim),
            nn.Linear(time_dim, time_dim * 2),
            nn.Mish(),
            nn.Linear(time_dim * 2, time_dim),
        )
        if residual_style:
            model = ResidualMLP
        else:
            model = MLP
        self.mlp_mean = model(
            [input_dim] + mlp_dims + [output_dim],
            activation_type=activation_type,
            out_activation_type=out_activation_type,
            use_layernorm=use_layernorm,
        )
        self.time_dim = time_dim

    def _ensure_image_format(self, img):
        """Ensure image is in [B, C, H, W] format"""
        if img.dim() == 4:
            # Check if it's [B, H, W, C] and needs to be converted to [B, C, H, W]
            if img.shape[-1] == 3 or img.shape[-1] == 1:  # Last dimension is channels
                img = img.permute(0, 3, 1, 2)
        elif img.dim() == 5:
            # [B, T, H, W, C] -> [B, T, C, H, W]
            if img.shape[-1] == 3 or img.shape[-1] == 1:
                img = img.permute(0, 1, 4, 2, 3)
        return img

    def forward(
        self,
        x,
        time,
        cond: dict,
        **kwargs,
    ):
        """
        x: (B, Ta, Da)
        time: (B,) or int, diffusion step
        cond: dict with observation keys; more recent obs at the end
            state: (B, To, Do)
            img_key: (B, To, C, H, W) or (B, To, H, W, C)

        TODO long term: more flexible handling of cond
        """
        B, Ta, Da = x.shape

        # Check that required keys exist
        if self.img_key not in cond:
            raise ValueError(f"Image key '{self.img_key}' not found in condition dict. Available keys: {list(cond.keys())}")
        if self.state_key not in cond:
            raise ValueError(f"State key '{self.state_key}' not found in condition dict. Available keys: {list(cond.keys())}")

        # Get image and ensure correct format
        img = cond[self.img_key]
        img = self._ensure_image_format(img)
        
        # Check dimensions after format correction
        if img.dim() == 5:
            _, T_rgb, C, H, W = img.shape
        elif img.dim() == 4:
            B_img, C, H, W = img.shape
            T_rgb = 1
            img = img.unsqueeze(1)  # Add time dimension
        else:
            raise ValueError(f"Unexpected image tensor shape: {img.shape}")

        # flatten chunk
        x = x.view(B, -1)

        # flatten history
        state = cond[self.state_key].view(B, -1)

        # Take recent images --- sometimes we want to use fewer img_cond_steps than cond_steps (e.g., 1 image but 3 prio)
        rgb = img[:, -self.img_cond_steps :]

        # concatenate images in cond by channels
        if self.num_img > 1:
            rgb = rgb.reshape(B, T_rgb, self.num_img, 3, H, W)
            rgb = einops.rearrange(rgb, "b t n c h w -> b n (t c) h w")
        else:
            rgb = einops.rearrange(rgb, "b t c h w -> b (t c) h w")

        # convert rgb to float32 for augmentation
        rgb = rgb.float()

        # get vit output - pass in two images separately
        if self.num_img > 1:  # TODO: properly handle multiple images
            rgb1 = rgb[:, 0]
            rgb2 = rgb[:, 1]
            if self.augment:
                rgb1 = self.aug(rgb1)
                rgb2 = self.aug(rgb2)
            feat1 = self.backbone(rgb1)
            feat2 = self.backbone(rgb2)
            feat1 = self.compress1.forward(feat1, state)
            feat2 = self.compress2.forward(feat2, state)
            feat = torch.cat([feat1, feat2], dim=-1)
        else:  # single image
            if self.augment:
                rgb = self.aug(rgb)

            feat = self.backbone(rgb)
            # compress
            # if isinstance(self.compress, SpatialEmb):
            if isinstance(getattr(self.compress, 'spatial_emb', self.compress), SpatialEmb):
                feat = self.compress.forward(feat, state)
            else:
                feat = feat.flatten(1, -1)
                feat = self.compress(feat, state)

        cond_encoded = torch.cat([feat, state], dim=-1)

        # append time and cond
        time = time.view(B, 1)
        time_emb = self.time_embedding(time).view(B, self.time_dim)
        x = torch.cat([x, time_emb, cond_encoded], dim=-1)

        # mlp
        out = self.mlp_mean(x)
        return out.view(B, Ta, Da)


class DiffusionMLP(nn.Module):
    """Updated for flexible observations"""

    def __init__(
        self,
        action_dim,
        horizon_steps,
        cond_dim,
        time_dim=16,
        mlp_dims=[256, 256],
        cond_mlp_dims=None,
        activation_type="Mish",
        out_activation_type="Identity",
        use_layernorm=False,
        residual_style=False,
        state_key="state",
    ):
        super().__init__()
        output_dim = action_dim * horizon_steps
        self.state_key = state_key
        self.time_embedding = nn.Sequential(
            SinusoidalPosEmb(time_dim),
            nn.Linear(time_dim, time_dim * 2),
            nn.Mish(),
            nn.Linear(time_dim * 2, time_dim),
        )
        if residual_style:
            model = ResidualMLP
        else:
            model = MLP
        if cond_mlp_dims is not None:
            self.cond_mlp = MLP(
                [cond_dim] + cond_mlp_dims,
                activation_type=activation_type,
                out_activation_type="Identity",
            )
            input_dim = time_dim + action_dim * horizon_steps + cond_mlp_dims[-1]
        else:
            input_dim = time_dim + action_dim * horizon_steps + cond_dim
        self.mlp_mean = model(
            [input_dim] + mlp_dims + [output_dim],
            activation_type=activation_type,
            out_activation_type=out_activation_type,
            use_layernorm=use_layernorm,
        )
        self.time_dim = time_dim

    def forward(
        self,
        x,
        time,
        cond,
        **kwargs,
    ):
        """
        x: (B, Ta, Da)
        time: (B,) or int, diffusion step
        cond: dict with observation keys; more recent obs at the end
            state: (B, To, Do)
        """
        B, Ta, Da = x.shape

        # flatten chunk
        x = x.view(B, -1)

        # flatten history - handle both dict and tensor inputs for backward compatibility
        if isinstance(cond, dict):
            if self.state_key not in cond:
                raise ValueError(f"State key '{self.state_key}' not found in condition dict. Available keys: {list(cond.keys())}")
            state = cond[self.state_key].view(B, -1)
        else:
            # Backward compatibility for direct tensor input
            state = cond.view(B, -1)

        # obs encoder
        if hasattr(self, "cond_mlp"):
            state = self.cond_mlp(state)

        # append time and cond
        time = time.view(B, 1)
        time_emb = self.time_embedding(time).view(B, self.time_dim)
        x = torch.cat([x, time_emb, state], dim=-1)

        # mlp head
        out = self.mlp_mean(x)
        return out.view(B, Ta, Da)