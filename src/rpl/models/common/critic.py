"""
Critic networks - Updated for flexible observations.

"""

from typing import Union
import torch
import einops
from copy import deepcopy

from rpl.models.common.mlp import MLP, ResidualMLP
from rpl.models.common.modules import SpatialEmb, RandomShiftsAug


class CriticObs(torch.nn.Module):
    """State-only critic network."""

    def __init__(
        self,
        cond_dim,
        mlp_dims,
        activation_type="Mish",
        use_layernorm=False,
        residual_style=False,
        state_key="state",
        **kwargs,
    ):
        super().__init__()
        self.state_key = state_key
        mlp_dims = [cond_dim] + mlp_dims + [1]
        if residual_style:
            model = ResidualMLP
        else:
            model = MLP
        self.Q1 = model(
            mlp_dims,
            activation_type=activation_type,
            out_activation_type="Identity",
            use_layernorm=use_layernorm,
        )

    def forward(self, cond: Union[dict, torch.Tensor]):
        """
        cond: dict with observation keys; more recent obs at the end
            state: (B, To, Do)
            or (B, num_feature) from ViT encoder
        """
        if isinstance(cond, dict):
            if self.state_key not in cond:
                raise ValueError(f"State key '{self.state_key}' not found in condition dict. Available keys: {list(cond.keys())}")
            B = cond[self.state_key].shape[0]
            # flatten history
            state = cond[self.state_key].view(B, -1)
        else:
            state = cond
        q1 = self.Q1(state)
        return q1


class CriticObsAct(torch.nn.Module):
    """State-action double critic network."""

    def __init__(
        self,
        cond_dim,
        mlp_dims,
        action_dim,
        action_steps=1,
        activation_type="Mish",
        use_layernorm=False,
        residual_style=False,
        double_q=True,
        state_key="state",
        **kwargs,
    ):
        super().__init__()
        self.state_key = state_key
        mlp_dims = [cond_dim + action_dim * action_steps] + mlp_dims + [1]
        if residual_style:
            model = ResidualMLP
        else:
            model = MLP
        self.Q1 = model(
            mlp_dims,
            activation_type=activation_type,
            out_activation_type="Identity",
            use_layernorm=use_layernorm,
        )
        if double_q:
            self.Q2 = model(
                mlp_dims,
                activation_type=activation_type,
                out_activation_type="Identity",
                use_layernorm=use_layernorm,
            )
        print(f"[CRITIC INIT] cond_dim={cond_dim}, action_dim={action_dim}, action_steps={action_steps}")

    def forward(self, cond: dict, action):
        """
        cond: dict with observation keys; more recent obs at the end
            state: (B, To, Do)
        action: (B, Ta, Da)
        """
        if self.state_key not in cond:
            raise ValueError(f"State key '{self.state_key}' not found in condition dict. Available keys: {list(cond.keys())}")
        
        B = cond[self.state_key].shape[0]

        # flatten history
        state = cond[self.state_key].view(B, -1)

        # flatten action
        action = action.view(B, -1)

        x = torch.cat((state, action), dim=-1)
        if hasattr(self, "Q2"):
            q1 = self.Q1(x)
            q2 = self.Q2(x)
            return q1.squeeze(1), q2.squeeze(1)
        else:
            q1 = self.Q1(x)
            return q1.squeeze(1)


class ViTCritic(CriticObs):
    """ViT + MLP, state only - Updated for flexible observations"""

    def __init__(
        self,
        backbone,
        cond_dim,
        img_cond_steps=1,
        spatial_emb=128,
        dropout=0,
        augment=False,
        num_img=1,
        img_key="rgb",
        state_key="state",
        **kwargs,
    ):
        # update input dim to mlp
        mlp_obs_dim = spatial_emb * num_img + cond_dim
        super().__init__(cond_dim=mlp_obs_dim, state_key=state_key, **kwargs)
        self.backbone = backbone
        self.num_img = num_img
        self.img_cond_steps = img_cond_steps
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
            self.compress = SpatialEmb(
                num_patch=self.backbone.num_patch,
                patch_dim=self.backbone.patch_repr_dim,
                prop_dim=cond_dim,
                proj_dim=spatial_emb,
                dropout=dropout,
            )
        if augment:
            self.aug = RandomShiftsAug(pad=4)
        self.augment = augment
        self.img_key = img_key
        # state_key is inherited from parent class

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
        cond: dict,
        no_augment=False,
    ):
        """
        cond: dict with observation keys; more recent obs at the end
            state: (B, To, Do)
            img_key: (B, To, C, H, W) or (B, To, H, W, C)
        no_augment: whether to skip augmentation

        TODO long term: more flexible handling of cond
        """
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
            B, T_rgb, C, H, W = img.shape
        elif img.dim() == 4:
            B_img, C, H, W = img.shape
            T_rgb = 1
            img = img.unsqueeze(1)  # Add time dimension
        else:
            raise ValueError(f"Unexpected image tensor shape: {img.shape}")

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
            if self.augment and not no_augment:
                rgb1 = self.aug(rgb1)
                rgb2 = self.aug(rgb2)
            feat1 = self.backbone(rgb1)
            feat2 = self.backbone(rgb2)
            feat1 = self.compress1.forward(feat1, state)
            feat2 = self.compress2.forward(feat2, state)
            feat = torch.cat([feat1, feat2], dim=-1)
        else:  # single image
            if self.augment and not no_augment:
                rgb = self.aug(rgb)  # uint8 -> float32
            feat = self.backbone(rgb)
            feat = self.compress.forward(feat, state)
        feat = torch.cat([feat, state], dim=-1)
        return super().forward(feat)


class ViTCriticObsAct(CriticObsAct):
    """ViT + MLP, state-action critic - Updated for flexible observations"""

    def __init__(
        self,
        backbone,
        cond_dim,
        action_dim,
        action_steps=1,
        img_cond_steps=1,
        spatial_emb=128,
        dropout=0,
        augment=False,
        num_img=1,
        img_key="rgb",
        state_key="state",
        **kwargs,
    ):
        # update input dim to mlp
        mlp_obs_dim = spatial_emb * num_img + cond_dim
        super().__init__(
            cond_dim=mlp_obs_dim,
            action_dim=action_dim,
            action_steps=action_steps,
            state_key=state_key,
            **kwargs
        )
        self.backbone = backbone
        self.num_img = num_img
        self.img_cond_steps = img_cond_steps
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
            self.compress = SpatialEmb(
                num_patch=self.backbone.num_patch,
                patch_dim=self.backbone.patch_repr_dim,
                prop_dim=cond_dim,
                proj_dim=spatial_emb,
                dropout=dropout,
            )
        if augment:
            self.aug = RandomShiftsAug(pad=4)
        self.augment = augment
        self.img_key = img_key
        # state_key is inherited from parent class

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
        cond: dict,
        action,
        no_augment=False,
    ):
        """
        cond: dict with observation keys; more recent obs at the end
            state: (B, To, Do)
            img_key: (B, To, C, H, W) or (B, To, H, W, C)
        action: (B, Ta, Da)
        no_augment: whether to skip augmentation

        TODO long term: more flexible handling of cond
        """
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
            B, T_rgb, C, H, W = img.shape
        elif img.dim() == 4:
            B_img, C, H, W = img.shape
            T_rgb = 1
            img = img.unsqueeze(1)  # Add time dimension
        else:
            raise ValueError(f"Unexpected image tensor shape: {img.shape}")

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
            if self.augment and not no_augment:
                rgb1 = self.aug(rgb1)
                rgb2 = self.aug(rgb2)
            feat1 = self.backbone(rgb1)
            feat2 = self.backbone(rgb2)
            feat1 = self.compress1.forward(feat1, state)
            feat2 = self.compress2.forward(feat2, state)
            feat = torch.cat([feat1, feat2], dim=-1)
        else:  # single image
            if self.augment and not no_augment:
                rgb = self.aug(rgb)  # uint8 -> float32
            feat = self.backbone(rgb)
            feat = self.compress.forward(feat, state)
        feat = torch.cat([feat, state], dim=-1)
        
        # Create modified cond dict with processed features for parent forward
        processed_cond = {self.state_key: feat}
        return super().forward(processed_cond, action)