"""
General HuggingFace vision encoder wrappers for diffusion policies.
"""

import torch
import torch.nn as nn
from transformers import AutoModel, AutoConfig
from abc import ABC, abstractmethod
import math


class BaseHFVisionEncoder(nn.Module, ABC):
    """Base class for HuggingFace vision encoders"""
    
    def __init__(
        self,
        model_name,
        obs_shape=None,  # Keep for compatibility
        num_channel=3,
        img_h=96,
        img_w=96,
        freeze_backbone=False,
        feature_dim=None,  # If None, uses model's default
        **kwargs
    ):
        super().__init__()
        
        self.model_name = model_name
        self.img_h = img_h
        self.img_w = img_w
        
        # Load pretrained model
        self.backbone = AutoModel.from_pretrained(model_name, **kwargs)
        
        # Freeze backbone if requested
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
        
        # Get model config
        self.config = AutoConfig.from_pretrained(model_name)
        
        # Set up model-specific attributes
        self._setup_model_attributes()
        
        # Optional projection layer
        if feature_dim is not None and feature_dim != self.backbone_dim:
            self.projection = nn.Linear(self.backbone_dim, feature_dim)
            self.patch_repr_dim = feature_dim
            self.repr_dim = feature_dim * self.num_patch
        else:
            self.projection = None

    @abstractmethod
    def _setup_model_attributes(self):
        """Setup model-specific attributes like backbone_dim, num_patch, etc."""
        pass
    
    @abstractmethod
    def _extract_features(self, outputs):
        """Extract features from model outputs and format as [B, num_patches, feature_dim]"""
        pass

    def forward(self, x, flatten=False):
        """
        Args:
            x: Input images [B, C, H, W] 
            flatten: Whether to flatten spatial dimensions
        
        Returns:
            features: [B, num_patches, feature_dim] or [B, num_patches * feature_dim]
        """
        # Forward through backbone
        outputs = self.backbone(x)
        
        # Extract features in patch format
        features = self._extract_features(outputs)
        
        # Apply projection if configured
        if self.projection is not None:
            features = self.projection(features)
            
        if flatten:
            features = features.flatten(1, 2)
            
        return features


class HFResNetEncoder(BaseHFVisionEncoder):
    """HuggingFace ResNet encoder wrapper"""
    
    def _setup_model_attributes(self):
        # Get backbone dimension
        if hasattr(self.config, 'hidden_sizes'):
            self.backbone_dim = self.config.hidden_sizes[-1]
        elif hasattr(self.config, 'hidden_size'):
            self.backbone_dim = self.config.hidden_size
        else:
            # Fallback for ResNet-50 
            self.backbone_dim = 2048
            
        # For compatibility with existing spatial embedding code
        # We'll reshape the ResNet features to look like ViT patches
        patch_h = patch_w = 12  # Configurable patch grid
        self.adaptive_pool = nn.AdaptiveAvgPool2d((patch_h, patch_w))
        self.num_patch = patch_h * patch_w
        self.patch_repr_dim = self.backbone_dim
        self.repr_dim = self.backbone_dim * self.num_patch
    
    def _extract_features(self, outputs):
        # Get the last hidden states (feature maps before final pooling)
        if hasattr(outputs, 'last_hidden_state'):
            features = outputs.last_hidden_state
        elif hasattr(outputs, 'feature_maps'):
            features = outputs.feature_maps[-1]
        else:
            # Some models return features directly
            features = outputs.last_hidden_state
            
        # If features are 4D [B, C, H, W], process them
        if len(features.shape) == 4:
            # Apply adaptive pooling to get consistent patch count
            features = self.adaptive_pool(features)  # [B, C, patch_h, patch_w]
            # Reshape to patch format: [B, num_patches, feature_dim]
            B, C, H, W = features.shape
            features = features.view(B, C, H * W).transpose(1, 2)  # [B, num_patches, C]
        
        return features


class HFSwinEncoder(BaseHFVisionEncoder):
    """HuggingFace Swin Transformer encoder wrapper"""
    
    def _setup_model_attributes(self):
        # Swin transformer config
        if hasattr(self.config, 'hidden_size'):
            self.backbone_dim = self.config.hidden_size
        elif hasattr(self.config, 'embed_dim'):
            self.backbone_dim = self.config.embed_dim
        else:
            # Fallback
            self.backbone_dim = 768
            
        # Calculate number of patches based on Swin's patch merging
        # Swin typically uses 4x4 patches with hierarchical merging
        patch_size = getattr(self.config, 'patch_size', 4)
        num_patches_per_dim = self.img_h // patch_size
        
        # Swin has multiple stages, we'll use the final stage
        # which typically has the image divided into fewer, larger patches
        final_stage_factor = 2 ** (getattr(self.config, 'num_stages', 4) - 1)
        self.num_patch = (num_patches_per_dim // final_stage_factor) ** 2
        self.patch_repr_dim = self.backbone_dim
        self.repr_dim = self.backbone_dim * self.num_patch
    
    def _extract_features(self, outputs):
        # Swin outputs are typically already in [B, num_patches, hidden_dim] format
        if hasattr(outputs, 'last_hidden_state'):
            features = outputs.last_hidden_state
        elif hasattr(outputs, 'hidden_states'):
            features = outputs.hidden_states[-1]  # Last layer
        else:
            features = outputs.last_hidden_state
            
        return features


class HFViTEncoder(BaseHFVisionEncoder):
    """HuggingFace ViT encoder wrapper (for completeness)"""
    
    def _setup_model_attributes(self):
        # ViT config
        self.backbone_dim = getattr(self.config, 'hidden_size', 768)
        
        # Calculate patches
        patch_size = getattr(self.config, 'patch_size', 16)
        self.num_patch = (self.img_h // patch_size) * (self.img_w // patch_size)
        self.patch_repr_dim = self.backbone_dim
        self.repr_dim = self.backbone_dim * self.num_patch
    
    def _extract_features(self, outputs):
        # ViT outputs are in [B, num_patches + 1, hidden_dim] format
        # We exclude the CLS token (first token)
        features = outputs.last_hidden_state[:, 1:, :]  # Skip CLS token
        return features


class HFConvNeXtEncoder(BaseHFVisionEncoder):
    """HuggingFace ConvNeXt encoder wrapper"""
    
    def _setup_model_attributes(self):
        # ConvNeXt config
        if hasattr(self.config, 'hidden_sizes'):
            self.backbone_dim = self.config.hidden_sizes[-1]
        else:
            self.backbone_dim = 768  # Fallback
            
        # ConvNeXt outputs feature maps, we'll adaptively pool them
        patch_h = patch_w = 12
        self.adaptive_pool = nn.AdaptiveAvgPool2d((patch_h, patch_w))
        self.num_patch = patch_h * patch_w
        self.patch_repr_dim = self.backbone_dim
        self.repr_dim = self.backbone_dim * self.num_patch
    
    def _extract_features(self, outputs):
        # ConvNeXt outputs feature maps
        if hasattr(outputs, 'last_hidden_state'):
            features = outputs.last_hidden_state
        elif hasattr(outputs, 'feature_maps'):
            features = outputs.feature_maps[-1]
        else:
            features = outputs.last_hidden_state
            
        # Process 4D feature maps
        if len(features.shape) == 4:
            features = self.adaptive_pool(features)
            B, C, H, W = features.shape
            features = features.view(B, C, H * W).transpose(1, 2)
        
        return features


class HFDiNATEncoder(BaseHFVisionEncoder):
    """HuggingFace DiNAT (Dilated Neighborhood Attention Transformer) encoder wrapper"""
    
    def _setup_model_attributes(self):
        # DiNAT config
        if hasattr(self.config, 'embed_dim'):
            self.backbone_dim = self.config.embed_dim
        elif hasattr(self.config, 'hidden_size'):
            self.backbone_dim = self.config.hidden_size
        else:
            self.backbone_dim = 768
            
        # DiNAT structure similar to Swin
        patch_size = getattr(self.config, 'patch_size', 4)
        num_patches_per_dim = self.img_h // patch_size
        
        # Account for hierarchical structure
        num_levels = getattr(self.config, 'num_levels', 4)
        final_stage_factor = 2 ** (num_levels - 1)
        self.num_patch = (num_patches_per_dim // final_stage_factor) ** 2
        self.patch_repr_dim = self.backbone_dim
        self.repr_dim = self.backbone_dim * self.num_patch
    
    def _extract_features(self, outputs):
        # Similar to Swin
        if hasattr(outputs, 'last_hidden_state'):
            features = outputs.last_hidden_state
        elif hasattr(outputs, 'hidden_states'):
            features = outputs.hidden_states[-1]
        else:
            features = outputs.last_hidden_state
            
        return features


class HFDinoV2Encoder(BaseHFVisionEncoder):
    """HuggingFace DINOv2 encoder wrapper"""
    
    def _setup_model_attributes(self):
        # DINOv2 config
        self.backbone_dim = getattr(self.config, 'hidden_size', 768)
        
        # Calculate patches for DINOv2
        # DINOv2 uses 14x14 patches by default for 224x224 images
        patch_size = getattr(self.config, 'patch_size', 14)
        self.num_patch = (self.img_h // patch_size) * (self.img_w // patch_size)
        
        # Handle case where image size doesn't divide evenly by patch size
        # DINOv2 can handle variable input sizes through interpolation
        if self.img_h % patch_size != 0 or self.img_w % patch_size != 0:
            # Calculate effective patches after interpolation
            # DINOv2 will interpolate position embeddings to match input size
            self.num_patch = (self.img_h // patch_size) * (self.img_w // patch_size)
            if self.img_h % patch_size != 0:
                self.num_patch += self.img_w // patch_size
            if self.img_w % patch_size != 0:
                self.num_patch += self.img_h // patch_size
            if self.img_h % patch_size != 0 and self.img_w % patch_size != 0:
                self.num_patch += 1
        
        self.patch_repr_dim = self.backbone_dim
        self.repr_dim = self.backbone_dim * self.num_patch
    
    def _extract_features(self, outputs):
        # DINOv2 outputs are in [B, num_patches + 1, hidden_dim] format
        # Similar to ViT, we exclude the CLS token (first token)
        if hasattr(outputs, 'last_hidden_state'):
            features = outputs.last_hidden_state[:, 1:, :]  # Skip CLS token
        elif hasattr(outputs, 'hidden_states'):
            features = outputs.hidden_states[-1][:, 1:, :]  # Skip CLS token
        else:
            features = outputs.last_hidden_state[:, 1:, :]
            
        return features


# Factory function for easy instantiation
def create_hf_vision_encoder(model_name, **kwargs):
    """Factory function to create appropriate encoder based on model name"""
    
    model_name_lower = model_name.lower()
    
    if 'resnet' in model_name_lower:
        return HFResNetEncoder(model_name, **kwargs)
    elif 'swin' in model_name_lower:
        return HFSwinEncoder(model_name, **kwargs)
    elif 'vit' in model_name_lower or 'vision-transformer' in model_name_lower:
        return HFViTEncoder(model_name, **kwargs)
    elif 'convnext' in model_name_lower:
        return HFConvNeXtEncoder(model_name, **kwargs)
    elif 'dinat' in model_name_lower:
        return HFDiNATEncoder(model_name, **kwargs)
    elif 'dinov2' in model_name_lower or 'dino-v2' in model_name_lower or 'dino_v2' in model_name_lower:
        return HFDinoV2Encoder(model_name, **kwargs)
    else:
        # Default to base class with ResNet-like behavior
        print(f"Warning: Unknown model type for {model_name}, using ResNet-like encoder")
        return HFResNetEncoder(model_name, **kwargs)