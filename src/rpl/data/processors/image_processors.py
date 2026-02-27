import torch
import torchvision.transforms as T
from transformers import AutoImageProcessor
import numpy as np

class HFAutoImageProcessor:
    def __init__(self, pretrained_model=None, processor=None, **kwargs):
        """
        A simple wrapper around HuggingFace ImageProcessors to make them easier to use.

        Args:
            pretrained_model (str, optional): HF model name or path.
            processor (optional): Explicit processor class to use (e.g., ViTImageProcessor).
            kwargs: Passed to the processor class if not loading from pretrained.
        """
        if pretrained_model:
            self.processor = AutoImageProcessor.from_pretrained(pretrained_model, **kwargs)
        elif processor:
            self.processor = processor
        else:
            raise ValueError("Must specify either pretrained_model or processor.")

    def process(self, image, **kwargs):
        """
        Processes the input image(s) and returns just the pixel_values tensor.

        Args:
            image: A single image or batch (as a NumPy array, torch tensor, etc.)
                   Can be shape (C, H, W), (B, C, H, W), or (B, T, C, H, W)
            kwargs: Additional arguments for the processor.

        Returns:
            torch.Tensor: Pixel values tensor with same batch shape as input.
        """
        orig_shape = image.shape

        # Convert to numpy if needed
        if isinstance(image, torch.Tensor):
            image = image.cpu().numpy()

        # Handle 5D input: (B, T, C, H, W)
        if len(orig_shape) == 5:
            B, T, C, H, W = orig_shape
            image = image.reshape(B * T, C, H, W)
            output = self.processor(images=image, return_tensors="pt", **kwargs)
            pixel_values = output["pixel_values"]
            return pixel_values.reshape(B, T, *pixel_values.shape[1:])

        # Handle normal cases (single or batch)
        output = self.processor(images=image, return_tensors="pt", **kwargs)
        return output["pixel_values"].squeeze(0)


class TorchvisionImageProcessor:
    def __init__(self,
                 resize: bool = True,
                 size: tuple = (96, 96),
                 normalize: bool = True,
                 normalize_mean: list = [0.485, 0.456, 0.406],
                 normalize_std: list = [0.229, 0.224, 0.225],
                 rescale: bool = True):
        """
        Torchvision-based image processor that handles HWC/CHW inputs.
        """
        self.resize = resize
        self.size = size
        self.normalize = normalize
        self.normalize_mean = normalize_mean
        self.normalize_std = normalize_std
        self.rescale = rescale

        self._resize_tf = T.Resize(size, interpolation=T.InterpolationMode.BILINEAR)
        self._normalize_tf = T.Normalize(mean=normalize_mean, std=normalize_std)

    def process(self, image) -> torch.Tensor:
        """
        Processes an image or batch of images.

        Args:
            image: (C, H, W), (B, C, H, W), or (B, T, C, H, W) - can be torch.Tensor or numpy.ndarray

        Returns:
            torch.Tensor
        """
        # Convert numpy array to torch tensor if needed
        if isinstance(image, np.ndarray):
            image = torch.from_numpy(image.copy())
        
        # Get number of dimensions (works for both tensor and ndarray)
        num_dims = image.dim() if hasattr(image, 'dim') else image.ndim

        def _prepare(img):
            # Convert from HWC to CHW if needed
            if img.dim() == 3 and img.shape[0] != 3 and img.shape[-1] == 3:
                img = img.permute(2, 0, 1)  # HWC -> CHW

            # Assert the image is now CHW
            assert img.shape[0] == 3, f"Expected 3 channels after conversion, got shape {img.shape}"

            if self.resize:
                img = self._resize_tf(img)

            # Rescale if values in [0, 255]
            if self.rescale:
                if img.max() > 1.5:
                    img = img / 255.0

            if self.normalize:
                img = self._normalize_tf(img)

            return img

        # Apply to batch or single image
        if num_dims == 5:  # (B, T, C, H, W) or (B, T, H, W, C)
            B, T = image.shape[0], image.shape[1]
            image = image.view(B * T, *image.shape[2:])
            processed = torch.stack([_prepare(img) for img in image])
            return processed.view(B, T, *processed.shape[1:])

        elif num_dims == 4:
            return torch.stack([_prepare(img) for img in image])

        elif num_dims == 3:
            return _prepare(image)

        else:
            raise ValueError(f"Unsupported image shape: {image.shape}")