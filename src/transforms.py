"""
Data augmentation transforms for Cityscapes training.

Uses Albumentations library for efficient image transformations
with proper handling of both image and mask.
"""

from typing import Dict, List, Optional, Tuple

import albumentations as A
from albumentations.pytorch import ToTensorV2
import numpy as np


def get_train_transforms(
    image_size: Tuple[int, int] = (512, 512),
    mean: Tuple[float, ...] = (0.485, 0.456, 0.406),
    std: Tuple[float, ...] = (0.229, 0.224, 0.225),
    scale_range: Tuple[float, float] = (0.5, 2.0),
    use_color_jitter: bool = True,
) -> A.Compose:
    """
    Get training data augmentation transforms.
    
    Implements augmentations as specified in the project proposal:
    - Random horizontal flip
    - Random scaling (0.5-2.0x)
    - Random crop to target size
    - Color jittering
    - Normalization
    
    Args:
        image_size: Target image size (H, W)
        mean: ImageNet mean for normalization
        std: ImageNet std for normalization
        scale_range: Range for random scaling
        use_color_jitter: Whether to apply color jittering
        
    Returns:
        Albumentations Compose transform
    """
    transforms_list = []
    
    # Random scaling
    transforms_list.append(
        A.RandomScale(
            scale_limit=(scale_range[0] - 1.0, scale_range[1] - 1.0),
            interpolation=1,  # cv2.INTER_LINEAR
            p=1.0,
        )
    )
    
    # Pad if image is smaller than crop size (after scaling down)
    transforms_list.append(
        A.PadIfNeeded(
            min_height=image_size[0],
            min_width=image_size[1],
            border_mode=0,  # cv2.BORDER_CONSTANT
            fill=0,
            fill_mask=255,  # Ignore index for padded regions
        )
    )
    
    # Random crop
    transforms_list.append(
        A.RandomCrop(
            height=image_size[0],
            width=image_size[1],
        )
    )
    
    # Random horizontal flip
    transforms_list.append(
        A.HorizontalFlip(p=0.5)
    )
    
    # Color jittering
    if use_color_jitter:
        transforms_list.append(
            A.ColorJitter(
                brightness=0.2,
                contrast=0.2,
                saturation=0.2,
                hue=0.1,
                p=0.5,
            )
        )
    
    # Normalization and tensor conversion
    transforms_list.extend([
        A.Normalize(mean=mean, std=std),
        ToTensorV2(),
    ])
    
    return A.Compose(transforms_list)


def get_val_transforms(
    image_size: Tuple[int, int] = (512, 512),
    mean: Tuple[float, ...] = (0.485, 0.456, 0.406),
    std: Tuple[float, ...] = (0.229, 0.224, 0.225),
) -> A.Compose:
    """
    Get validation/test data transforms.
    
    Only applies deterministic transforms:
    - Resize to target size
    - Normalization
    
    Args:
        image_size: Target image size (H, W)
        mean: ImageNet mean for normalization
        std: ImageNet std for normalization
        
    Returns:
        Albumentations Compose transform
    """
    return A.Compose([
        A.Resize(height=image_size[0], width=image_size[1]),
        A.Normalize(mean=mean, std=std),
        ToTensorV2(),
    ])


def get_inference_transforms(
    image_size: Tuple[int, int] = (512, 512),
    mean: Tuple[float, ...] = (0.485, 0.456, 0.406),
    std: Tuple[float, ...] = (0.229, 0.224, 0.225),
) -> A.Compose:
    """
    Get inference transforms (same as validation).
    
    Args:
        image_size: Target image size (H, W)
        mean: ImageNet mean for normalization
        std: ImageNet std for normalization
        
    Returns:
        Albumentations Compose transform
    """
    return get_val_transforms(image_size, mean, std)


def denormalize(
    image: np.ndarray,
    mean: Tuple[float, ...] = (0.485, 0.456, 0.406),
    std: Tuple[float, ...] = (0.229, 0.224, 0.225),
) -> np.ndarray:
    """
    Denormalize an image for visualization.
    
    Args:
        image: Normalized image [C, H, W] or [H, W, C]
        mean: Mean used for normalization
        std: Std used for normalization
        
    Returns:
        Denormalized image [H, W, C] in range [0, 255]
    """
    if image.shape[0] == 3:  # [C, H, W] -> [H, W, C]
        image = image.transpose(1, 2, 0)
    
    mean = np.array(mean)
    std = np.array(std)
    
    image = image * std + mean
    image = np.clip(image * 255, 0, 255).astype(np.uint8)
    
    return image


if __name__ == "__main__":
    # Quick test
    import cv2
    
    print("Testing transforms...")
    
    # Create dummy image and mask
    image = np.random.randint(0, 255, (1024, 2048, 3), dtype=np.uint8)
    mask = np.random.randint(0, 19, (1024, 2048), dtype=np.uint8)
    
    # Test train transforms
    train_tf = get_train_transforms()
    result = train_tf(image=image, mask=mask)
    print(f"Train - Image shape: {result['image'].shape}, Mask shape: {result['mask'].shape}")
    
    # Test val transforms
    val_tf = get_val_transforms()
    result = val_tf(image=image, mask=mask)
    print(f"Val - Image shape: {result['image'].shape}, Mask shape: {result['mask'].shape}")
