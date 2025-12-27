"""
Visualization utilities for semantic segmentation.

Creates colored segmentation masks and overlay visualizations.
"""

from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from PIL import Image

from .dataset import CITYSCAPES_CLASSES, CITYSCAPES_COLORS

# ImageNet normalization constants
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406])
IMAGENET_STD = np.array([0.229, 0.224, 0.225])


def denormalize_image(image: np.ndarray) -> np.ndarray:
    """
    Denormalize an ImageNet-normalized image back to [0, 255] range.
    
    Args:
        image: Normalized image [H, W, 3] with ImageNet normalization
        
    Returns:
        Denormalized image [H, W, 3] as uint8
    """
    # Handle channel-first format
    if image.shape[0] == 3:
        image = image.transpose(1, 2, 0)
    
    # Check if image appears to be ImageNet normalized (has negative values or values > 1)
    if image.min() < 0 or image.max() > 1.5:
        # Denormalize: image = image * std + mean
        image = image * IMAGENET_STD + IMAGENET_MEAN
    
    # Clip to [0, 1] and convert to uint8
    image = np.clip(image, 0, 1)
    image = (image * 255).astype(np.uint8)
    
    return image


def create_color_mask(
    mask: Union[np.ndarray, torch.Tensor],
    colors: Optional[np.ndarray] = None,
    ignore_index: int = 255,
) -> np.ndarray:
    """
    Convert a label mask to a color image.
    
    Args:
        mask: Label mask [H, W] with class indices
        colors: Color palette [num_classes, 3] RGB values
        ignore_index: Index to render as black
        
    Returns:
        Color mask [H, W, 3] RGB image
    """
    if colors is None:
        colors = CITYSCAPES_COLORS
        
    if isinstance(mask, torch.Tensor):
        mask = mask.cpu().numpy()
        
    # Create output image
    h, w = mask.shape
    color_mask = np.zeros((h, w, 3), dtype=np.uint8)
    
    # Fill in colors
    for class_id in range(len(colors)):
        color_mask[mask == class_id] = colors[class_id]
    
    # Ignore regions are black
    color_mask[mask == ignore_index] = [0, 0, 0]
    
    return color_mask


def visualize_prediction(
    image: Union[np.ndarray, torch.Tensor],
    prediction: Union[np.ndarray, torch.Tensor],
    ground_truth: Optional[Union[np.ndarray, torch.Tensor]] = None,
    alpha: float = 0.5,
    class_names: Optional[List[str]] = None,
    colors: Optional[np.ndarray] = None,
    figsize: Tuple[int, int] = (16, 8),
    save_path: Optional[str] = None,
) -> Optional[plt.Figure]:
    """
    Visualize segmentation prediction with optional ground truth.
    
    Args:
        image: Input image [H, W, 3] or [3, H, W], range [0, 255] or [0, 1]
        prediction: Predicted labels [H, W]
        ground_truth: Optional ground truth labels [H, W]
        alpha: Overlay transparency
        class_names: List of class names for legend
        colors: Color palette for visualization
        figsize: Figure size
        save_path: Optional path to save figure
        
    Returns:
        Matplotlib figure if save_path is None
    """
    if class_names is None:
        class_names = CITYSCAPES_CLASSES
    if colors is None:
        colors = CITYSCAPES_COLORS
        
    # Convert tensors to numpy
    if isinstance(image, torch.Tensor):
        image = image.cpu().numpy()
    if isinstance(prediction, torch.Tensor):
        prediction = prediction.cpu().numpy()
    if ground_truth is not None and isinstance(ground_truth, torch.Tensor):
        ground_truth = ground_truth.cpu().numpy()
        
    # Denormalize image to [0, 255]
    image = denormalize_image(image)
        
    # Create color masks
    pred_mask = create_color_mask(prediction, colors)
    
    # Determine number of subplots
    n_cols = 3 if ground_truth is not None else 2
    
    fig, axes = plt.subplots(1, n_cols, figsize=figsize)
    
    # Original image
    axes[0].imshow(image)
    axes[0].set_title("Input Image", fontsize=14)
    axes[0].axis("off")
    
    # Prediction overlay
    overlay = (image * (1 - alpha) + pred_mask * alpha).astype(np.uint8)
    axes[1].imshow(overlay)
    axes[1].set_title("Prediction", fontsize=14)
    axes[1].axis("off")
    
    # Ground truth (if provided)
    if ground_truth is not None:
        gt_mask = create_color_mask(ground_truth, colors)
        gt_overlay = (image * (1 - alpha) + gt_mask * alpha).astype(np.uint8)
        axes[2].imshow(gt_overlay)
        axes[2].set_title("Ground Truth", fontsize=14)
        axes[2].axis("off")
    
    # Add legend with present classes
    present_classes = np.unique(prediction)
    if ground_truth is not None:
        present_classes = np.union1d(present_classes, np.unique(ground_truth))
    present_classes = present_classes[present_classes < len(class_names)]
    
    patches = []
    for class_id in present_classes:
        color = colors[class_id] / 255.0
        patches.append(mpatches.Patch(color=color, label=class_names[class_id]))
    
    if patches:
        fig.legend(
            handles=patches,
            loc="center right",
            bbox_to_anchor=(1.15, 0.5),
            fontsize=10,
        )
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches="tight", dpi=150)
        plt.close()
        return None
    
    return fig


def create_comparison_grid(
    images: List[np.ndarray],
    predictions: List[np.ndarray],
    ground_truths: Optional[List[np.ndarray]] = None,
    class_names: Optional[List[str]] = None,
    colors: Optional[np.ndarray] = None,
    n_cols: int = 4,
    cell_size: Tuple[int, int] = (4, 3),
    save_path: Optional[str] = None,
) -> Optional[plt.Figure]:
    """
    Create a grid of prediction comparisons.
    
    Args:
        images: List of input images
        predictions: List of predicted masks
        ground_truths: Optional list of ground truth masks
        class_names: Class names for legend
        colors: Color palette
        n_cols: Number of columns in grid
        cell_size: Size of each cell (width, height)
        save_path: Optional path to save figure
        
    Returns:
        Matplotlib figure if save_path is None
    """
    if class_names is None:
        class_names = CITYSCAPES_CLASSES
    if colors is None:
        colors = CITYSCAPES_COLORS
        
    n_samples = len(images)
    n_rows_per_sample = 2 if ground_truths is None else 3
    n_rows = (n_samples // n_cols + (1 if n_samples % n_cols else 0)) * n_rows_per_sample
    
    figsize = (n_cols * cell_size[0], n_rows * cell_size[1])
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    
    if n_rows == 1:
        axes = axes.reshape(1, -1)
    if n_cols == 1:
        axes = axes.reshape(-1, 1)
    
    for idx in range(n_samples):
        col = idx % n_cols
        base_row = (idx // n_cols) * n_rows_per_sample
        
        image = images[idx]
        pred = predictions[idx]
        
        if isinstance(image, torch.Tensor):
            image = image.cpu().numpy()
        if isinstance(pred, torch.Tensor):
            pred = pred.cpu().numpy()
            
        # Denormalize image to [0, 255]
        image = denormalize_image(image)
            
        pred_mask = create_color_mask(pred, colors)
        
        # Image
        axes[base_row, col].imshow(image)
        axes[base_row, col].axis("off")
        if idx < n_cols:
            axes[base_row, col].set_title("Input", fontsize=10)
        
        # Prediction
        axes[base_row + 1, col].imshow(pred_mask)
        axes[base_row + 1, col].axis("off")
        if idx < n_cols:
            axes[base_row + 1, col].set_title("Prediction", fontsize=10)
        
        # Ground truth
        if ground_truths is not None:
            gt = ground_truths[idx]
            if isinstance(gt, torch.Tensor):
                gt = gt.cpu().numpy()
            gt_mask = create_color_mask(gt, colors)
            axes[base_row + 2, col].imshow(gt_mask)
            axes[base_row + 2, col].axis("off")
            if idx < n_cols:
                axes[base_row + 2, col].set_title("Ground Truth", fontsize=10)
    
    # Hide unused axes
    for row in range(n_rows):
        for col in range(n_cols):
            if row >= len(images) * n_rows_per_sample // n_cols * n_rows_per_sample:
                axes[row, col].axis("off")
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches="tight", dpi=150)
        plt.close()
        return None
    
    return fig


def plot_class_distribution(
    metrics,
    class_names: Optional[List[str]] = None,
    colors: Optional[np.ndarray] = None,
    save_path: Optional[str] = None,
) -> Optional[plt.Figure]:
    """
    Plot per-class IoU distribution.
    
    Args:
        metrics: SegmentationMetrics instance
        class_names: Class names
        colors: Color palette
        save_path: Optional path to save figure
        
    Returns:
        Matplotlib figure if save_path is None
    """
    if class_names is None:
        class_names = CITYSCAPES_CLASSES
    if colors is None:
        colors = CITYSCAPES_COLORS
        
    class_iou = metrics.compute_class_iou()
    
    # Filter valid IoUs
    names = []
    ious = []
    bar_colors = []
    
    for i, name in enumerate(class_names):
        if name in class_iou and not np.isnan(class_iou[name]):
            names.append(name)
            ious.append(class_iou[name])
            bar_colors.append(colors[i] / 255.0)
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    x = np.arange(len(names))
    bars = ax.bar(x, ious, color=bar_colors, edgecolor="black", linewidth=0.5)
    
    ax.set_xlabel("Class", fontsize=12)
    ax.set_ylabel("IoU", fontsize=12)
    ax.set_title(f"Per-Class IoU (mIoU: {np.mean(ious):.4f})", fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=45, ha="right", fontsize=10)
    ax.set_ylim(0, 1)
    ax.axhline(y=np.mean(ious), color="red", linestyle="--", label=f"mIoU: {np.mean(ious):.4f}")
    ax.legend()
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches="tight", dpi=150)
        plt.close()
        return None
    
    return fig


if __name__ == "__main__":
    # Quick test
    print("Testing visualization utilities...")
    
    # Create dummy data
    image = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
    prediction = np.random.randint(0, 19, (512, 512), dtype=np.uint8)
    ground_truth = np.random.randint(0, 19, (512, 512), dtype=np.uint8)
    
    # Test visualization
    fig = visualize_prediction(image, prediction, ground_truth)
    print("Visualization created successfully")
    plt.close(fig)
