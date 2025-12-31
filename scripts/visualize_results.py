#!/usr/bin/env python
"""
Visualization script for segmentation results and boundary weighting.
"""

import argparse
import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.model import SegFormerWrapper
from src.transforms import get_val_transforms
from src.losses import TanhWeightedLoss
from src.dataset import convert_label_to_trainid
import yaml

def _load_config() -> dict:
    """Load configuration from config.yaml."""
    config_path = Path(__file__).parent.parent / "config" / "config.yaml"
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def _init_cityscapes_constants():
    """Initialize Cityscapes constants from config."""
    config = _load_config()
    classes_config = config.get("classes", {})
    
    # Load label map (convert string keys to int)
    label_map = {}
    for k, v in classes_config.get("label_map", {}).items():
        label_map[int(k)] = v
    # Add license plate mapping (not in config as YAML doesn't support -1 as key easily)
    label_map[-1] = 255
    
    # Load class names
    class_names = classes_config.get("names", [])
    
    # Load colors
    colors = np.array(classes_config.get("colors", []), dtype=np.uint8)
    
    return label_map, class_names, colors


*_, CITYSCAPES_COLORS = _init_cityscapes_constants()



def colorize_mask(mask):
    """Convert label mask to RGB using Cityscapes palette."""
    h, w = mask.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    for label_id in range(19):
        rgb[mask == label_id] = CITYSCAPES_COLORS[label_id]
    return rgb


def load_model(checkpoint_path, device='cuda'):
    """Load a trained model from checkpoint."""
    model = SegFormerWrapper(num_classes=19, pretrained=True)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    return model


def predict_mask(model, image_path, device='cuda'):
    """Run inference on an image."""
    transform = get_val_transforms()
    
    # Load and transform image
    image = Image.open(image_path).convert('RGB')
    original_size = image.size  # (width, height)
    
    transformed = transform(image=np.array(image))
    image_tensor = transformed['image'].unsqueeze(0).to(device)
    
    # Predict
    with torch.no_grad():
        outputs = model(image_tensor, return_loss=False)
        logits = outputs['logits']  # Extract logits from dict
        pred = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy()
    
    # Resize back to original size
    pred_resized = Image.fromarray(pred.astype(np.uint8)).resize(
        original_size, Image.NEAREST
    )
    
    return np.array(pred_resized)


def compute_boundary_weights(labels_path, sigma=10.0):
    """Compute boundary weights for a label mask."""
    # Load label mask
    labels = np.array(Image.open(labels_path))
    # Convert original Cityscapes IDs (0-33) to training IDs (0-18)
    labels = convert_label_to_trainid(labels)
    
    # Convert to tensor
    labels_tensor = torch.from_numpy(labels).unsqueeze(0).long()
    
    # Use TanhWeightedLoss to compute weights
    loss_fn = TanhWeightedLoss(sigma=sigma, ignore_index=255)
    weights = loss_fn._compute_boundary_weights(labels_tensor)
    
    return weights.squeeze(0).numpy()


def plot_model_comparison(
    image_path,
    gt_fine_path,
    baseline_checkpoint,
    stage2_checkpoint,
    boundary_checkpoint,
    output_path,
    device='cuda'
):
    """
    Plot comparison of different models.
    
    Row 1: Image, Ground Truth (centered)
    Row 2: Baseline, Stage 2, Boundary predictions
    """
    # Load image and ground truth
    image = np.array(Image.open(image_path).convert('RGB'))
    gt_labels = np.array(Image.open(gt_fine_path))
    # Convert original Cityscapes IDs (0-33) to training IDs (0-18)
    gt_labels = convert_label_to_trainid(gt_labels)
    gt_rgb = colorize_mask(gt_labels)
    
    # Load models and predict
    print("Loading baseline model...")
    baseline_model = load_model(baseline_checkpoint, device)
    baseline_pred = predict_mask(baseline_model, image_path, device)
    baseline_rgb = colorize_mask(baseline_pred)
    del baseline_model
    torch.cuda.empty_cache()
    
    print("Loading stage2 model...")
    stage2_model = load_model(stage2_checkpoint, device)
    stage2_pred = predict_mask(stage2_model, image_path, device)
    stage2_rgb = colorize_mask(stage2_pred)
    del stage2_model
    torch.cuda.empty_cache()
    
    print("Loading boundary model...")
    boundary_model = load_model(boundary_checkpoint, device)
    boundary_pred = predict_mask(boundary_model, image_path, device)
    boundary_rgb = colorize_mask(boundary_pred)
    del boundary_model
    torch.cuda.empty_cache()
    
    # Create figure with GridSpec for centering top row
    fig = plt.figure(figsize=(18, 10))
    gs = fig.add_gridspec(2, 6, hspace=0.15, wspace=0.05)
    
    # Row 1: Image and GT (centered - spans columns 1:3 and 3:5 of 6)
    ax1 = fig.add_subplot(gs[0, 1:3])
    ax1.imshow(image)
    ax1.set_title('Input Image', fontsize=14, fontweight='bold')
    ax1.axis('off')
    
    ax2 = fig.add_subplot(gs[0, 3:5])
    ax2.imshow(gt_rgb)
    ax2.set_title('Ground Truth (Fine)', fontsize=14, fontweight='bold')
    ax2.axis('off')
    
    # Row 2: Model predictions (spans 2 cols each: 0:2, 2:4, 4:6)
    ax3 = fig.add_subplot(gs[1, 0:2])
    ax3.imshow(baseline_rgb)
    ax3.set_title('Baseline (Direct Fine-Tuning)', fontsize=14, fontweight='bold')
    ax3.axis('off')
    
    ax4 = fig.add_subplot(gs[1, 2:4])
    ax4.imshow(stage2_rgb)
    ax4.set_title('Stage 2 (Two-Stage)', fontsize=14, fontweight='bold')
    ax4.axis('off')
    
    ax5 = fig.add_subplot(gs[1, 4:6])
    ax5.imshow(boundary_rgb)
    ax5.set_title('Boundary (Tanh-Weighted)', fontsize=14, fontweight='bold')
    ax5.axis('off')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved model comparison to {output_path}")


def plot_boundary_weights(
    gt_coarse_path,
    output_path,
    sigma=10.0
):
    """
    Plot boundary weight visualization.
    
    Shows: Coarse GT, Boundary Weights, Weighted GT
    """
    # Load coarse ground truth
    gt_coarse = np.array(Image.open(gt_coarse_path))
    # Convert original Cityscapes IDs (0-33) to training IDs (0-18)
    gt_coarse = convert_label_to_trainid(gt_coarse)
    gt_coarse_rgb = colorize_mask(gt_coarse)
    
    # Compute boundary weights
    print("Computing boundary weights...")
    weights = compute_boundary_weights(gt_coarse_path, sigma=sigma)
    
    # Create weighted visualization (multiply RGB by weights)
    weighted_rgb = (gt_coarse_rgb * weights[:, :, np.newaxis]).astype(np.uint8)
    
    # Create figure
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # Coarse GT
    axes[0].imshow(gt_coarse_rgb)
    axes[0].set_title('Coarse Ground Truth', fontsize=14, fontweight='bold')
    axes[0].axis('off')
    
    # Boundary weights
    axes[1].imshow(weights, cmap='gray', vmin=0, vmax=1)
    axes[1].set_title('Boundary Weights\n(Tanh Distance Transform)', fontsize=14, fontweight='bold')
    axes[1].axis('off')
    
    # Weighted GT
    axes[2].imshow(weighted_rgb)
    axes[2].set_title('Weighted Ground Truth\n(GT × Weights)', fontsize=14, fontweight='bold')
    axes[2].axis('off')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved boundary weights visualization to {output_path}")


def main():
    parser = argparse.ArgumentParser(description='Visualize segmentation results')
    parser.add_argument('--image', type=str, required=True,
                        help='Path to input image')
    parser.add_argument('--mode', type=str, choices=['comparison', 'weights', 'both'],
                        default='both', help='Visualization mode')
    parser.add_argument('--output-dir', type=str, default='visualizations',
                        help='Output directory')
    parser.add_argument('--baseline-checkpoint', type=str,
                        default='outputs/baseline/checkpoints/best_model.pth')
    parser.add_argument('--stage2-checkpoint', type=str,
                        default='outputs/two-stage/stage2/checkpoints/best_model.pth')
    parser.add_argument('--boundary-checkpoint', type=str,
                        default='outputs/two-stage_tanh/stage2/checkpoints/best_model.pth')
    parser.add_argument('--sigma', type=float, default=10.0,
                        help='Sigma for boundary weight computation')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to use (cuda/cpu)')
    
    args = parser.parse_args()
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Parse image path to find corresponding GT paths
    image_path = Path(args.image)
    image_name = image_path.stem.replace('_leftImg8bit', '')
    city = image_path.parent.name
    split = image_path.parent.parent.name
    
    data_root = Path('data/cityscapes')
    gt_fine_path = data_root / 'gtFine' / split / city / f'{image_name}_gtFine_labelIds.png'
    gt_coarse_path = data_root / 'gtCoarse' / split / city / f'{image_name}_gtCoarse_labelIds.png'
    
    # Generate visualizations
    if args.mode in ['comparison', 'both']:
        print("\n=== Generating Model Comparison ===")
        output_path = output_dir / f'{image_name}_comparison.png'
        plot_model_comparison(
            image_path=args.image,
            gt_fine_path=gt_fine_path,
            baseline_checkpoint=args.baseline_checkpoint,
            stage2_checkpoint=args.stage2_checkpoint,
            boundary_checkpoint=args.boundary_checkpoint,
            output_path=output_path,
            device=args.device
        )
    
    if args.mode in ['weights', 'both']:
        print("\n=== Generating Boundary Weights Visualization ===")
        if not gt_coarse_path.exists():
            print(f"Warning: Coarse GT not found at {gt_coarse_path}")
            print("Skipping boundary weights visualization.")
        else:
            output_path = output_dir / f'{image_name}_weights.png'
            plot_boundary_weights(
                gt_coarse_path=gt_coarse_path,
                output_path=output_path,
                sigma=args.sigma
            )
    
    print("\n=== Visualization Complete ===")


if __name__ == '__main__':
    main()
