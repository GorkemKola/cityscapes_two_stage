#!/usr/bin/env python3
"""
Evaluation script for trained SegFormer models.

Computes all metrics on validation/test set and generates reports.

Usage:
    python scripts/evaluate.py --checkpoint outputs/baseline/checkpoints/best_model.pth
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from tqdm import tqdm

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.dataset import (
    get_cityscapes_dataloader,
    CITYSCAPES_CLASSES,
)
from src.model import get_model
from src.metrics import SegmentationMetrics, InferenceTimer
from src.transforms import get_val_transforms
from src.visualization import (
    visualize_prediction,
    plot_class_distribution,
    create_comparison_grid,
)


def main():
    parser = argparse.ArgumentParser(description="Evaluate SegFormer on Cityscapes")
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to model checkpoint",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/config.yaml",
        help="Path to configuration file",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="val",
        choices=["val", "test"],
        help="Dataset split to evaluate on",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Override data directory",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./evaluation_results",
        help="Output directory for results",
    )
    parser.add_argument(
        "--use-hf",
        action="store_true",
        help="Use HuggingFace datasets",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run inference speed benchmark",
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Generate visualization samples",
    )
    parser.add_argument(
        "--num-vis-samples",
        type=int,
        default=20,
        help="Number of visualization samples",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to use (cuda/cpu)",
    )
    
    args = parser.parse_args()
    
    # Load configuration
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)
    
    # Setup device
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Get settings
    image_size = config["dataset"]["image_size"]
    mean = tuple(config["dataset"]["mean"])
    std = tuple(config["dataset"]["std"])
    num_classes = config["model"]["num_classes"]
    
    # Create transforms
    val_transforms = get_val_transforms(
        image_size=(image_size, image_size),
        mean=mean,
        std=std,
    )
    
    # Create data loader
    data_dir = args.data_dir or config["dataset"]["data_dir"]
    use_hf = args.use_hf or config["dataset"].get("use_huggingface", True)
    
    print(f"\nLoading {args.split} dataset...")
    dataloader = get_cityscapes_dataloader(
        root=data_dir if not use_hf else None,
        split=args.split,
        mode="fine",
        transform=val_transforms,
        batch_size=config["evaluation"]["batch_size"],
        num_workers=config["hardware"]["num_workers"],
        use_huggingface=use_hf,
        shuffle=False,
    )
    
    # Load model
    print("\nLoading model...")
    model = get_model(
        num_classes=num_classes,
        model_name=config["model"]["name"],
        pretrained=False,
        image_size=(image_size, image_size),
    )
    
    # Load checkpoint
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()
    
    print(f"Loaded checkpoint from epoch {checkpoint.get('epoch', 'unknown')}")
    if "metrics" in checkpoint:
        print(f"Checkpoint metrics: {checkpoint['metrics']}")
    
    # Initialize metrics
    metrics = SegmentationMetrics(
        num_classes=num_classes,
        ignore_index=config["dataset"]["ignore_index"],
        class_names=CITYSCAPES_CLASSES,
    )
    
    # Evaluate
    print(f"\nEvaluating on {len(dataloader.dataset)} samples...")
    
    vis_samples = []
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(dataloader, desc="Evaluating")):
            images = batch["pixel_values"].to(device)
            labels = batch["labels"].to(device)
            
            # Forward pass
            outputs = model(images, return_loss=False)
            predictions = outputs["logits"].argmax(dim=1)
            
            # Update metrics
            metrics.update(predictions, labels)
            
            # Collect visualization samples
            if args.visualize and len(vis_samples) < args.num_vis_samples:
                for i in range(images.size(0)):
                    if len(vis_samples) >= args.num_vis_samples:
                        break
                    vis_samples.append({
                        "image": images[i].cpu(),
                        "prediction": predictions[i].cpu(),
                        "ground_truth": labels[i].cpu(),
                    })
    
    # Compute final metrics
    results = metrics.compute()
    class_iou = metrics.compute_class_iou()
    
    # Print results
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(metrics)
    
    # Run inference benchmark
    if args.benchmark:
        print("\nRunning inference benchmark...")
        timer = InferenceTimer(model, device)
        benchmark_results = timer.benchmark(
            input_shape=(1, 3, image_size, image_size),
            num_iterations=config["inference"]["benchmark_iterations"],
        )
        
        print("\nInference Speed:")
        print(f"  Mean latency: {benchmark_results['mean_latency_ms']:.2f} ms")
        print(f"  Std latency:  {benchmark_results['std_latency_ms']:.2f} ms")
        print(f"  FPS:          {benchmark_results['fps']:.1f}")
        
        # Compute FLOPs
        try:
            flops_results = timer.compute_flops(
                input_shape=(1, 3, image_size, image_size),
            )
            print(f"\nComputational Complexity:")
            print(f"  FLOPs:        {flops_results['flops_readable']}")
            print(f"  MACs:         {flops_results['macs_readable']}")
            print(f"  Parameters:   {flops_results['params_readable']}")
            benchmark_results["flops"] = flops_results
        except ImportError as e:
            print(f"\nWarning: Could not compute FLOPs - {e}")
        
        results["benchmark"] = benchmark_results
    
    # Save results
    results["class_iou"] = class_iou
    results["checkpoint"] = args.checkpoint
    results["split"] = args.split
    
    results_path = output_dir / "evaluation_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {results_path}")
    
    # Save confusion matrix
    cm = metrics.get_confusion_matrix()
    np.save(output_dir / "confusion_matrix.npy", cm)
    
    # Generate visualizations
    if args.visualize and vis_samples:
        print("\nGenerating visualizations...")
        vis_dir = output_dir / "visualizations"
        vis_dir.mkdir(exist_ok=True)
        
        # Individual predictions
        for idx, sample in enumerate(tqdm(vis_samples, desc="Saving visualizations")):
            visualize_prediction(
                image=sample["image"],
                prediction=sample["prediction"],
                ground_truth=sample["ground_truth"],
                save_path=str(vis_dir / f"sample_{idx:03d}.png"),
            )
        
        # Class distribution plot
        plot_class_distribution(
            metrics,
            class_names=CITYSCAPES_CLASSES,
            save_path=str(output_dir / "class_iou_distribution.png"),
        )
        
        # Comparison grid
        if len(vis_samples) >= 4:
            create_comparison_grid(
                images=[s["image"] for s in vis_samples[:8]],
                predictions=[s["prediction"] for s in vis_samples[:8]],
                ground_truths=[s["ground_truth"] for s in vis_samples[:8]],
                n_cols=4,
                save_path=str(output_dir / "comparison_grid.png"),
            )
        
        print(f"Visualizations saved to: {vis_dir}")
    
    print("\nEvaluation complete!")
    
    return results


if __name__ == "__main__":
    main()
