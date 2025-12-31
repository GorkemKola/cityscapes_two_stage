#!/usr/bin/env python3
"""
Training script for SegFormer on Cityscapes.

Supports two training approaches:
1. Two-stage: coarse annotations -> fine annotations
2. Baseline: direct fine-tuning on fine annotations only

Usage:
    python scripts/train.py --config config/config.yaml --approach two-stage
    python scripts/train.py --config config/config.yaml --approach baseline
"""

import argparse
import os
import sys
from pathlib import Path

import yaml
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.dataset import (
    CityscapesDataset,
    CityscapesHFDataset,
    get_cityscapes_dataloader,
    compute_class_weights,
)
from src.model import get_model
from src.transforms import get_train_transforms, get_val_transforms
from src.trainer import Trainer, train_two_stage


def load_config(config_path: str) -> dict:
    """Load YAML configuration file."""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config


def main():
    parser = argparse.ArgumentParser(description="Train SegFormer on Cityscapes")
    parser.add_argument(
        "--config",
        type=str,
        default="config/config.yaml",
        help="Path to configuration file",
    )
    parser.add_argument(
        "--approach",
        type=str,
        choices=["two-stage", "baseline"],
        default="baseline",
        help="Training approach: two-stage or baseline",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override number of epochs",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Override batch size",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Override learning rate",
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
        default="./outputs",
        help="Output directory for checkpoints and logs",
    )
    parser.add_argument(
        "--use-hf",
        action="store_true",
        help="Use HuggingFace datasets instead of local data",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint to resume from",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to train on (cuda/cpu)",
    )
    
    args = parser.parse_args()
    
    config = load_config(args.config)
    
    # Override config with CLI arguments
    if args.epochs is not None:
        config["training"]["stage2"]["epochs"] = args.epochs
    if args.batch_size is not None:
        config["training"]["stage1"]["batch_size"] = args.batch_size
        config["training"]["stage2"]["batch_size"] = args.batch_size
    if args.lr is not None:
        config["training"]["stage2"]["learning_rate"] = args.lr
    if args.data_dir is not None:
        config["dataset"]["data_dir"] = args.data_dir
    if args.use_hf:
        config["dataset"]["use_huggingface"] = True
    
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    image_size = config["dataset"]["image_size"]
    mean = tuple(config["dataset"]["mean"])
    std = tuple(config["dataset"]["std"])
    
    train_transforms = get_train_transforms(
        image_size=(image_size, image_size),
        mean=mean,
        std=std,
    )
    val_transforms = get_val_transforms(
        image_size=(image_size, image_size),
        mean=mean,
        std=std,
    )
    
    use_hf = config["dataset"].get("use_huggingface", True)
    data_dir = config["dataset"]["data_dir"]
    batch_size = config["training"]["stage2"]["batch_size"]
    num_workers = config["hardware"]["num_workers"]
    
    print("\nLoading datasets...")
    
    if args.approach == "two-stage":
        # Load coarse data for stage 1
        if not use_hf:
            coarse_loader = get_cityscapes_dataloader(
                root=data_dir,
                split="train",
                mode="coarse",
                transform=train_transforms,
                batch_size=config["training"]["stage1"]["batch_size"],
                num_workers=num_workers,
                use_huggingface=False,
            )
        else:
            print("Warning: Coarse annotations not available on HuggingFace")
            print("Falling back to fine-only training")
            args.approach = "baseline"
    
    # Load fine data
    fine_train_loader = get_cityscapes_dataloader(
        root=data_dir if not use_hf else None,
        split="train",
        mode="fine",
        transform=train_transforms,
        batch_size=batch_size,
        num_workers=num_workers,
        use_huggingface=use_hf,
    )
    
    fine_val_loader = get_cityscapes_dataloader(
        root=data_dir if not use_hf else None,
        split="val",
        mode="fine",
        transform=val_transforms,
        batch_size=config["evaluation"]["batch_size"],
        num_workers=num_workers,
        use_huggingface=use_hf,
    )
    
    print("\nCreating model...")
    model = get_model(
        num_classes=config["model"]["num_classes"],
        model_name=config["model"]["name"],
        pretrained=config["model"]["pretrained"],
        image_size=(image_size, image_size),
    )
    
    class_weights = None
    weighting_method = config["training"].get("class_weighting", "none")
    if weighting_method != "none":
        weights_file = Path(args.output_dir) / "class_weights.pt"
        if weights_file.exists():
            print(f"\nLoading cached class weights from {weights_file}")
            class_weights = torch.load(weights_file)
            print(f"Class weights loaded: min={class_weights.min():.4f}, max={class_weights.max():.4f}")
        else:
            print("\nComputing class weights (this will be cached for future runs)...")
            class_weights = compute_class_weights(
                fine_train_loader,
                num_classes=config["model"]["num_classes"],
                method=weighting_method,
            )
            # Save for future runs
            weights_file.parent.mkdir(parents=True, exist_ok=True)
            torch.save(class_weights, weights_file)
            print(f"Class weights saved to {weights_file}")
    
    trainer_config = {
        "num_classes": config["model"]["num_classes"],
        "ignore_index": config["dataset"]["ignore_index"],
        "learning_rate": config["training"]["stage2"]["learning_rate"],
        "weight_decay": config["training"]["optimizer"]["weight_decay"],
        "betas": config["training"]["optimizer"]["betas"],
        "scheduler_power": config["training"]["scheduler"]["power"],
        "min_lr": config["training"]["scheduler"]["min_lr"],
        "gradient_clip_max_norm": config["training"]["gradient_clip_max_norm"],
        "mixed_precision": config["training"]["mixed_precision"],
        "log_every_n_steps": config["logging"]["log_every_n_steps"],
        "save_every_n_epochs": config["logging"]["save_every_n_epochs"],
        "save_best": config["logging"]["save_best"],
        "class_weights": class_weights,
        # Stage-specific settings
        "stage1_lr": config["training"]["stage1"]["learning_rate"],
        "stage1_epochs": config["training"]["stage1"]["epochs"],
        "stage2_lr": config["training"]["stage2"]["learning_rate"],
        "stage2_epochs": config["training"]["stage2"]["epochs"],
        "early_stopping": config["training"]["early_stopping"]["enabled"],
        "patience": config["training"]["early_stopping"]["patience"],
    }
    
    # Check for Tanh weighted loss configuration (for two-stage with coarse data)
    tanh_config = config["training"]["stage1"].get("tanh_weighted_loss", {})
    tanh_enabled = tanh_config.get("enabled", False)
    
    approach_name = args.approach
    if args.approach == "two-stage" and tanh_enabled:
        approach_name = "two-stage_tanh"
    
    output_dir = Path(args.output_dir) / approach_name
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\nStarting training with {args.approach} approach...")
    if tanh_enabled and args.approach == "two-stage":
        scale_factor = tanh_config.get("scale_factor", 0.5)
        print(f"Tanh Weighted Loss: ENABLED (sigma = object_diameter * {scale_factor})")
    print(f"Output directory: {output_dir}")
    
    print(f"Output directory: {output_dir}")
    
    config["class_weights"] = class_weights

    if args.approach == "two-stage":
        results = train_two_stage(
            model=model,
            coarse_loader=coarse_loader,
            fine_train_loader=fine_train_loader,
            fine_val_loader=fine_val_loader,
            config=config,
            device=device,
            output_dir=str(output_dir),
        )
    else:
        # Baseline: direct fine-tuning
        trainer = Trainer(
            model=model,
            train_loader=fine_train_loader,
            val_loader=fine_val_loader,
            config=trainer_config,
            device=device,
            output_dir=str(output_dir),
        )
        
        if args.resume:
            trainer.load_checkpoint(args.resume)
        
        results = trainer.train(
            num_epochs=trainer_config["stage2_epochs"],
            early_stopping=trainer_config["early_stopping"],
            patience=trainer_config["patience"],
        )
    
    print("\n" + "=" * 50)
    print("Training complete!")
    print(f"Best mIoU: {max(results.get('val_miou', results.get('stage2', {}).get('val_miou', [0]))):.4f}")
    print(f"Results saved to: {output_dir}")
    print("=" * 50)


if __name__ == "__main__":
    main()
