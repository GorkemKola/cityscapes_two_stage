"""
Training logic for SegFormer on Cityscapes.

Supports two-stage fine-tuning (coarse -> fine) and direct fine-tuning.
"""

import os
import json
import time
from typing import Dict, Optional, Tuple, List, Any
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from .model import SegFormerWrapper
from .metrics import SegmentationMetrics
from .losses import TanhWeightedLoss


class PolynomialLRDecay(LambdaLR):
    """Polynomial learning rate decay scheduler."""
    
    def __init__(
        self,
        optimizer,
        total_steps: int,
        power: float = 1.0,
        min_lr: float = 1e-7,
    ):
        self.total_steps = total_steps
        self.power = power
        self.min_lr = min_lr
        
        # Get base learning rates
        self.base_lrs = [group["lr"] for group in optimizer.param_groups]
        
        def lr_lambda(step):
            if step >= total_steps:
                return self.min_lr / self.base_lrs[0]
            factor = (1 - step / total_steps) ** power
            return max(factor, self.min_lr / self.base_lrs[0])
        
        super().__init__(optimizer, lr_lambda)


class EarlyStopping:
    """Early stopping handler."""
    
    def __init__(
        self,
        patience: int = 15,
        mode: str = "max",
        delta: float = 0.0,
    ):
        self.patience = patience
        self.mode = mode
        self.delta = delta
        self.counter = 0
        self.best_score = None
        self.should_stop = False
        
    def __call__(self, score: float) -> bool:
        if self.best_score is None:
            self.best_score = score
            return False
            
        if self.mode == "max":
            improved = score > self.best_score + self.delta
        else:
            improved = score < self.best_score - self.delta
            
        if improved:
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
                
        return self.should_stop


class Trainer:
    """
    Trainer for SegFormer semantic segmentation.
    
    Args:
        model: SegFormerWrapper model
        train_loader: Training data loader
        val_loader: Validation data loader
        config: Training configuration dictionary
        device: Device to train on
        output_dir: Directory to save checkpoints and logs
    """
    
    def __init__(
        self,
        model: SegFormerWrapper,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: Dict[str, Any],
        device: torch.device,
        output_dir: str = "./outputs",
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = device
        self.output_dir = Path(output_dir)
        
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / "checkpoints").mkdir(exist_ok=True)
        (self.output_dir / "logs").mkdir(exist_ok=True)
        
        self.optimizer = self._create_optimizer()
        
        self.class_weights = config.get("class_weights")
        if self.class_weights is not None:
            self.class_weights = self.class_weights.to(device)
        
        tanh_config = config.get("tanh_weighted_loss", {})
        tanh_enabled = tanh_config.get("enabled", False) if tanh_config else False
        ignore_index = config.get("ignore_index", 255)
        
        if tanh_enabled:
            # Use Tanh-weighted loss (sigma = object diameter * scale_factor)
            scale_factor = tanh_config.get("scale_factor", 0.5)
            min_sigma = tanh_config.get("min_sigma", 3.0)
            from .losses import TanhWeightedLoss
            self.criterion = TanhWeightedLoss(
                scale_factor=scale_factor,
                min_sigma=min_sigma,
                ignore_index=ignore_index,
                weight=self.class_weights,
            )
            print(f"Using TanhWeightedLoss with scale_factor={scale_factor}, min_sigma={min_sigma}")
        else:
            # Standard cross-entropy loss
            self.criterion = nn.CrossEntropyLoss(
                weight=self.class_weights,
                ignore_index=ignore_index,
            )
        
        self.use_amp = config.get("mixed_precision", True)
        self.scaler = GradScaler() if self.use_amp else None
        
        self.max_grad_norm = config.get("gradient_clip_max_norm", 1.0)
        
        self.metrics = SegmentationMetrics(
            num_classes=config.get("num_classes", 19),
            ignore_index=config.get("ignore_index", 255),
        )
        
        self.writer = SummaryWriter(log_dir=str(self.output_dir / "logs"))
        
        self.epoch = 0
        self.global_step = 0
        self.best_miou = 0.0
        
    def _create_optimizer(self) -> AdamW:
        """Create AdamW optimizer."""
        lr = self.config.get("learning_rate", 3e-5)
        weight_decay = self.config.get("weight_decay", 0.01)
        betas = tuple(self.config.get("betas", [0.9, 0.999]))
        
        return AdamW(
            self.model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
            betas=betas,
        )
        
    def _create_scheduler(self, total_steps: int) -> PolynomialLRDecay:
        """Create polynomial LR scheduler."""
        power = self.config.get("scheduler_power", 1.0)
        min_lr = self.config.get("min_lr", 1e-7)
        
        return PolynomialLRDecay(
            self.optimizer,
            total_steps=total_steps,
            power=power,
            min_lr=min_lr,
        )
        
    def train_epoch(self) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        
        total_loss = 0.0
        num_batches = 0
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {self.epoch + 1}")
        for batch in pbar:
            images = batch["pixel_values"].to(self.device)
            labels = batch["labels"].to(self.device)
            
            self.optimizer.zero_grad()
            
            if self.use_amp:
                with autocast():
                    outputs = self.model(images, return_loss=False)
                    logits = outputs["logits"]
                    loss = self.criterion(logits, labels)
                
                self.scaler.scale(loss).backward()
                
                if self.max_grad_norm > 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.max_grad_norm
                    )
                
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                outputs = self.model(images, return_loss=False)
                logits = outputs["logits"]
                loss = self.criterion(logits, labels)
                
                loss.backward()
                
                if self.max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.max_grad_norm
                    )
                
                self.optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
            self.global_step += 1
            
            # Update progress bar
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})
            
            # Log to tensorboard
            if self.global_step % self.config.get("log_every_n_steps", 50) == 0:
                self.writer.add_scalar("train/loss", loss.item(), self.global_step)
                self.writer.add_scalar(
                    "train/lr",
                    self.optimizer.param_groups[0]["lr"],
                    self.global_step,
                )
        
        avg_loss = total_loss / num_batches
        return {"train_loss": avg_loss}
    
    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """Validate the model."""
        self.model.eval()
        self.metrics.reset()
        
        total_loss = 0.0
        num_batches = 0
        
        for batch in tqdm(self.val_loader, desc="Validation"):
            images = batch["pixel_values"].to(self.device)
            labels = batch["labels"].to(self.device)
            
            if self.use_amp:
                with autocast():
                    outputs = self.model(images, return_loss=False)
                    logits = outputs["logits"]
                    loss = self.criterion(logits, labels)
            else:
                outputs = self.model(images, return_loss=False)
                logits = outputs["logits"]
                loss = self.criterion(logits, labels)
            
            total_loss += loss.item()
            num_batches += 1
            
            # Update metrics
            predictions = logits.argmax(dim=1)
            self.metrics.update(predictions, labels)
        
        avg_loss = total_loss / num_batches
        metrics = self.metrics.compute()
        
        return {
            "val_loss": avg_loss,
            "val_miou": metrics["miou"],
            "val_pixel_accuracy": metrics["pixel_accuracy"],
            "val_fwiou": metrics["frequency_weighted_iou"],
        }
    
    def save_checkpoint(
        self,
        metrics: Dict[str, float],
        is_best: bool = False,
        filename: Optional[str] = None,
    ):
        """Save model checkpoint."""
        if filename is None:
            filename = f"checkpoint_epoch_{self.epoch + 1}.pth"
            
        checkpoint = {
            "epoch": self.epoch,
            "global_step": self.global_step,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "metrics": metrics,
            "config": self.config,
        }
        
        if self.scaler is not None:
            checkpoint["scaler_state_dict"] = self.scaler.state_dict()
        
        path = self.output_dir / "checkpoints" / filename
        torch.save(checkpoint, path)
        
        if is_best:
            best_path = self.output_dir / "checkpoints" / "best_model.pth"
            torch.save(checkpoint, best_path)
            print(f"Saved best model with mIoU: {metrics['val_miou']:.4f}")
    
    def load_checkpoint(self, path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.epoch = checkpoint["epoch"]
        self.global_step = checkpoint["global_step"]
        
        if self.scaler is not None and "scaler_state_dict" in checkpoint:
            self.scaler.load_state_dict(checkpoint["scaler_state_dict"])
            
        print(f"Loaded checkpoint from epoch {self.epoch}")
        
    def train(
        self,
        num_epochs: int,
        early_stopping: bool = True,
        patience: int = 15,
    ) -> Dict[str, List[float]]:
        """
        Train the model.
        
        Args:
            num_epochs: Number of epochs to train
            early_stopping: Whether to use early stopping
            patience: Early stopping patience
            
        Returns:
            Training history
        """
        total_steps = len(self.train_loader) * num_epochs
        scheduler = self._create_scheduler(total_steps)
        
        if early_stopping:
            stopper = EarlyStopping(patience=patience, mode="max")
        
        history = {
            "train_loss": [],
            "val_loss": [],
            "val_miou": [],
        }
        
        for epoch in range(num_epochs):
            self.epoch = epoch
            
            train_metrics = self.train_epoch()
            scheduler.step()
            
            val_metrics = self.validate()
            
            print(
                f"\nEpoch {epoch + 1}/{num_epochs}: "
                f"train_loss={train_metrics['train_loss']:.4f}, "
                f"val_loss={val_metrics['val_loss']:.4f}, "
                f"val_miou={val_metrics['val_miou']:.4f}"
            )
            
            self.writer.add_scalar("val/loss", val_metrics["val_loss"], epoch)
            self.writer.add_scalar("val/miou", val_metrics["val_miou"], epoch)
            self.writer.add_scalar("val/pixel_accuracy", val_metrics["val_pixel_accuracy"], epoch)
            
            history["train_loss"].append(train_metrics["train_loss"])
            history["val_loss"].append(val_metrics["val_loss"])
            history["val_miou"].append(val_metrics["val_miou"])
            
            is_best = val_metrics["val_miou"] > self.best_miou
            if is_best:
                self.best_miou = val_metrics["val_miou"]
            
            all_metrics = {**train_metrics, **val_metrics}
            
            if (epoch + 1) % self.config.get("save_every_n_epochs", 5) == 0:
                self.save_checkpoint(all_metrics, is_best=False)
            
            if is_best and self.config.get("save_best", True):
                self.save_checkpoint(all_metrics, is_best=True)
            
            if early_stopping and stopper(val_metrics["val_miou"]):
                print(f"Early stopping triggered after {epoch + 1} epochs")
                break
        
        self.writer.close()
        
        self.save_checkpoint(all_metrics, filename="final_model.pth")
        
        with open(self.output_dir / "training_history.json", "w") as f:
            json.dump(history, f, indent=2)
        
        return history


def train_two_stage(
    model: SegFormerWrapper,
    coarse_loader: DataLoader,
    fine_train_loader: DataLoader,
    fine_val_loader: DataLoader,
    config: Dict[str, Any],
    device: torch.device,
    output_dir: str = "./outputs",
) -> Dict[str, Any]:
    """
    Two-stage training: first on coarse, then on fine annotations.
    
    Args:
        model: SegFormerWrapper model
        coarse_loader: DataLoader for coarse annotations
        fine_train_loader: DataLoader for fine training annotations
        fine_val_loader: DataLoader for fine validation annotations
        config: Training configuration
        device: Device to train on
        output_dir: Output directory
        
    Returns:
        Training results
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    results = {}
    
    print("\n" + "=" * 50)
    print("Starting Stage 1: Coarse Annotation Training")
    print("=" * 50)
    
    common_config = {
        "num_classes": config["model"]["num_classes"],
        "ignore_index": config["dataset"]["ignore_index"],
        "weight_decay": config["training"]["optimizer"]["weight_decay"],
        "betas": config["training"]["optimizer"]["betas"],
        "scheduler_power": config["training"]["scheduler"]["power"],
        "min_lr": config["training"]["scheduler"]["min_lr"],
        "gradient_clip_max_norm": config["training"]["gradient_clip_max_norm"],
        "mixed_precision": config["training"]["mixed_precision"],
        "log_every_n_steps": config["logging"]["log_every_n_steps"],
        "save_every_n_epochs": config["logging"]["save_every_n_epochs"],
        "save_best": config["logging"]["save_best"],
        "class_weights": config.get("class_weights"),
    }

    stage1_params = config["training"]["stage1"]
    stage1_config = {
        **common_config,
        "learning_rate": stage1_params["learning_rate"],
        "tanh_weighted_loss": stage1_params.get("tanh_weighted_loss", {}),
    }
    
    trainer_stage1 = Trainer(
        model=model,
        train_loader=coarse_loader,
        val_loader=fine_val_loader,  # Validate on fine to track progress
        config=stage1_config,
        device=device,
        output_dir=str(output_path / "stage1"),
    )
    
    stage1_history = trainer_stage1.train(
        num_epochs=stage1_params["epochs"],
        early_stopping=False,  # Don't early stop on stage 1
    )
    
    results["stage1"] = stage1_history
    
    stage1_best_path = output_path / "stage1" / "checkpoints" / "best_model.pth"
    if stage1_best_path.exists():
        print(f"Loading best model from Stage 1: {stage1_best_path}")
        checkpoint = torch.load(stage1_best_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        print(f"Loaded Stage 1 best model (Epoch {checkpoint['epoch']}) with val_miou: {checkpoint['metrics']['val_miou']:.4f}")
    else:
        print("Warning: Stage 1 best model not found, continuing with last epoch weights.")
    
    print("\n" + "=" * 50)
    print("Stage 2: Fine-tuning on fine annotations")
    print("=" * 50)
    
    stage2_params = config["training"]["stage2"]
    stage2_config = {
        **common_config,
        "learning_rate": stage2_params["learning_rate"],
        # Stage 2 uses standard CE loss (no boundary weighting)
        "tanh_weighted_loss": {"enabled": False},
    }
    
    trainer_stage2 = Trainer(
        model=model,  # Continue from stage 1
        train_loader=fine_train_loader,
        val_loader=fine_val_loader,
        config=stage2_config,
        device=device,
        output_dir=str(output_path / "stage2"),
    )
    
    stage2_history = trainer_stage2.train(
        num_epochs=stage2_params["epochs"],
        early_stopping=config["training"]["early_stopping"]["enabled"],
        patience=config["training"]["early_stopping"]["patience"],
    )
    
    results["stage2"] = stage2_history
    
    with open(output_path / "training_results.json", "w") as f:
        json.dump(results, f, indent=2)
    
    return results


if __name__ == "__main__":
    print("Trainer module loaded successfully")
