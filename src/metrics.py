"""
Evaluation metrics for semantic segmentation.

Implements mIoU, class-wise IoU, pixel accuracy, FPS benchmarking, and FLOPs calculation.
"""

from typing import Dict, List, Optional, Tuple
import time

import numpy as np
import torch
import torch.nn as nn


class SegmentationMetrics:
    """
    Computes semantic segmentation metrics.
    
    Tracks confusion matrix across batches and computes:
    - Mean IoU (mIoU)
    - Class-wise IoU
    - Pixel accuracy
    - Frequency-weighted IoU
    
    Args:
        num_classes: Number of classes
        ignore_index: Index to ignore in labels (usually 255)
        class_names: Optional list of class names for reporting
    """
    
    def __init__(
        self,
        num_classes: int = 19,
        ignore_index: int = 255,
        class_names: Optional[List[str]] = None,
    ):
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.class_names = class_names or [f"class_{i}" for i in range(num_classes)]
        
        # Initialize confusion matrix
        self.reset()
        
    def reset(self):
        """Reset confusion matrix."""
        self.confusion_matrix = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)
        
    def update(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
    ):
        """
        Update confusion matrix with batch predictions.
        
        Args:
            predictions: Predicted labels [B, H, W] or logits [B, C, H, W]
            targets: Ground truth labels [B, H, W]
        """
        # Convert numpy to tensor if needed
        if isinstance(predictions, np.ndarray):
            predictions = torch.from_numpy(predictions)
        if isinstance(targets, np.ndarray):
            targets = torch.from_numpy(targets)

        # Convert logits to predictions if needed
        if predictions.dim() == 4:
            predictions = predictions.argmax(dim=1)
            
        predictions = predictions.cpu().numpy().flatten()
        targets = targets.cpu().numpy().flatten()
        
        # Mask out ignore index
        valid_mask = targets != self.ignore_index
        predictions = predictions[valid_mask]
        targets = targets[valid_mask]
        
        # Update confusion matrix
        for pred, target in zip(predictions, targets):
            if 0 <= pred < self.num_classes and 0 <= target < self.num_classes:
                self.confusion_matrix[target, pred] += 1
                
    def compute(self) -> Dict[str, float]:
        """
        Compute all metrics from confusion matrix.
        
        Returns:
            Dictionary with metric names and values
        """
        cm = self.confusion_matrix
        
        # Per-class IoU
        intersection = np.diag(cm)
        union = cm.sum(axis=1) + cm.sum(axis=0) - intersection
        
        # Avoid division by zero
        valid = union > 0
        iou_per_class = np.zeros(self.num_classes)
        iou_per_class[valid] = intersection[valid] / union[valid]
        
        # Mean IoU (only over classes present in ground truth)
        present_classes = cm.sum(axis=1) > 0
        miou = iou_per_class[present_classes].mean() if present_classes.any() else 0.0
        
        # Pixel accuracy
        total_correct = intersection.sum()
        total_pixels = cm.sum()
        pixel_acc = total_correct / total_pixels if total_pixels > 0 else 0.0
        
        # Frequency-weighted IoU
        freq = cm.sum(axis=1) / total_pixels if total_pixels > 0 else np.zeros(self.num_classes)
        fwiou = (freq[valid] * iou_per_class[valid]).sum() if valid.any() else 0.0
        
        # Mean accuracy (per-class accuracy averaged)
        class_acc = np.zeros(self.num_classes)
        class_total = cm.sum(axis=1)
        valid_acc = class_total > 0
        class_acc[valid_acc] = intersection[valid_acc] / class_total[valid_acc]
        mean_acc = class_acc[present_classes].mean() if present_classes.any() else 0.0
        
        return {
            "miou": float(miou),
            "pixel_accuracy": float(pixel_acc),
            "mean_accuracy": float(mean_acc),
            "frequency_weighted_iou": float(fwiou),
        }
    
    def compute_class_iou(self) -> Dict[str, float]:
        """
        Compute per-class IoU.
        
        Returns:
            Dictionary mapping class names to IoU values
        """
        cm = self.confusion_matrix
        
        intersection = np.diag(cm)
        union = cm.sum(axis=1) + cm.sum(axis=0) - intersection
        
        class_iou = {}
        for i, name in enumerate(self.class_names):
            if union[i] > 0:
                class_iou[name] = float(intersection[i] / union[i])
            else:
                class_iou[name] = float('nan')
                
        return class_iou
    
    def get_confusion_matrix(self) -> np.ndarray:
        """Get the raw confusion matrix."""
        return self.confusion_matrix.copy()
    
    def __str__(self) -> str:
        """String representation with all metrics."""
        metrics = self.compute()
        class_iou = self.compute_class_iou()
        
        lines = [
            "=" * 50,
            "Segmentation Metrics",
            "=" * 50,
            f"Mean IoU:              {metrics['miou']:.4f}",
            f"Pixel Accuracy:        {metrics['pixel_accuracy']:.4f}",
            f"Mean Accuracy:         {metrics['mean_accuracy']:.4f}",
            f"Freq-Weighted IoU:     {metrics['frequency_weighted_iou']:.4f}",
            "-" * 50,
            "Per-Class IoU:",
        ]
        
        for name, iou in class_iou.items():
            if not np.isnan(iou):
                lines.append(f"  {name:20s}: {iou:.4f}")
                
        lines.append("=" * 50)
        
        return "\n".join(lines)


class InferenceTimer:
    """
    Benchmarks model inference speed.
    
    Args:
        model: Model to benchmark
        device: Device to run on
        warmup_iterations: Number of warmup iterations
    """
    
    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        warmup_iterations: int = 10,
    ):
        self.model = model
        self.device = device
        self.warmup_iterations = warmup_iterations
        
    @torch.no_grad()
    def benchmark(
        self,
        input_shape: Tuple[int, ...] = (1, 3, 512, 512),
        num_iterations: int = 100,
    ) -> Dict[str, float]:
        """
        Benchmark inference speed.
        
        Args:
            input_shape: Input tensor shape (B, C, H, W)
            num_iterations: Number of iterations to benchmark
            
        Returns:
            Dictionary with timing statistics
        """
        self.model.eval()
        
        # Create dummy input
        dummy_input = torch.randn(*input_shape, device=self.device)
        
        # Warmup
        for _ in range(self.warmup_iterations):
            _ = self.model(dummy_input)
            
        # Synchronize GPU
        if self.device.type == "cuda":
            torch.cuda.synchronize()
            
        # Benchmark
        times = []
        for _ in range(num_iterations):
            if self.device.type == "cuda":
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                _ = self.model(dummy_input)
                end.record()
                torch.cuda.synchronize()
                times.append(start.elapsed_time(end))  # ms
            else:
                start = time.perf_counter()
                _ = self.model(dummy_input)
                times.append((time.perf_counter() - start) * 1000)  # ms
                
        times = np.array(times)
        
        batch_size = input_shape[0]
        fps = 1000.0 / times.mean()
        throughput = fps * batch_size  # images per second
        
        return {
            "mean_latency_ms": float(times.mean()),
            "std_latency_ms": float(times.std()),
            "min_latency_ms": float(times.min()),
            "max_latency_ms": float(times.max()),
            "median_latency_ms": float(np.median(times)),
            "fps": float(fps),
            "throughput_imgs_per_sec": float(throughput),
            "batch_size": batch_size,
            "input_resolution": f"{input_shape[2]}x{input_shape[3]}",
        }

    @torch.no_grad()
    def compute_flops(
        self,
        input_shape: Tuple[int, ...] = (1, 3, 512, 512),
    ) -> Dict[str, any]:
        """
        Compute FLOPs and MACs for the model.
        
        Requires either 'fvcore' or 'thop' library.
        Install with: pip install fvcore  OR  pip install thop
        
        Args:
            input_shape: Input tensor shape (B, C, H, W)
            
        Returns:
            Dictionary with FLOPs, MACs, and parameters count
        """
        self.model.eval()
        dummy_input = torch.randn(*input_shape, device=self.device)
        
        # Try fvcore first (Facebook's library, more accurate)
        try:
            from fvcore.nn import FlopCountAnalysis
            
            flops_analyzer = FlopCountAnalysis(self.model, dummy_input)
            flops = flops_analyzer.total()
            # Use direct parameter counting for accuracy
            total_params = sum(p.numel() for p in self.model.parameters())
            
            return {
                "flops": flops,
                "flops_readable": self._format_number(flops, "FLOPs"),
                "macs": flops // 2,  # Approximate: FLOPs ≈ 2 * MACs
                "macs_readable": self._format_number(flops // 2, "MACs"),
                "params": total_params,
                "params_readable": self._format_number(total_params, "params"),
                "input_resolution": f"{input_shape[2]}x{input_shape[3]}",
                "library": "fvcore",
            }
        except ImportError:
            pass
        
        # Fallback to thop
        try:
            from thop import profile
            
            macs, params = profile(self.model, inputs=(dummy_input,), verbose=False)
            flops = macs * 2  # Approximate: FLOPs ≈ 2 * MACs
            
            return {
                "flops": int(flops),
                "flops_readable": self._format_number(flops, "FLOPs"),
                "macs": int(macs),
                "macs_readable": self._format_number(macs, "MACs"),
                "params": int(params),
                "params_readable": self._format_number(params, "params"),
                "input_resolution": f"{input_shape[2]}x{input_shape[3]}",
                "library": "thop",
            }
        except ImportError:
            pass
        
        # No library available
        raise ImportError(
            "Neither 'fvcore' nor 'thop' is installed. "
            "Install one with: pip install fvcore  OR  pip install thop"
        )
    
    @staticmethod
    def _format_number(num: float, suffix: str = "") -> str:
        """Format large numbers with K/M/G/T suffixes."""
        for unit in ["", "K", "M", "G", "T"]:
            if abs(num) < 1000:
                return f"{num:.2f} {unit}{suffix}"
            num /= 1000
        return f"{num:.2f} P{suffix}"


def compute_class_weights(
    class_frequencies: np.ndarray,
    method: str = "inverse_frequency",
    num_classes: int = 19,
) -> torch.Tensor:
    """
    Compute class weights from frequencies.
    
    Args:
        class_frequencies: Array of class pixel counts
        method: 'inverse_frequency', 'sqrt_inverse', or 'median_frequency'
        num_classes: Number of classes
        
    Returns:
        Tensor of class weights
    """
    # Avoid division by zero
    frequencies = np.clip(class_frequencies, 1, None)
    
    if method == "inverse_frequency":
        weights = 1.0 / frequencies
    elif method == "sqrt_inverse":
        weights = 1.0 / np.sqrt(frequencies)
    elif method == "median_frequency":
        median_freq = np.median(frequencies)
        weights = median_freq / frequencies
    else:
        raise ValueError(f"Unknown method: {method}")
    
    # Normalize
    weights = weights / weights.sum() * num_classes
    
    return torch.tensor(weights, dtype=torch.float32)


if __name__ == "__main__":
    # Quick test
    print("Testing segmentation metrics...")
    
    metrics = SegmentationMetrics(num_classes=19)
    
    # Create dummy predictions and targets
    preds = torch.randint(0, 19, (4, 512, 512))
    targets = torch.randint(0, 19, (4, 512, 512))
    
    # Add some ignore indices
    targets[0, :10, :10] = 255
    
    metrics.update(preds, targets)
    
    print(metrics)
