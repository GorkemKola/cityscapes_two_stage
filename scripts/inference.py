#!/usr/bin/env python3
"""
Inference script for SegFormer semantic segmentation.

Run inference on single images or directories of images.

Usage:
    python scripts/inference.py --checkpoint outputs/best_model.pth --input image.jpg
    python scripts/inference.py --checkpoint outputs/best_model.pth --input-dir ./images/
"""

import argparse
import os
import sys
import time
from pathlib import Path
from typing import List

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.model import get_model
from src.transforms import get_inference_transforms, denormalize
from src.visualization import create_color_mask, visualize_prediction
from src.dataset import CITYSCAPES_CLASSES, CITYSCAPES_COLORS


def load_image(image_path: str) -> np.ndarray:
    """Load an image from disk."""
    image = Image.open(image_path).convert("RGB")
    return np.array(image)


def process_single_image(
    model: torch.nn.Module,
    image: np.ndarray,
    transform,
    device: torch.device,
) -> tuple:
    """Process a single image and return prediction."""
    # Apply transforms
    transformed = transform(image=image)
    pixel_values = transformed["image"].unsqueeze(0).to(device)
    
    # Run inference
    start_time = time.perf_counter()
    with torch.no_grad():
        outputs = model(pixel_values, return_loss=False)
        prediction = outputs["logits"].argmax(dim=1).squeeze(0)
    inference_time = time.perf_counter() - start_time
    
    return prediction.cpu().numpy(), inference_time


def main():
    parser = argparse.ArgumentParser(description="SegFormer Inference")
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to model checkpoint",
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Path to single input image",
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        default=None,
        help="Path to directory of input images",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./inference_results",
        help="Output directory for results",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=512,
        help="Input image size",
    )
    parser.add_argument(
        "--save-overlay",
        action="store_true",
        help="Save overlay visualization instead of mask only",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.5,
        help="Overlay transparency (0-1)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to use (cuda/cpu)",
    )
    parser.add_argument(
        "--export-onnx",
        type=str,
        default=None,
        help="Export model to ONNX at specified path",
    )
    
    args = parser.parse_args()
    
    # Validate input
    if args.input is None and args.input_dir is None:
        parser.error("Either --input or --input-dir must be specified")
    
    # Setup device
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load model
    print("Loading model...")
    model = get_model(
        num_classes=19,
        pretrained=False,
        image_size=(args.image_size, args.image_size),
    )
    
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()
    print("Model loaded successfully")
    
    # Export to ONNX if requested
    if args.export_onnx:
        print(f"Exporting model to ONNX: {args.export_onnx}")
        model.export_onnx(args.export_onnx)
        print("ONNX export complete")
    
    # Create transforms
    transform = get_inference_transforms(
        image_size=(args.image_size, args.image_size),
    )
    
    # Collect input images
    image_paths: List[str] = []
    if args.input:
        image_paths.append(args.input)
    if args.input_dir:
        input_dir = Path(args.input_dir)
        for ext in ["*.jpg", "*.jpeg", "*.png", "*.bmp"]:
            image_paths.extend([str(p) for p in input_dir.glob(ext)])
    
    if not image_paths:
        print("No images found!")
        return
    
    print(f"\nProcessing {len(image_paths)} images...")
    
    total_time = 0.0
    
    for image_path in tqdm(image_paths, desc="Processing"):
        # Load image
        image = load_image(image_path)
        original_size = image.shape[:2]
        
        # Run inference
        prediction, inference_time = process_single_image(
            model, image, transform, device
        )
        total_time += inference_time
        
        # Resize prediction to original size
        prediction_resized = np.array(
            Image.fromarray(prediction.astype(np.uint8)).resize(
                (original_size[1], original_size[0]),
                Image.NEAREST,
            )
        )
        
        # Create output filename
        input_name = Path(image_path).stem
        
        if args.save_overlay:
            # Create overlay visualization
            visualize_prediction(
                image=image,
                prediction=prediction_resized,
                alpha=args.alpha,
                save_path=str(output_dir / f"{input_name}_overlay.png"),
            )
        else:
            # Save color mask
            color_mask = create_color_mask(prediction_resized, CITYSCAPES_COLORS)
            Image.fromarray(color_mask).save(output_dir / f"{input_name}_mask.png")
            
            # Also save raw prediction for further processing
            Image.fromarray(prediction_resized).save(
                output_dir / f"{input_name}_pred.png"
            )
    
    # Print summary
    avg_time = total_time / len(image_paths)
    avg_fps = 1.0 / avg_time if avg_time > 0 else 0
    
    print("\n" + "=" * 50)
    print("INFERENCE COMPLETE")
    print("=" * 50)
    print(f"Processed: {len(image_paths)} images")
    print(f"Average inference time: {avg_time * 1000:.2f} ms")
    print(f"Average FPS: {avg_fps:.1f}")
    print(f"Results saved to: {output_dir}")
    print("=" * 50)


if __name__ == "__main__":
    main()
