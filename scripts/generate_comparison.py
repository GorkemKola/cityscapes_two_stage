#!/usr/bin/env python3
"""Generate model comparison visualization for the report."""

import sys
sys.path.insert(0, '.')
import torch
import numpy as np
from PIL import Image
from transformers import SegformerForSemanticSegmentation
from torch.nn import functional as F
from src.dataset import CITYSCAPES_COLORS

# Paths
base_path = 'data/cityscapes'
val_image = 'leftImg8bit/val/frankfurt/frankfurt_000000_000294_leftImg8bit.png'
gt_path = 'gtFine/val/frankfurt/frankfurt_000000_000294_gtFine_color.png'

baseline_ckpt = 'outputs/baseline/checkpoints/best_model.pth'
stage1_ckpt = 'outputs/two-stage/stage1/checkpoints/best_model.pth'
stage2_ckpt = 'outputs/two-stage/stage2/checkpoints/best_model.pth'

# ImageNet normalization
mean = np.array([0.485, 0.456, 0.406])
std = np.array([0.229, 0.224, 0.225])

def preprocess(img, size=(512, 512)):
    img = img.resize(size, Image.BILINEAR)
    img_np = np.array(img).astype(np.float32) / 255.0
    img_np = (img_np - mean) / std
    img_tensor = torch.tensor(img_np).permute(2, 0, 1).unsqueeze(0).float()
    return img_tensor

def predict(model, img_tensor, original_size):
    with torch.no_grad():
        outputs = model(img_tensor).logits
        # Upsample to original size 
        outputs = F.interpolate(outputs, size=original_size[::-1], mode='bilinear', align_corners=False)
        pred = outputs.argmax(dim=1).squeeze().cpu().numpy()
    return pred

def create_colored_mask(mask):
    h, w = mask.shape
    color_mask = np.zeros((h, w, 3), dtype=np.uint8)
    for class_id in range(len(CITYSCAPES_COLORS)):
        color_mask[mask == class_id] = CITYSCAPES_COLORS[class_id]
    return color_mask

def load_model_from_checkpoint(ckpt_path):
    model = SegformerForSemanticSegmentation.from_pretrained(
        'nvidia/segformer-b0-finetuned-ade-512-512',
        num_labels=19,
        ignore_mismatched_sizes=True
    )
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=True)
    if 'model_state_dict' in ckpt:
        state_dict = ckpt['model_state_dict']
    else:
        state_dict = ckpt
    
    # Strip 'model.' prefix if present (from training checkpoints)
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith('model.'):
            new_state_dict[k[6:]] = v  # Remove 'model.' prefix
        else:
            new_state_dict[k] = v
    
    model.load_state_dict(new_state_dict)
    model.eval()
    return model

def main():
    # Load image
    img_path = f'{base_path}/{val_image}'
    original = Image.open(img_path).convert('RGB')
    gt = Image.open(f'{base_path}/{gt_path}').convert('RGB')

    print(f'Original: {original.size}')
    print(f'GT: {gt.size}')

    # Preprocess image
    img_tensor = preprocess(original)
    original_size = original.size

    print("Loading and running models...")

    # Run predictions
    print("Loading baseline model...")
    baseline_model = load_model_from_checkpoint(baseline_ckpt)
    baseline_pred = predict(baseline_model, img_tensor, original_size)
    print("Baseline prediction done")
    del baseline_model

    print("Loading stage1 model...")
    stage1_model = load_model_from_checkpoint(stage1_ckpt)
    stage1_pred = predict(stage1_model, img_tensor, original_size)
    print("Stage 1 prediction done")
    del stage1_model

    print("Loading stage2 model...")
    stage2_model = load_model_from_checkpoint(stage2_ckpt)
    stage2_pred = predict(stage2_model, img_tensor, original_size)
    print("Stage 2 prediction done")
    del stage2_model

    # Create colored masks
    baseline_color = create_colored_mask(baseline_pred)
    stage1_color = create_colored_mask(stage1_pred)
    stage2_color = create_colored_mask(stage2_pred)

    # Original and gt
    original_np = np.array(original)
    gt_np = np.array(gt)

    # Create combined image in two rows:
    # Row 1: Original | Ground Truth (centered)
    # Row 2: Stage 1 | Stage 2 | Baseline
    width, height = original.size
    
    # Row 1: 2 images centered (need padding to center over 3 images)
    row1_width = width * 3  # Same width as row 2
    row1 = Image.new('RGB', (row1_width, height), color=(255, 255, 255))  # White background
    # Center the 2 images: offset = (total_width - 2*image_width) / 2 = width / 2
    offset = width // 2
    row1.paste(Image.fromarray(original_np), (offset, 0))
    row1.paste(Image.fromarray(gt_np), (offset + width, 0))
    
    # Row 2: 3 model predictions
    row2 = Image.new('RGB', (width * 3, height))
    row2.paste(Image.fromarray(stage1_color), (0, 0))
    row2.paste(Image.fromarray(stage2_color), (width, 0))
    row2.paste(Image.fromarray(baseline_color), (width * 2, 0))
    
    # Combine rows vertically
    combined = Image.new('RGB', (width * 3, height * 2))
    combined.paste(row1, (0, 0))
    combined.paste(row2, (0, height))

    # Save
    combined.save('report/comparison_results/model_comparison.png')
    print(f'Saved combined image to report/comparison_results/model_comparison.png')
    print(f'Image size: {combined.size}')

if __name__ == '__main__':
    main()
