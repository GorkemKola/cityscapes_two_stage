# SegFormer Cityscapes: Urban Scene Segmentation for Autonomous Robotic Navigation

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A PyTorch implementation of SegFormer-B0 for semantic segmentation on the Cityscapes dataset, designed for autonomous robotic navigation applications.

**CMP722 Advanced Computer Vision - Project**

## 🎯 Project Overview

This project fine-tunes SegFormer-B0 on Cityscapes for real-time urban scene understanding. Key features:

- **Two training approaches**: Two-stage fine-tuning (coarse → fine) vs. direct fine-tuning
- **19-class urban segmentation**: Roads, vehicles, pedestrians, buildings, etc.
- **Real-time inference**: Target >30 FPS on NVIDIA RTX GPUs
- **Edge deployment ready**: ~3.7M parameters, ONNX export support

## 📁 Project Structure

```
segformer_cityscapes/
├── config/
│   └── config.yaml          # Training configuration
├── src/
│   ├── dataset.py           # Cityscapes data loading
│   ├── model.py             # SegFormer model wrapper
│   ├── trainer.py           # Training logic
│   ├── metrics.py           # Evaluation metrics
│   ├── transforms.py        # Data augmentation
│   └── visualization.py     # Visualization utilities
├── scripts/
│   ├── train.py             # Training script
│   ├── evaluate.py          # Evaluation script
│   └── inference.py         # Inference script
├── notebooks/
│   └── demo.ipynb           # Interactive demo notebook
├── pyproject.toml           # Project dependencies
└── README.md
```

## 🚀 Quick Start

### 1. Installation

```bash
# Clone and install
cd segformer_cityscapes
pip install -e .

# For development
pip install -e ".[dev]"

# For all features (ONNX, WandB, Jupyter)
pip install -e ".[all]"
```

### 2. Data Setup

**Option A: HuggingFace (Recommended)**

Accept the license at [huggingface.co/datasets/cityscapes](https://huggingface.co/datasets/cityscapes), then:

```bash
huggingface-cli login
```

**Option B: Local Download**

1. Register at [cityscapes-dataset.com](https://www.cityscapes-dataset.com/)
2. Download `leftImg8bit_trainvaltest.zip` and `gtFine_trainvaltest.zip`
3. Extract to `./data/cityscapes/`

### 3. Training

```bash
# Baseline: Direct fine-tuning on fine annotations
python scripts/train.py --config config/config.yaml --approach baseline

# Two-stage: Coarse → Fine fine-tuning (requires local data)
python scripts/train.py --config config/config.yaml --approach two-stage

# With custom settings
python scripts/train.py --approach baseline --epochs 50 --batch-size 4 --lr 3e-5
```

### 4. Evaluation

```bash
# Evaluate trained model
python scripts/evaluate.py \
    --checkpoint outputs/baseline/checkpoints/best_model.pth \
    --visualize \
    --benchmark
```

### 5. Inference

```bash
# Single image
python scripts/inference.py \
    --checkpoint outputs/baseline/checkpoints/best_model.pth \
    --input path/to/image.jpg \
    --save-overlay

# Directory of images
python scripts/inference.py \
    --checkpoint outputs/baseline/checkpoints/best_model.pth \
    --input-dir ./images/ \
    --output-dir ./results/
    
# Export to ONNX
python scripts/inference.py \
    --checkpoint outputs/baseline/checkpoints/best_model.pth \
    --export-onnx model.onnx
```

## 📊 Expected Performance

| Metric | Target | SegFormer-B0 Baseline |
|--------|--------|----------------------|
| mIoU | >75% | ~76.4% |
| Pixel Accuracy | >95% | ~96% |
| Inference Speed | >30 FPS | 28-40 FPS (RTX 4000) |
| Model Size | ~15 MB | 14.7 MB |

## 🏗️ Training Configuration

Key hyperparameters in `config/config.yaml`:

```yaml
# Model
model:
  name: "nvidia/segformer-b0-finetuned-ade-512-512"
  num_classes: 19

# Training
training:
  stage1:  # Coarse annotations
    epochs: 25
    learning_rate: 6.0e-5
  stage2:  # Fine annotations
    epochs: 100
    learning_rate: 3.0e-5
    batch_size: 8
  
  optimizer:
    name: "adamw"
    weight_decay: 0.01
```

## 🎨 Cityscapes Classes

The model segments 19 urban classes:

| Category | Classes |
|----------|---------|
| Flat | road, sidewalk |
| Human | person, rider |
| Vehicle | car, truck, bus, train, motorcycle, bicycle |
| Construction | building, wall, fence |
| Object | pole, traffic light, traffic sign |
| Nature | vegetation, terrain |
| Sky | sky |

## 📈 Monitoring

Training logs are saved to TensorBoard:

```bash
tensorboard --logdir outputs/baseline/logs
```

## 🔧 Advanced Usage

### Custom Class Weighting

Handle class imbalance with inverse frequency weighting:

```yaml
training:
  class_weighting: "inverse_frequency"  # or "sqrt_inverse", "none"
```

### Learning Rate Scheduling

Polynomial decay with warmup:

```yaml
training:
  scheduler:
    name: "polynomial"
    power: 1.0
    min_lr: 1.0e-7
```

### Early Stopping

```yaml
training:
  early_stopping:
    enabled: true
    patience: 15
    metric: "val_miou"
```

## 📚 References

1. Xie et al., "SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers", NeurIPS 2021
2. Cordts et al., "The Cityscapes Dataset for Semantic Urban Scene Understanding", CVPR 2016

## 📄 License

MIT License - see LICENSE file for details.

## 👤 Author

**Muhammed Görkem Kola**  
Department of Computer Engineering, Hacettepe University  
n24120200@cs.hacettepe.edu.tr
