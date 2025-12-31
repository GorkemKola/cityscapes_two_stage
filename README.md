# Two-Stage Fine-Tuning of SegFormer for Urban Scene Segmentation on Cityscapes

**Course:** CMP722 Advanced Computer Vision, Hacettepe University  
**Author:** Muhammed Görkem Kola (<n24120200@cs.hacettepe.edu.tr>)

---

## Abstract

This project investigates efficient semantic segmentation of urban scenes using the SegFormer-B0 architecture on the Cityscapes dataset. The primary contribution is a **two-stage training strategy** that leverages abundant coarse annotations to pre-train the model, followed by fine-tuning on high-quality pixel-level annotations. Additionally, a novel **boundary-weighted loss function** is introduced to mitigate the impact of noisy boundaries inherent in coarse annotations. The proposed method demonstrates improvements in class-specific IoU, particularly for boundary-sensitive objects like poles and traffic signs, while maintaining real-time inference speeds suitable for autonomous navigation.

## Methodology

### 1. Model Architecture

We employ **SegFormer-B0**, a lightweight transformer-based encoder-decoder architecture (3.7M parameters). Its hierarchical transformer encoder captures multi-scale features, while the MLP decoder aggregates information for dense prediction, ensuring efficiency for real-time applications.

### 2. Training Strategies

We compare three experimental approaches:

- **Baseline:** Direct fine-tuning of the pre-trained SegFormer on Cityscapes fine annotations.
- **Two-Stage (Coarse-to-Fine):**
  - _Stage 1:_ Pre-training on 20,000 coarsely annotated images to learn general semantic representations.
  - _Stage 2:_ Fine-tuning on 2,975 finely annotated images to refine boundary details.
- **Boundary-Weighted Loss:** A modification of the two-stage approach where a tanh-based distance transform down-weights the loss contribution of pixels near noisy boundaries during the coarse pre-training phase.

## Installation

```bash
git clone https://github.com/GorkemKola/segformer_cityscapes.git
cd segformer_cityscapes
pip install -e ".[all]"
```

## Usage

### Training

Reproduce the experiments using the provided scripts. The dataset is expected to be at `./data/cityscapes`.

```bash
# 1. Baseline (Direct Fine-Tuning)
python scripts/train.py --approach baseline

# 2. Two-Stage Approach (Coarse -> Fine)
python scripts/train.py --approach two-stage

# 3. Boundary-Weighted Approach
python scripts/train.py --approach two-stage_tanh
```

### Evaluation & Inference

Evaluate the trained model on the validation set or run inference on custom images.

```bash
# Evaluate model performance
python scripts/evaluate.py --checkpoint outputs/two-stage/stage2/checkpoints/best_model.pth --benchmark

# Run inference on a single image
python scripts/inference.py --checkpoint outputs/two-stage_tanh/stage2/checkpoints/best_model.pth --input data/sample.png --save-overlay
```

## Results

Performance comparison on the Cityscapes validation set:

| Approach          | mIoU       | Pixel Acc. |
| ----------------- | ---------- | ---------- |
| Baseline          | 48.88%     | 86.14%     |
| **Two-Stage**     | **55.94%** | **91.60%** |
| Boundary-Weighted | 55.19%     | 91.36%     |

_Inference Speed_: ~135FPS

_Note: Inference speed measured on NVIDIA RTX 4000 Ada Generation._

## Project Structure

- `src/`: Core implementation (dataset, model, losses, metrics).
- `scripts/`: Executable scripts for training, evaluation, and inference.
- `config/`: Configuration files for hyperparameters.
- `notebooks/`: Jupyter notebooks for demonstration and analysis.

## References

1. Xie, E., et al. "SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers." _NeurIPS_, 2021.
2. Cordts, M., et al. "The Cityscapes Dataset for Semantic Urban Scene Understanding." _CVPR_, 2016.
3. He, Y., et al. "Coarse-to-Fine Annotation Enrichment for Semantic Segmentation Learning." _CVPR_, 2021.
