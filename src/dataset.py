"""
Cityscapes Dataset implementation for SegFormer training.

Supports both fine and coarse annotations with proper label mapping
to 19 evaluation classes.
"""

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Callable, Union

import numpy as np
import torch
import yaml
from torch.utils.data import Dataset, DataLoader
from PIL import Image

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


# Load constants from config
CITYSCAPES_LABEL_MAP, CITYSCAPES_CLASSES, CITYSCAPES_COLORS = _init_cityscapes_constants()


def convert_label_to_trainid(label: np.ndarray) -> np.ndarray:
    """Convert Cityscapes label IDs to training IDs (0-18, 255 for ignore)."""
    trainid_label = np.full_like(label, 255, dtype=np.uint8)
    for orig_id, train_id in CITYSCAPES_LABEL_MAP.items():
        if orig_id >= 0:  # Handle -1 (license plate) separately
            trainid_label[label == orig_id] = train_id
    return trainid_label


class CityscapesDataset(Dataset):
    """
    Cityscapes dataset for semantic segmentation.
    
    Supports loading from:
    - Local directory structure
    - HuggingFace datasets
    
    Args:
        root: Root directory of Cityscapes dataset
        split: 'train', 'val', or 'test'
        mode: 'fine' or 'coarse' annotations
        transform: Albumentations transform to apply
        return_metadata: Whether to return file paths and metadata
    """
    
    def __init__(
        self,
        root: str,
        split: str = "train",
        mode: str = "fine",
        transform: Optional[Callable] = None,
        return_metadata: bool = False,
    ):
        self.root = root
        self.split = split
        self.mode = mode
        self.transform = transform
        self.return_metadata = return_metadata
        
        # Validate inputs
        assert split in ["train", "val", "test"], f"Invalid split: {split}"
        assert mode in ["fine", "coarse"], f"Invalid mode: {mode}"
        
        self.images = []
        self.labels = []
        self._load_file_list()
        
    def _load_file_list(self):
        """Load image and label file paths from disk."""
        if self.mode == "fine":
            img_dir = os.path.join(self.root, "leftImg8bit", self.split)
            lbl_dir = os.path.join(self.root, "gtFine", self.split)
        else:
            # Coarse annotations use train_extra split
            img_dir = os.path.join(self.root, "leftImg8bit", "train_extra")
            lbl_dir = os.path.join(self.root, "gtCoarse", "train_extra")
        
        if not os.path.exists(img_dir):
            raise FileNotFoundError(f"Image directory not found: {img_dir}")
            
        # Walk through city folders
        for city in sorted(os.listdir(img_dir)):
            city_img_dir = os.path.join(img_dir, city)
            city_lbl_dir = os.path.join(lbl_dir, city)
            
            if not os.path.isdir(city_img_dir):
                continue
                
            for img_file in sorted(os.listdir(city_img_dir)):
                if not img_file.endswith("_leftImg8bit.png"):
                    continue
                    
                # Construct label filename
                if self.mode == "fine":
                    lbl_file = img_file.replace("_leftImg8bit.png", "_gtFine_labelIds.png")
                else:
                    lbl_file = img_file.replace("_leftImg8bit.png", "_gtCoarse_labelIds.png")
                
                img_path = os.path.join(city_img_dir, img_file)
                lbl_path = os.path.join(city_lbl_dir, lbl_file)
                
                if os.path.exists(lbl_path):
                    self.images.append(img_path)
                    self.labels.append(lbl_path)
                    
        print(f"Loaded {len(self.images)} {self.mode} images for {self.split} split")
        
    def __len__(self) -> int:
        return len(self.images)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        # Load image and label
        image = np.array(Image.open(self.images[idx]).convert("RGB"))
        label = np.array(Image.open(self.labels[idx]))
        
        # Convert label IDs to train IDs
        label = convert_label_to_trainid(label)
        
        # Apply transforms
        if self.transform is not None:
            transformed = self.transform(image=image, mask=label)
            image = transformed["image"]
            label = transformed["mask"]
        
        if isinstance(image, np.ndarray):
            image = torch.from_numpy(image.transpose(2, 0, 1)).float() / 255.0
        if isinstance(label, np.ndarray):
            label = torch.from_numpy(label).long()
        elif isinstance(label, torch.Tensor):
            label = label.long()
            
        result = {
            "pixel_values": image,
            "labels": label,
        }
        
        if self.return_metadata:
            result["image_path"] = self.images[idx]
            result["label_path"] = self.labels[idx]
            
        return result

def get_cityscapes_dataloader(
    root: Optional[str] = None,
    split: str = "train",
    mode: str = "fine",
    transform: Optional[Callable] = None,
    batch_size: int = 8,
    num_workers: int = 4,
    pin_memory: bool = True,
    shuffle: Optional[bool] = None,
) -> DataLoader:
    """
    Create a DataLoader for Cityscapes dataset.
    
    Args:
        root: Root directory of local Cityscapes dataset
        split: 'train', 'val', or 'test'
        mode: 'fine' or 'coarse' annotations (only for local dataset)
        transform: Albumentations transform
        batch_size: Batch size
        num_workers: Number of data loading workers
        pin_memory: Whether to pin memory for faster GPU transfer
        shuffle: Whether to shuffle (default: True for train, False otherwise)
        
    Returns:
        DataLoader instance
    """
    if shuffle is None:
        shuffle = (split == "train")
    
    if root is None:
        raise ValueError("Must provide root directory for local dataset")

    dataset = CityscapesDataset(
        root=root, split=split, mode=mode, transform=transform
    )
    
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=(split == "train"),
    )


def compute_class_weights(
    dataloader: DataLoader,
    num_classes: int = 19,
    ignore_index: int = 255,
    method: str = "inverse_frequency",
) -> torch.Tensor:
    """
    Compute class weights from dataset for handling class imbalance.
    
    Args:
        dataloader: DataLoader to compute weights from
        num_classes: Number of classes
        ignore_index: Index to ignore in labels
        method: 'inverse_frequency' or 'sqrt_inverse'
        
    Returns:
        Tensor of class weights
    """
    print("Computing class weights...")
    class_counts = torch.zeros(num_classes)
    
    for batch in dataloader:
        labels = batch["labels"]
        for c in range(num_classes):
            class_counts[c] += (labels == c).sum().item()
    
    class_counts = class_counts.clamp(min=1)
    
    if method == "inverse_frequency":
        weights = 1.0 / class_counts
    elif method == "sqrt_inverse":
        weights = 1.0 / torch.sqrt(class_counts)
    else:
        raise ValueError(f"Unknown weighting method: {method}")
    
    weights = weights / weights.sum() * num_classes
    
    print(f"Class weights computed: min={weights.min():.4f}, max={weights.max():.4f}")
    return weights


if __name__ == "__main__":
    # Quick test
    print("Testing Cityscapes dataset loading...")
    print(f"Number of classes: {len(CITYSCAPES_CLASSES)}")
    print(f"Classes: {CITYSCAPES_CLASSES}")
