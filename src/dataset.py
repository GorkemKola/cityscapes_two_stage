"""
Cityscapes Dataset implementation for SegFormer training.

Supports both fine and coarse annotations with proper label mapping
to 19 evaluation classes.
"""

import os
from typing import Dict, List, Optional, Tuple, Callable, Union

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image

try:
    from datasets import load_dataset
    HF_AVAILABLE = True
except ImportError:
    HF_AVAILABLE = False


# Cityscapes label mapping: original ID -> train ID (19 classes + ignore)
# Reference: https://github.com/mcordts/cityscapesScripts
CITYSCAPES_LABEL_MAP = {
    0: 255,   # unlabeled
    1: 255,   # ego vehicle
    2: 255,   # rectification border
    3: 255,   # out of roi
    4: 255,   # static
    5: 255,   # dynamic
    6: 255,   # ground
    7: 0,     # road
    8: 1,     # sidewalk
    9: 255,   # parking
    10: 255,  # rail track
    11: 2,    # building
    12: 3,    # wall
    13: 4,    # fence
    14: 255,  # guard rail
    15: 255,  # bridge
    16: 255,  # tunnel
    17: 5,    # pole
    18: 255,  # polegroup
    19: 6,    # traffic light
    20: 7,    # traffic sign
    21: 8,    # vegetation
    22: 9,    # terrain
    23: 10,   # sky
    24: 11,   # person
    25: 12,   # rider
    26: 13,   # car
    27: 14,   # truck
    28: 15,   # bus
    29: 255,  # caravan
    30: 255,  # trailer
    31: 16,   # train
    32: 17,   # motorcycle
    33: 18,   # bicycle
    -1: 255,  # license plate
}

# Class names for 19 evaluation classes
CITYSCAPES_CLASSES = [
    "road", "sidewalk", "building", "wall", "fence",
    "pole", "traffic light", "traffic sign", "vegetation", "terrain",
    "sky", "person", "rider", "car", "truck",
    "bus", "train", "motorcycle", "bicycle"
]

# Class colors for visualization (RGB)
CITYSCAPES_COLORS = np.array([
    [128, 64, 128],   # road
    [244, 35, 232],   # sidewalk
    [70, 70, 70],     # building
    [102, 102, 156],  # wall
    [190, 153, 153],  # fence
    [153, 153, 153],  # pole
    [250, 170, 30],   # traffic light
    [220, 220, 0],    # traffic sign
    [107, 142, 35],   # vegetation
    [152, 251, 152],  # terrain
    [70, 130, 180],   # sky
    [220, 20, 60],    # person
    [255, 0, 0],      # rider
    [0, 0, 142],      # car
    [0, 0, 70],       # truck
    [0, 60, 100],     # bus
    [0, 80, 100],     # train
    [0, 0, 230],      # motorcycle
    [119, 11, 32],    # bicycle
], dtype=np.uint8)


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
        
        # Build file lists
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
        
        # Convert to tensors if not already
        if isinstance(image, np.ndarray):
            image = torch.from_numpy(image.transpose(2, 0, 1)).float() / 255.0
        if isinstance(label, np.ndarray):
            label = torch.from_numpy(label).long()
        elif isinstance(label, torch.Tensor):
            label = label.long()  # Ensure Long dtype for CrossEntropyLoss
            
        result = {
            "pixel_values": image,
            "labels": label,
        }
        
        if self.return_metadata:
            result["image_path"] = self.images[idx]
            result["label_path"] = self.labels[idx]
            
        return result


class CityscapesHFDataset(Dataset):
    """
    Cityscapes dataset loaded from HuggingFace datasets hub.
    
    Requires accepting the license at: https://huggingface.co/datasets/cityscapes
    
    Args:
        split: 'train' or 'validation'
        transform: Albumentations transform to apply
    """
    
    def __init__(
        self,
        split: str = "train",
        transform: Optional[Callable] = None,
    ):
        if not HF_AVAILABLE:
            raise ImportError("Please install datasets: pip install datasets")
            
        # HuggingFace uses 'validation' instead of 'val'
        hf_split = "validation" if split == "val" else split
        
        print(f"Loading Cityscapes {hf_split} split from HuggingFace...")
        self.dataset = load_dataset("cityscapes", "semantic", split=hf_split)
        self.transform = transform
        
        print(f"Loaded {len(self.dataset)} images")
        
    def __len__(self) -> int:
        return len(self.dataset)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = self.dataset[idx]
        
        # Get image and semantic segmentation
        image = np.array(item["image"].convert("RGB"))
        label = np.array(item["semantic_segmentation"])
        
        # Convert label IDs to train IDs
        label = convert_label_to_trainid(label)
        
        # Apply transforms
        if self.transform is not None:
            transformed = self.transform(image=image, mask=label)
            image = transformed["image"]
            label = transformed["mask"]
        
        # Convert to tensors if not already
        if isinstance(image, np.ndarray):
            image = torch.from_numpy(image.transpose(2, 0, 1)).float() / 255.0
        if isinstance(label, np.ndarray):
            label = torch.from_numpy(label).long()
            
        return {
            "pixel_values": image,
            "labels": label,
        }


def get_cityscapes_dataloader(
    root: Optional[str] = None,
    split: str = "train",
    mode: str = "fine",
    transform: Optional[Callable] = None,
    batch_size: int = 8,
    num_workers: int = 4,
    pin_memory: bool = True,
    use_huggingface: bool = False,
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
        use_huggingface: Whether to use HuggingFace dataset
        shuffle: Whether to shuffle (default: True for train, False otherwise)
        
    Returns:
        DataLoader instance
    """
    if shuffle is None:
        shuffle = (split == "train")
    
    if use_huggingface:
        if mode == "coarse":
            raise ValueError("Coarse annotations not available on HuggingFace")
        dataset = CityscapesHFDataset(split=split, transform=transform)
    else:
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
    
    # Avoid division by zero
    class_counts = class_counts.clamp(min=1)
    
    if method == "inverse_frequency":
        weights = 1.0 / class_counts
    elif method == "sqrt_inverse":
        weights = 1.0 / torch.sqrt(class_counts)
    else:
        raise ValueError(f"Unknown weighting method: {method}")
    
    # Normalize weights
    weights = weights / weights.sum() * num_classes
    
    print(f"Class weights computed: min={weights.min():.4f}, max={weights.max():.4f}")
    return weights


if __name__ == "__main__":
    # Quick test
    print("Testing Cityscapes dataset loading...")
    print(f"Number of classes: {len(CITYSCAPES_CLASSES)}")
    print(f"Classes: {CITYSCAPES_CLASSES}")
