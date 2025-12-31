"""
Tanh weighted loss for semantic segmentation.

Weights pixels based on distance from class boundaries.
Uses a blend of weighted and unweighted loss for stable training.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class TanhWeightedLoss(nn.Module):
    """
    Cross-entropy loss with boundary-distance based Tanh weighting.
    
    Uses a blend: (1-alpha)*standard_CE + alpha*weighted_CE
    This ensures stable training while still emphasizing interior pixels.
    
    Args:
        sigma: Sigma for Tanh falloff (default 10.0 pixels)
        alpha: Blend factor (0=standard CE, 1=fully weighted, default 0.5)
        ignore_index: Label value to ignore
        weight: Optional class weights
    """
    
    def __init__(
        self,
        sigma: float = 10.0,
        alpha: float = 0.5,
        ignore_index: int = 255,
        weight: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.sigma = sigma
        self.alpha = alpha
        self.ignore_index = ignore_index
        
        if weight is not None:
            self.register_buffer('weight', weight)
        else:
            self.weight = None
    
    def _compute_boundary_weights(self, labels: torch.Tensor) -> torch.Tensor:
        """Compute weights based on distance from class boundaries."""
        B, H, W = labels.shape
        
        labels_float = labels.float().unsqueeze(1)
        
        padded = F.pad(labels_float, [1, 1, 1, 1], mode='replicate')
        diff_up = (labels_float != padded[:, :, :-2, 1:-1]).float()
        diff_down = (labels_float != padded[:, :, 2:, 1:-1]).float()
        diff_left = (labels_float != padded[:, :, 1:-1, :-2]).float()
        diff_right = (labels_float != padded[:, :, 1:-1, 2:]).float()
        boundary = (diff_up + diff_down + diff_left + diff_right > 0).float()
        
        max_dist = int(3 * self.sigma)
        distance = torch.zeros_like(boundary)
        frontier = boundary.clone()
        
        for d in range(1, max_dist + 1):
            padded_frontier = F.pad(frontier, [1, 1, 1, 1], mode='constant', value=0)
            dilated = F.max_pool2d(padded_frontier, kernel_size=3, stride=1, padding=0)
            new_pixels = (dilated > 0) & (distance == 0) & (boundary == 0)
            distance = distance + new_pixels.float() * d
            frontier = new_pixels.float()
        

        
        distance = torch.where(
            (distance == 0) & (boundary == 0),
            torch.full_like(distance, max_dist),
            distance
        )
        

        
        normalized_dist = distance / max_dist
        weights = torch.tanh(normalized_dist * 3)
        weights = weights.squeeze(1)
        
        return weights
    
    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Compute blended boundary-weighted cross-entropy loss."""

        standard_ce = F.cross_entropy(
            logits, labels,
            weight=self.weight,
            ignore_index=self.ignore_index,
            reduction='mean',
        )
        
        if self.alpha == 0:
            return standard_ce

        
        ce_per_pixel = F.cross_entropy(
            logits, labels,
            weight=self.weight,
            ignore_index=self.ignore_index,
            reduction='none',
        )
                
        raw_weights = self._compute_boundary_weights(labels)
        
        valid_mask = labels != self.ignore_index
        weights = raw_weights.clone()
        weights[~valid_mask] = 0
        
        weight_sum = weights.sum().clamp(min=1e-6)
        
        weighted_ce = (ce_per_pixel * weights).sum() / weight_sum
        
        return (1 - self.alpha) * standard_ce + self.alpha * weighted_ce
