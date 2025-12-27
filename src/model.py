"""
SegFormer model wrapper for Cityscapes semantic segmentation.

Uses HuggingFace transformers with pretrained weights from NVIDIA.
"""

from typing import Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
from transformers import (
    SegformerForSemanticSegmentation,
    SegformerConfig,
    SegformerImageProcessor,
)


class SegFormerWrapper(nn.Module):
    """
    Wrapper around HuggingFace SegFormer for Cityscapes segmentation.
    
    Handles:
    - Loading pretrained model and adapting num_classes
    - Proper output resizing to match input resolution
    - ONNX export functionality
    
    Args:
        model_name: HuggingFace model name or path
        num_classes: Number of output classes (19 for Cityscapes)
        pretrained: Whether to load pretrained weights
        image_size: Expected input image size (H, W)
    """
    
    def __init__(
        self,
        model_name: str = "nvidia/segformer-b0-finetuned-ade-512-512",
        num_classes: int = 19,
        pretrained: bool = True,
        image_size: Tuple[int, int] = (512, 512),
    ):
        super().__init__()
        
        self.num_classes = num_classes
        self.image_size = image_size
        
        if pretrained:
            # Load pretrained model and modify the classification head
            print(f"Loading pretrained model: {model_name}")
            self.model = SegformerForSemanticSegmentation.from_pretrained(
                model_name,
                num_labels=num_classes,
                ignore_mismatched_sizes=True,  # Allow different num_classes
            )
        else:
            # Create model from scratch with B0 config
            print("Creating SegFormer-B0 model from scratch")
            config = SegformerConfig(
                num_labels=num_classes,
                num_channels=3,
                num_encoder_blocks=4,
                depths=[2, 2, 2, 2],
                sr_ratios=[8, 4, 2, 1],
                hidden_sizes=[32, 64, 160, 256],
                patch_sizes=[7, 3, 3, 3],
                strides=[4, 2, 2, 2],
                num_attention_heads=[1, 2, 5, 8],
                mlp_ratios=[4, 4, 4, 4],
                decoder_hidden_size=256,
            )
            self.model = SegformerForSemanticSegmentation(config)
        
        # Create image processor for preprocessing
        self.processor = SegformerImageProcessor(
            do_resize=True,
            size={"height": image_size[0], "width": image_size[1]},
            do_normalize=True,
            image_mean=[0.485, 0.456, 0.406],
            image_std=[0.229, 0.224, 0.225],
        )
        
        # Count parameters
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f"Total parameters: {total_params / 1e6:.2f}M")
        print(f"Trainable parameters: {trainable_params / 1e6:.2f}M")
        
    def forward(
        self,
        pixel_values: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        return_loss: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            pixel_values: Input images [B, 3, H, W], normalized
            labels: Ground truth labels [B, H, W] with values 0-18, 255 for ignore
            return_loss: Whether to compute and return loss
            
        Returns:
            Dictionary with 'logits' and optionally 'loss'
        """
        outputs = self.model(
            pixel_values=pixel_values,
            labels=labels if return_loss else None,
            return_dict=True,
        )
        
        # Upsample logits to match input resolution
        logits = outputs.logits  # [B, num_classes, H/4, W/4]
        logits = nn.functional.interpolate(
            logits,
            size=pixel_values.shape[-2:],  # Match input H, W
            mode="bilinear",
            align_corners=False,
        )
        
        result = {"logits": logits}
        if return_loss and labels is not None:
            result["loss"] = outputs.loss
            
        return result
    
    def predict(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """
        Get predicted segmentation mask.
        
        Args:
            pixel_values: Input images [B, 3, H, W]
            
        Returns:
            Predicted labels [B, H, W]
        """
        with torch.no_grad():
            outputs = self.forward(pixel_values, return_loss=False)
            predictions = outputs["logits"].argmax(dim=1)
        return predictions
    
    @torch.no_grad()
    def export_onnx(
        self,
        output_path: str,
        opset_version: int = 14,
        dynamic_axes: bool = True,
    ):
        """
        Export model to ONNX format.
        
        Args:
            output_path: Path to save ONNX model
            opset_version: ONNX opset version
            dynamic_axes: Whether to use dynamic input/output sizes
        """
        self.eval()
        
        # Create dummy input
        dummy_input = torch.randn(1, 3, *self.image_size)
        
        # Define dynamic axes
        if dynamic_axes:
            dynamic = {
                "pixel_values": {0: "batch_size"},
                "logits": {0: "batch_size"},
            }
        else:
            dynamic = None
        
        # Export
        torch.onnx.export(
            self,
            (dummy_input,),
            output_path,
            input_names=["pixel_values"],
            output_names=["logits"],
            dynamic_axes=dynamic,
            opset_version=opset_version,
            do_constant_folding=True,
        )
        
        print(f"Model exported to ONNX: {output_path}")
        
    def get_param_groups(
        self,
        lr_encoder: float = 1e-5,
        lr_decoder: float = 1e-4,
        weight_decay: float = 0.01,
    ) -> list:
        """
        Get parameter groups with different learning rates for encoder/decoder.
        
        Args:
            lr_encoder: Learning rate for encoder
            lr_decoder: Learning rate for decoder
            weight_decay: Weight decay value
            
        Returns:
            List of parameter group dicts for optimizer
        """
        encoder_params = []
        decoder_params = []
        no_decay_params = []
        
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
                
            if "decode_head" in name:
                if "bias" in name or "norm" in name:
                    no_decay_params.append(param)
                else:
                    decoder_params.append(param)
            else:
                if "bias" in name or "norm" in name:
                    no_decay_params.append(param)
                else:
                    encoder_params.append(param)
        
        return [
            {"params": encoder_params, "lr": lr_encoder, "weight_decay": weight_decay},
            {"params": decoder_params, "lr": lr_decoder, "weight_decay": weight_decay},
            {"params": no_decay_params, "lr": lr_decoder, "weight_decay": 0.0},
        ]


def get_model(
    num_classes: int = 19,
    model_name: str = "nvidia/segformer-b0-finetuned-ade-512-512",
    pretrained: bool = True,
    image_size: Tuple[int, int] = (512, 512),
) -> SegFormerWrapper:
    """
    Factory function to create SegFormer model.
    
    Args:
        num_classes: Number of output classes
        model_name: HuggingFace model name
        pretrained: Whether to use pretrained weights
        image_size: Input image size (H, W)
        
    Returns:
        SegFormerWrapper instance
    """
    return SegFormerWrapper(
        model_name=model_name,
        num_classes=num_classes,
        pretrained=pretrained,
        image_size=image_size,
    )


if __name__ == "__main__":
    # Quick test
    print("Testing SegFormer model...")
    
    model = get_model(num_classes=19)
    
    # Test forward pass
    dummy_input = torch.randn(2, 3, 512, 512)
    dummy_labels = torch.randint(0, 19, (2, 512, 512))
    
    outputs = model(dummy_input, dummy_labels)
    print(f"Input shape: {dummy_input.shape}")
    print(f"Output logits shape: {outputs['logits'].shape}")
    print(f"Loss: {outputs['loss'].item():.4f}")
    
    # Test prediction
    preds = model.predict(dummy_input)
    print(f"Predictions shape: {preds.shape}")
