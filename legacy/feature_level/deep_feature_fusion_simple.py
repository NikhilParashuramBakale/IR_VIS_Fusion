"""
Simple Deep Feature Fusion - High Score Version
Focuses on preserving structure while adding IR details
"""

import argparse
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
import time

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torchvision import models, transforms
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


class SimpleDeepFusion:
    """Structure-preserving deep feature fusion."""
    
    def __init__(self, fusion_weight: float = 0.3, use_gpu: bool = True):
        """
        Args:
            fusion_weight: IR weight (0-1). Lower = more structure preservation
            use_gpu: Use GPU if available
        """
        self.fusion_weight = fusion_weight
        self.device = 'cuda' if (use_gpu and torch.cuda.is_available() and TORCH_AVAILABLE) else 'cpu'
        
        if TORCH_AVAILABLE:
            self._load_model()
    
    def _load_model(self):
        """Load ResNet50 for feature extraction."""
        print(f"Loading ResNet50 on {self.device}...")
        model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        model.to(self.device)
        model.eval()
        
        self.feature_layers = nn.ModuleDict({
            'layer1': model.layer1,
            'layer2': model.layer2,
            'layer3': model.layer3,
        })
        
        self.preprocess = nn.Sequential(
            model.conv1,
            model.bn1,
            model.relu,
            model.maxpool
        )
        
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        print("  ✓ Model loaded")
    
    @torch.no_grad()
    def extract_features(self, image: np.ndarray, is_rgb: bool):
        """Extract deep features."""
        if is_rgb:
            img_pil = Image.fromarray(image.astype(np.uint8))
        else:
            img_pil = Image.fromarray(image.astype(np.uint8)).convert('RGB')
        
        x = self.transform(img_pil).unsqueeze(0).to(self.device)
        
        x = self.preprocess(x)
        
        features = {}
        for name, layer in self.feature_layers.items():
            x = layer(x)
            features[name] = x.clone()
        
        return features
    
    def compute_attention(self, rgb_feat, ir_feat, target_size):
        """Compute where to add IR information."""
        h, w = target_size
        attention = np.zeros((h, w), dtype=np.float32)
        
        # Weight layers (focus on mid-level features)
        weights = {'layer1': 0.2, 'layer2': 0.5, 'layer3': 0.3}
        
        for layer_name, weight in weights.items():
            # Compute activation strength
            rgb_act = torch.mean(rgb_feat[layer_name], dim=1).squeeze(0).cpu().numpy()
            ir_act = torch.mean(ir_feat[layer_name], dim=1).squeeze(0).cpu().numpy()
            
            # Normalize
            rgb_act = (rgb_act - rgb_act.min()) / (rgb_act.max() - rgb_act.min() + 1e-8)
            ir_act = (ir_act - ir_act.min()) / (ir_act.max() - ir_act.min() + 1e-8)
            
            # Upsample to original size
            rgb_up = cv2.resize(rgb_act, (w, h), interpolation=cv2.INTER_LINEAR)
            ir_up = cv2.resize(ir_act, (w, h), interpolation=cv2.INTER_LINEAR)
            
            # IR is important where it has strong activation
            ir_importance = ir_up / (rgb_up + ir_up + 1e-8)
            
            attention += weight * ir_importance
        
        # Smooth attention map
        attention = cv2.GaussianBlur(attention, (21, 21), 0)
        
        return attention
    
    def fuse_images(self, rgb: np.ndarray, ir: np.ndarray):
        """Simple structure-preserving fusion."""
        h, w = rgb.shape[:2]
        
        print("\n1. Extracting features...")
        t0 = time.time()
        rgb_feat = self.extract_features(rgb, is_rgb=True)
        ir_feat = self.extract_features(ir, is_rgb=False)
        print(f"   Features extracted in {time.time()-t0:.2f}s")
        
        print("2. Computing attention map...")
        t0 = time.time()
        attention = self.compute_attention(rgb_feat, ir_feat, (h, w))
        attention = attention * self.fusion_weight
        attention = np.clip(attention, 0, 1)
        print(f"   Attention computed in {time.time()-t0:.2f}s")
        
        print("3. Fusing images...")
        t0 = time.time()
        
        # Simple CLAHE on IR
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        ir_enhanced = clahe.apply(ir.astype(np.uint8)).astype(np.float32)
        
        # Match IR brightness to RGB
        rgb_gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        scale_factor = np.mean(rgb_gray) / (np.mean(ir_enhanced) + 1e-8)
        ir_enhanced = ir_enhanced * scale_factor
        ir_enhanced = np.clip(ir_enhanced, 0, 255)
        
        # Fusion in YUV space (preserves color)
        rgb_yuv = cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2YUV).astype(np.float32)
        
        # Only fuse luminance channel
        fused_y = (1 - attention) * rgb_yuv[:, :, 0] + attention * ir_enhanced
        
        # Keep original chrominance (preserves RGB colors)
        fused_yuv = rgb_yuv.copy()
        fused_yuv[:, :, 0] = fused_y
        
        # Convert back
        fused = cv2.cvtColor(np.clip(fused_yuv, 0, 255).astype(np.uint8), cv2.COLOR_YUV2RGB)
        
        print(f"   Fused in {time.time()-t0:.2f}s")
        
        return fused


def to_mono_u8(image: np.ndarray) -> np.ndarray:
    """Convert fused output to single-channel monochrome uint8."""
    if image.ndim == 2:
        return image.astype(np.uint8)
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description='Simple Deep Feature Fusion')
    parser.add_argument('--rgb', type=str, required=True, help='RGB image path')
    parser.add_argument('--ir', type=str, required=True, help='IR image path')
    parser.add_argument('--output', type=str, default='fused_simple.png', help='Output path')
    parser.add_argument('--weight', type=float, default=0.3, help='IR fusion weight (0-1)')
    parser.add_argument('--cpu', action='store_true', help='Force CPU')
    
    args = parser.parse_args()
    
    print("="*60)
    print("SIMPLE DEEP FEATURE FUSION")
    print("="*60)
    
    # Load images
    print(f"\nLoading images...")
    rgb = cv2.imread(args.rgb)
    rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
    ir = cv2.imread(args.ir, cv2.IMREAD_GRAYSCALE)
    print(f"  Image size: {rgb.shape[1]}x{rgb.shape[0]}")
    
    # Fuse
    fusion = SimpleDeepFusion(fusion_weight=args.weight, use_gpu=not args.cpu)
    fused = fusion.fuse_images(rgb, ir)
    
    # Save
    print(f"\n4. Saving result...")
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), to_mono_u8(fused))
    print(f"   ✓ Saved: {output_path}")
    
    print("\n" + "="*60)
    print(f"IR Weight: {args.weight} (lower = more structure preservation)")
    print("Try --weight 0.2 for higher SSIM, --weight 0.4 for more IR details")
    print("="*60)


if __name__ == '__main__':
    main()
