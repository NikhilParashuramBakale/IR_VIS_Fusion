"""
Deep Feature-Based RGB-IR Fusion - Fast Version (No Visualizations)
Produces only the final fused image with timing information.
"""

import argparse
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
from typing import Tuple, Dict
import time


def to_mono_u8(image: np.ndarray) -> np.ndarray:
    """Convert fused output to single-channel monochrome uint8."""
    if image.ndim == 2:
        return image.astype(np.uint8)
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.uint8)

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torchvision import models, transforms
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("Warning: PyTorch not available. Using fallback feature extraction.")


class DeepFeatureFusionFast:
    """Fast deep feature fusion without visualizations."""
    
    def __init__(self, model_name: str = 'resnet50', fusion_weight: float = 0.6, 
                 use_gpu: bool = True, use_compile: bool = False):
        """
        Initialize Deep Feature Fusion.
        
        Args:
            model_name: CNN model ('resnet50', 'resnet101', 'vgg19')
            fusion_weight: IR fusion weight (0-1)
            use_gpu: Use GPU if available
            use_compile: Use torch.compile for optimization (PyTorch 2.0+)
        """
        self.model_name = model_name
        self.fusion_weight = fusion_weight
        self.use_compile = use_compile
        self.device = 'cuda' if (use_gpu and torch.cuda.is_available() and TORCH_AVAILABLE) else 'cpu'
        self.feature_extractor = None
        self.use_amp = self.device == 'cuda'
        
        if TORCH_AVAILABLE:
            self._load_feature_extractor()
    
    def _load_feature_extractor(self):
        """Load pretrained CNN as feature extractor."""
        print(f"Loading {self.model_name.upper()} on {self.device}...")
        
        # Load pretrained model
        if self.model_name == 'resnet50':
            model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
            print("  ✓ ResNet50 loaded")
        elif self.model_name == 'resnet101':
            model = models.resnet101(weights=models.ResNet101_Weights.DEFAULT)
            print("  ✓ ResNet101 loaded")
        elif self.model_name == 'vgg19':
            model = models.vgg19(weights=models.VGG19_Weights.DEFAULT)
            print("  ✓ VGG19 loaded")
        else:
            model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
            print("  ⚠ Unknown model, using ResNet50")
        
        model.to(self.device)
        model.eval()
        
        # Extract intermediate layers
        if 'resnet' in self.model_name:
            self.feature_extractor = nn.ModuleDict({
                'conv1': model.conv1,
                'bn1': model.bn1,
                'relu': model.relu,
                'maxpool': model.maxpool,
                'layer1': model.layer1,
                'layer2': model.layer2,
                'layer3': model.layer3,
                'layer4': model.layer4
            })
        else:
            self.feature_extractor = model
        
        # Apply torch.compile for optimization
        if self.use_compile and hasattr(torch, 'compile'):
            print("  ✓ Applying torch.compile...")
            if 'resnet' in self.model_name:
                for key in self.feature_extractor:
                    self.feature_extractor[key] = torch.compile(self.feature_extractor[key])
            else:
                self.feature_extractor = torch.compile(self.feature_extractor)
            print("  ✓ Model compiled")
        
        # Image preprocessing
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    def load_image_pair(self, rgb_path: Path, ir_path: Path) -> Tuple[np.ndarray, np.ndarray]:
        """Load and preprocess RGB and IR image pair."""
        rgb = np.array(Image.open(rgb_path).convert('RGB'))
        ir = np.array(Image.open(ir_path).convert('L'))
        
        # Resize to match dimensions
        if rgb.shape[:2] != ir.shape[:2]:
            h, w = min(rgb.shape[0], ir.shape[0]), min(rgb.shape[1], ir.shape[1])
            rgb = cv2.resize(rgb, (w, h))
            ir = cv2.resize(ir, (w, h))
        
        return rgb, ir
    
    def extract_deep_features(self, image: np.ndarray, is_rgb: bool = True) -> Dict[str, torch.Tensor]:
        """Extract deep features from image."""
        if not TORCH_AVAILABLE or self.feature_extractor is None:
            return self._fallback_features(image, is_rgb)
        
        # Prepare input
        if not is_rgb:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        
        img_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        # Extract features
        features = {}
        x = img_tensor
        
        with torch.no_grad():
            if self.use_amp:
                with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
                    x = self.feature_extractor['conv1'](x)
                    x = self.feature_extractor['bn1'](x)
                    x = self.feature_extractor['relu'](x)
                    x = self.feature_extractor['maxpool'](x)
                    x = self.feature_extractor['layer1'](x)
                    
                    for layer_name in ['layer2', 'layer3', 'layer4']:
                        x = self.feature_extractor[layer_name](x)
                        features[layer_name] = x.clone().float()
            else:
                x = self.feature_extractor['conv1'](x)
                x = self.feature_extractor['bn1'](x)
                x = self.feature_extractor['relu'](x)
                x = self.feature_extractor['maxpool'](x)
                x = self.feature_extractor['layer1'](x)
                
                for layer_name in ['layer2', 'layer3', 'layer4']:
                    x = self.feature_extractor[layer_name](x)
                    features[layer_name] = x.clone()
        
        return features
    
    def _fallback_features(self, image: np.ndarray, is_rgb: bool) -> Dict[str, np.ndarray]:
        """Fallback feature extraction using traditional methods."""
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if is_rgb else image
        h, w = gray.shape
        
        features = {}
        features['layer2'] = cv2.resize(cv2.GaussianBlur(gray, (5, 5), 1.0), (w // 4, h // 4))
        features['layer3'] = cv2.resize(cv2.GaussianBlur(gray, (5, 5), 1.5), (w // 8, h // 8))
        features['layer4'] = cv2.resize(cv2.GaussianBlur(gray, (5, 5), 2.0), (w // 16, h // 16))
        
        return features
    
    def compute_activation_map(self, features: torch.Tensor) -> np.ndarray:
        """Compute spatial activation map from feature tensor."""
        if isinstance(features, torch.Tensor):
            activation = torch.mean(features, dim=1).squeeze(0).cpu().numpy()
        else:
            activation = features
        
        activation = (activation - activation.min()) / (activation.max() - activation.min() + 1e-8)
        return activation
    
    def create_attention_map(self, rgb_features: Dict, ir_features: Dict, 
                           target_size: Tuple[int, int]) -> np.ndarray:
        """Create attention-based fusion weight map."""
        h, w = target_size
        attention_map = np.zeros((h, w), dtype=np.float32)
        
        feature_weights = [0.3, 0.4, 0.3]
        
        for layer_name, weight in zip(['layer2', 'layer3', 'layer4'], feature_weights):
            rgb_activation = self.compute_activation_map(rgb_features[layer_name])
            ir_activation = self.compute_activation_map(ir_features[layer_name])
            
            rgb_up = cv2.resize(rgb_activation, (w, h), interpolation=cv2.INTER_LINEAR)
            ir_up = cv2.resize(ir_activation, (w, h), interpolation=cv2.INTER_LINEAR)
            
            total_activation = rgb_up + ir_up + 1e-8
            ir_importance = ir_up / total_activation
            
            attention_map += weight * ir_importance
        
        attention_map = attention_map / sum(feature_weights)
        attention_map = cv2.GaussianBlur(attention_map, (15, 15), 0)
        
        return attention_map
    
    def fuse_images(self, rgb: np.ndarray, ir: np.ndarray) -> Tuple[np.ndarray, Dict]:
        """Fuse RGB and IR images using deep features."""
        timing = {}
        h, w = rgb.shape[:2]
        
        # Extract features
        rgb_start = time.time()
        rgb_features = self.extract_deep_features(rgb, is_rgb=True)
        timing['rgb_extraction'] = time.time() - rgb_start
        
        ir_start = time.time()
        ir_features = self.extract_deep_features(ir, is_rgb=False)
        timing['ir_extraction'] = time.time() - ir_start
        
        # Attention map
        attention_start = time.time()
        ir_weight = self.create_attention_map(rgb_features, ir_features, (h, w))
        ir_weight = ir_weight * self.fusion_weight
        ir_weight = np.clip(ir_weight, 0, 1)
        timing['attention'] = time.time() - attention_start
        
        # Fusion
        fusion_start = time.time()
        
        # Enhanced IR preprocessing (reduced intensity)
        ir_uint8 = ir.astype(np.uint8)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))  # Reduced from 4.0 to 2.0
        ir_enhanced = clahe.apply(ir_uint8).astype(np.float32)
        
        # Brightness normalization
        rgb_gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        rgb_brightness = np.mean(rgb_gray)
        ir_brightness = np.mean(ir_enhanced)
        if ir_brightness > 0:
            ir_enhanced = ir_enhanced * (rgb_brightness / ir_brightness) * 1.1
            ir_enhanced = np.clip(ir_enhanced, 0, 255)
        
        # Simplified IR representation (less color distortion)
        ir_norm = ((ir_enhanced - ir_enhanced.min()) / (ir_enhanced.max() - ir_enhanced.min() + 1e-8) * 255).astype(np.uint8)
        # Use grayscale instead of colormap to preserve structure
        ir_gray_3ch = np.stack([ir_enhanced, ir_enhanced, ir_enhanced], axis=-1)
        ir_3ch = ir_gray_3ch  # Removed colormap blending
        
        # Color-preserving fusion in YUV space
        rgb_yuv = cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2YUV).astype(np.float32)
        ir_y = np.mean(ir_3ch, axis=2)
        fused_y = (1 - ir_weight) * rgb_yuv[:, :, 0] + ir_weight * ir_y
        
        fused_yuv = rgb_yuv.copy()
        fused_yuv[:, :, 0] = fused_y
        fused = cv2.cvtColor(np.clip(fused_yuv, 0, 255).astype(np.uint8), cv2.COLOR_YUV2RGB).astype(np.float32)
        
        # Reduced IR color blending (only in very high attention areas)
        weight_3ch = np.stack([ir_weight, ir_weight, ir_weight], axis=-1)
        high_attention = (ir_weight > 0.7).astype(np.float32)  # Increased threshold from 0.5 to 0.7
        high_attention_3ch = np.stack([high_attention, high_attention, high_attention], axis=-1)
        color_blend = high_attention_3ch * 0.1  # Reduced from 0.2 to 0.1
        fused = fused * (1 - color_blend) + ir_3ch * color_blend
        
        # Brightness preservation
        rgb_mean = np.mean(rgb.astype(np.float32))
        fused_mean = np.mean(fused)
        if fused_mean > 0:
            brightness_factor = rgb_mean / fused_mean
            fused = fused * np.clip(brightness_factor, 0.95, 1.15)
        
        # Reduced detail enhancement
        ir_detail = ir_enhanced - cv2.GaussianBlur(ir_enhanced, (5, 5), 2.0)
        ir_detail_3ch = np.stack([ir_detail, ir_detail, ir_detail], axis=-1)
        fused = fused + ir_detail_3ch * weight_3ch * 0.15  # Reduced from 0.3 to 0.15
        
        # Removed aggressive edge enhancement to preserve structure
        # (Edge enhancement was causing low SSIM scores)
        
        # Final adjustments
        fused = np.clip(fused, 0, 255).astype(np.uint8)
        
        # Adaptive gamma correction
        fused_normalized = fused / 255.0
        mean_brightness = np.mean(fused_normalized)
        if mean_brightness < 0.45:
            gamma = 1.0 + (0.45 - mean_brightness) * 0.6
            fused_normalized = np.power(fused_normalized, 1.0/gamma)
            fused = (fused_normalized * 255.0).astype(np.uint8)
        
        # Final CLAHE in LAB space
        lab = cv2.cvtColor(fused, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        clahe_final = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        l = clahe_final.apply(l)
        fused = cv2.merge([l, a, b])
        fused = cv2.cvtColor(fused, cv2.COLOR_LAB2RGB)
        
        timing['fusion'] = time.time() - fusion_start
        timing['total'] = timing['rgb_extraction'] + timing['ir_extraction'] + timing['attention'] + timing['fusion']
        
        metadata = {
            'avg_ir_weight': float(np.mean(ir_weight)),
            'timing': timing
        }
        
        return fused, metadata
    
    def process(self, rgb_path: Path, ir_path: Path, output_path: Path) -> Dict:
        """Process image pair and generate fused output with timing."""
        timing = {}
        total_start = time.time()
        
        # Load images
        print("\n1. Loading images...")
        load_start = time.time()
        rgb, ir = self.load_image_pair(rgb_path, ir_path)
        timing['load'] = time.time() - load_start
        print(f"   Loaded in {timing['load']:.3f}s")
        print(f"   Image size: {rgb.shape[1]}x{rgb.shape[0]}")
        
        # Feature extraction and fusion
        print("\n2. Extracting features and fusing...")
        fused, metadata = self.fuse_images(rgb, ir)
        timing.update(metadata['timing'])
        
        # Save
        print("\n3. Saving result...")
        save_start = time.time()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(to_mono_u8(fused)).save(output_path, quality=95)
        timing['save'] = time.time() - save_start
        print(f"   Saved in {timing['save']:.3f}s")
        print(f"   Output: {output_path}")
        
        timing['total_overall'] = time.time() - total_start
        
        return timing


def main():
    parser = argparse.ArgumentParser(
        description='Fast Deep Feature Fusion (No Visualizations)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python deep_feature_fusion_fast.py --rgb rgb1.jpg --ir ir1.jpg
  python deep_feature_fusion_fast.py --rgb rgb1.jpg --ir ir1.jpg --model resnet101
  python deep_feature_fusion_fast.py --rgb rgb1.jpg --ir ir1.jpg --compile
        """
    )
    
    parser.add_argument('--rgb', type=str, required=True, help='Path to RGB image')
    parser.add_argument('--ir', type=str, required=True, help='Path to IR image')
    parser.add_argument('--output', type=str, default=None, help='Output path (default: outputs_fast/fused_<model>.jpg)')
    parser.add_argument('--model', type=str, default='resnet50',
                       choices=['resnet50', 'resnet101', 'vgg19'],
                       help='CNN model (default: resnet50)')
    parser.add_argument('--fusion_weight', type=float, default=0.6,
                       help='IR fusion weight 0-1 (default: 0.6)')
    parser.add_argument('--compile', action='store_true',
                       help='Use torch.compile for optimization (PyTorch 2.0+)')
    parser.add_argument('--no_gpu', action='store_true', help='Disable GPU usage')
    
    args = parser.parse_args()
    
    # Setup paths
    rgb_path = Path(args.rgb)
    ir_path = Path(args.ir)
    
    if args.output:
        output_path = Path(args.output)
    else:
        output_dir = Path('outputs_fast')
        rgb_name = rgb_path.stem
        output_path = output_dir / f'fused_{args.model}_{rgb_name}.jpg'
    
    # Initialize and process
    print("="*60)
    print("DEEP FEATURE FUSION - FAST VERSION")
    print("="*60)
    
    fusion = DeepFeatureFusionFast(
        model_name=args.model,
        fusion_weight=args.fusion_weight,
        use_gpu=not args.no_gpu,
        use_compile=args.compile
    )
    
    timing = fusion.process(rgb_path, ir_path, output_path)
    
    # Print timing summary
    print("\n" + "="*60)
    print("TIMING SUMMARY")
    print("="*60)
    print(f"Load images:      {timing['load']:.3f}s")
    print(f"RGB extraction:   {timing['rgb_extraction']:.3f}s")
    print(f"IR extraction:    {timing['ir_extraction']:.3f}s")
    print(f"Attention map:    {timing['attention']:.3f}s")
    print(f"Fusion process:   {timing['fusion']:.3f}s")
    print(f"Save result:      {timing['save']:.3f}s")
    print("-"*60)
    print(f"TOTAL TIME:       {timing['total_overall']:.3f}s")
    print("="*60)


if __name__ == '__main__':
    main()
