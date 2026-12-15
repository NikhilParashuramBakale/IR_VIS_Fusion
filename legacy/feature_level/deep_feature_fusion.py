"""
Deep Feature-Based RGB-IR Fusion for Object Detection

Uses deep neural networks (ResNet50) to extract high-level semantic features from both
RGB and IR images. Fuses at multiple scales using feature activation maps to guide fusion.

Key Features:
- ResNet50 feature extraction
- Multi-scale feature fusion
- Attention-based weighting
- Semantic-aware fusion

Usage:
    python deep_feature_fusion.py --rgb_dir path/to/rgb --ir_dir path/to/ir
    python deep_feature_fusion.py --rgb path/to/single_rgb.jpg --ir path/to/single_ir.jpg
"""

import argparse
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
from typing import Tuple, Dict, List
import json
from datetime import datetime

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torchvision import models, transforms
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("Warning: PyTorch not available. Using fallback feature extraction.")


class DeepFeatureFusion:
    def __init__(self, config: Dict = None, use_gpu: bool = True, model_name: str = 'resnet50'):
        """
        Initialize Deep Feature Fusion.
        
        Args:
            config: Dictionary with fusion parameters
            use_gpu: Use GPU if available
            model_name: CNN model ('resnet50', 'resnet101', 'vgg19', 'efficientnet')
        """
        self.config = config or {
            'feature_layers': ['layer2', 'layer3', 'layer4'],
            'feature_weights': [0.3, 0.4, 0.3],
            'activation_threshold': 0.5,
            'fusion_weight': 0.6,  # Reduced to preserve RGB colors
            'use_attention': True,
            'upsample_mode': 'bilinear',
            'preserve_color': True,  # NEW: Preserve RGB color information
            'ir_colormap': 'inferno'  # NEW: Colormap for IR visualization
        }
        
        self.model_name = model_name
        self.device = 'cuda' if (use_gpu and torch.cuda.is_available() and TORCH_AVAILABLE) else 'cpu'
        self.feature_extractor = None
        
        if TORCH_AVAILABLE:
            self._load_feature_extractor()
    
    def _load_feature_extractor(self):
        """Load pretrained CNN as feature extractor."""
        print(f"Loading {self.model_name.upper()} feature extractor on {self.device}...")
        
        # Load pretrained model
        if self.model_name == 'resnet50':
            model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
            print("  ✓ ResNet50 loaded (balanced quality/speed)")
        elif self.model_name == 'resnet101':
            model = models.resnet101(weights=models.ResNet101_Weights.DEFAULT)
            print("  ✓ ResNet101 loaded (best quality)")
        elif self.model_name == 'vgg19':
            model = models.vgg19(weights=models.VGG19_Weights.DEFAULT)
            print("  ✓ VGG19 loaded (rich features)")
        else:
            # Default to ResNet50
            model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
            print(f"  ⚠ Unknown model, using ResNet50")
        
        model.to(self.device)
        model.eval()
        
        # Extract intermediate layers (for ResNet architectures)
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
            # For VGG or others, store the full model
            self.feature_extractor = model
        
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
        """
        Extract deep features from image using ResNet50.
        
        Args:
            image: Input image (RGB or grayscale)
            is_rgb: If True, image is RGB; otherwise convert grayscale to RGB
            
        Returns:
            Dictionary of feature maps from different layers
        """
        if not TORCH_AVAILABLE or self.feature_extractor is None:
            return self._fallback_features(image, is_rgb)
        
        # Prepare input
        if not is_rgb:
            # Convert grayscale to RGB
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        
        # Transform and add batch dimension
        img_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        # Extract features from multiple layers
        features = {}
        x = img_tensor
        
        with torch.no_grad():
            # Initial layers
            x = self.feature_extractor['conv1'](x)
            x = self.feature_extractor['bn1'](x)
            x = self.feature_extractor['relu'](x)
            x = self.feature_extractor['maxpool'](x)
            
            # ResNet blocks
            x = self.feature_extractor['layer1'](x)
            
            for layer_name in self.config['feature_layers']:
                x = self.feature_extractor[layer_name](x)
                features[layer_name] = x.clone()
        
        return features
    
    def _fallback_features(self, image: np.ndarray, is_rgb: bool) -> Dict[str, np.ndarray]:
        """
        Fallback feature extraction using traditional methods.
        """
        if is_rgb:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
        
        h, w = gray.shape
        
        # Multi-scale Gaussian pyramids as proxy for deep features
        features = {}
        
        # Layer 2: 1/4 scale
        layer2 = cv2.resize(gray, (w // 4, h // 4))
        layer2 = cv2.GaussianBlur(layer2, (5, 5), 1.0)
        features['layer2'] = layer2
        
        # Layer 3: 1/8 scale
        layer3 = cv2.resize(gray, (w // 8, h // 8))
        layer3 = cv2.GaussianBlur(layer3, (5, 5), 1.5)
        features['layer3'] = layer3
        
        # Layer 4: 1/16 scale
        layer4 = cv2.resize(gray, (w // 16, h // 16))
        layer4 = cv2.GaussianBlur(layer4, (5, 5), 2.0)
        features['layer4'] = layer4
        
        return features
    
    def compute_activation_map(self, features: torch.Tensor) -> np.ndarray:
        """
        Compute spatial activation map from feature tensor.
        
        Args:
            features: Feature tensor (1, C, H, W)
            
        Returns:
            Activation map (H, W) normalized to [0, 1]
        """
        if isinstance(features, torch.Tensor):
            # Average across channels and remove batch dimension
            activation = torch.mean(features, dim=1).squeeze(0).cpu().numpy()
        else:
            # Already numpy array from fallback
            activation = features
        
        # Normalize to [0, 1]
        activation = (activation - activation.min()) / (activation.max() - activation.min() + 1e-8)
        
        return activation
    
    def create_attention_map(self, rgb_features: Dict, ir_features: Dict, 
                           target_size: Tuple[int, int]) -> np.ndarray:
        """
        Create attention-based fusion weight map from multi-scale features.
        
        Args:
            rgb_features: Features from RGB image
            ir_features: Features from IR image
            target_size: (height, width) for output map
            
        Returns:
            Attention map (H, W) for IR contribution
        """
        h, w = target_size
        attention_map = np.zeros((h, w), dtype=np.float32)
        
        # Process each feature layer
        for layer_name, weight in zip(self.config['feature_layers'], self.config['feature_weights']):
            # Get activation maps
            rgb_activation = self.compute_activation_map(rgb_features[layer_name])
            ir_activation = self.compute_activation_map(ir_features[layer_name])
            
            # Upsample to target size
            rgb_up = cv2.resize(rgb_activation, (w, h), interpolation=cv2.INTER_LINEAR)
            ir_up = cv2.resize(ir_activation, (w, h), interpolation=cv2.INTER_LINEAR)
            
            # Compute relative importance
            total_activation = rgb_up + ir_up + 1e-8
            ir_importance = ir_up / total_activation
            
            # Accumulate weighted attention
            attention_map += weight * ir_importance
        
        # Normalize
        attention_map = attention_map / sum(self.config['feature_weights'])
        
        # Apply smoothing
        attention_map = cv2.GaussianBlur(attention_map, (15, 15), 0)
        
        return attention_map
    
    def fuse_images(self, rgb: np.ndarray, ir: np.ndarray) -> Tuple[np.ndarray, Dict]:
        """
        Fuse RGB and IR images using deep features.
        
        Args:
            rgb: RGB image (H, W, 3)
            ir: IR image (H, W)
            
        Returns:
            Fused image and fusion metadata
        """
        h, w = rgb.shape[:2]
        
        # Extract deep features
        print("Extracting RGB features...")
        rgb_features = self.extract_deep_features(rgb, is_rgb=True)
        
        print("Extracting IR features...")
        ir_features = self.extract_deep_features(ir, is_rgb=False)
        
        # Create attention map
        print("Computing attention map...")
        if self.config['use_attention']:
            ir_weight = self.create_attention_map(rgb_features, ir_features, (h, w))
        else:
            # Uniform weight
            ir_weight = np.ones((h, w), dtype=np.float32) * 0.5
        
        # Apply fusion weight parameter (reduced to preserve colors)
        ir_weight = ir_weight * self.config['fusion_weight']
        ir_weight = np.clip(ir_weight, 0, 1)
        
        # Prepare images
        rgb_f = rgb.astype(np.float32)
        ir_f = ir.astype(np.float32)
        
        # Enhanced IR preprocessing with brightness normalization
        ir_uint8 = ir.astype(np.uint8)
        clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))
        ir_enhanced = clahe.apply(ir_uint8).astype(np.float32)
        
        # Normalize IR brightness to match RGB
        rgb_gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        rgb_brightness = np.mean(rgb_gray)
        ir_brightness = np.mean(ir_enhanced)
        if ir_brightness > 0:
            ir_enhanced = ir_enhanced * (rgb_brightness / ir_brightness) * 1.1
            ir_enhanced = np.clip(ir_enhanced, 0, 255)
        
        # Create colorful IR representation using inferno colormap
        if self.config['preserve_color']:
            # Normalize IR to 0-255 range
            ir_norm = ((ir_enhanced - ir_enhanced.min()) / (ir_enhanced.max() - ir_enhanced.min() + 1e-8) * 255).astype(np.uint8)
            
            # Apply colormap (inferno gives warm colors for hot regions)
            colormap = cv2.COLORMAP_INFERNO if self.config['ir_colormap'] == 'inferno' else cv2.COLORMAP_JET
            ir_colored = cv2.applyColorMap(ir_norm, colormap)
            ir_colored = cv2.cvtColor(ir_colored, cv2.COLOR_BGR2RGB).astype(np.float32)
            
            # Blend colorful IR with grayscale IR for natural look
            ir_gray_3ch = np.stack([ir_enhanced, ir_enhanced, ir_enhanced], axis=-1)
            ir_3ch = 0.4 * ir_colored + 0.6 * ir_gray_3ch  # More gray for natural look
        else:
            # Grayscale IR (old method)
            ir_3ch = np.stack([ir_enhanced, ir_enhanced, ir_enhanced], axis=-1)
        
        # Color-preserving fusion using YUV color space
        # Convert to YUV to separate luminance and chrominance
        rgb_yuv = cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2YUV).astype(np.float32)
        
        # Fuse only the luminance (Y) channel with IR
        weight_y = ir_weight
        ir_y = np.mean(ir_3ch, axis=2)  # Get luminance from IR
        
        # Weighted fusion of luminance
        fused_y = (1 - weight_y) * rgb_yuv[:, :, 0] + weight_y * ir_y
        
        # Keep original color channels (U, V) from RGB
        fused_yuv = rgb_yuv.copy()
        fused_yuv[:, :, 0] = fused_y
        
        # Convert back to RGB
        fused = cv2.cvtColor(np.clip(fused_yuv, 0, 255).astype(np.uint8), cv2.COLOR_YUV2RGB).astype(np.float32)
        
        # Add subtle IR color information in high-attention areas
        weight_3ch = np.stack([ir_weight, ir_weight, ir_weight], axis=-1)
        high_attention = (ir_weight > 0.5).astype(np.float32)
        high_attention_3ch = np.stack([high_attention, high_attention, high_attention], axis=-1)
        
        # Blend in colorful IR in high-attention regions
        color_blend = high_attention_3ch * 0.2  # Subtle color injection
        fused = fused * (1 - color_blend) + ir_3ch * color_blend
        
        # Brightness preservation
        rgb_mean = np.mean(rgb_f)
        fused_mean = np.mean(fused)
        if fused_mean > 0:
            brightness_factor = rgb_mean / fused_mean
            fused = fused * np.clip(brightness_factor, 0.95, 1.15)
        
        # Detail enhancement from IR
        ir_detail = ir_enhanced - cv2.GaussianBlur(ir_enhanced, (5, 5), 2.0)
        ir_detail_3ch = np.stack([ir_detail, ir_detail, ir_detail], axis=-1)
        fused = fused + ir_detail_3ch * weight_3ch * 0.3
        
        # Edge enhancement
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, 50, 150).astype(np.float32) / 255.0
        edges_3ch = np.stack([edges, edges, edges], axis=-1) * 25
        fused = fused + edges_3ch
        
        # Final adjustments
        fused = np.clip(fused, 0, 255).astype(np.uint8)
        
        # Adaptive gamma correction for visibility
        fused_normalized = fused / 255.0
        mean_brightness = np.mean(fused_normalized)
        if mean_brightness < 0.45:
            gamma = 1.0 + (0.45 - mean_brightness) * 0.6
            fused_normalized = np.power(fused_normalized, 1.0/gamma)
            fused = (fused_normalized * 255.0).astype(np.uint8)
        
        # Final CLAHE for local contrast in LAB space
        lab = cv2.cvtColor(fused, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        clahe_final = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        l = clahe_final.apply(l)
        fused = cv2.merge([l, a, b])
        fused = cv2.cvtColor(fused, cv2.COLOR_LAB2RGB)
        
        # Metadata
        metadata = {
            'feature_layers': self.config['feature_layers'],
            'avg_ir_weight': float(np.mean(ir_weight)),
            'max_ir_weight': float(np.max(ir_weight)),
            'min_ir_weight': float(np.min(ir_weight)),
            'use_attention': self.config['use_attention'],
            'config': self.config
        }
        
        return fused, metadata
    
    def save_attention_visualization(self, rgb: np.ndarray, attention_map: np.ndarray, 
                                    output_path: Path):
        """Save visualization of attention map."""
        # Convert attention to heatmap
        attention_uint8 = (attention_map * 255).astype(np.uint8)
        heatmap = cv2.applyColorMap(attention_uint8, cv2.COLORMAP_JET)
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        
        # Overlay on RGB
        overlay = cv2.addWeighted(rgb, 0.6, heatmap, 0.4, 0)
        
        Image.fromarray(overlay).save(output_path)


def process_batch(rgb_dir: Path, ir_dir: Path, output_dir: Path, config: Dict = None, model: str = 'resnet50'):
    """Process batch of RGB-IR image pairs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    fusion = DeepFeatureFusion(config, model_name=model)
    
    rgb_files = sorted(rgb_dir.glob('*.jpg')) + sorted(rgb_dir.glob('*.png'))
    ir_files = sorted(ir_dir.glob('*.jpg')) + sorted(ir_dir.glob('*.png'))
    
    # Match by filename
    rgb_dict = {f.stem: f for f in rgb_files}
    ir_dict = {f.stem: f for f in ir_files}
    
    common_names = set(rgb_dict.keys()) & set(ir_dict.keys())
    
    print(f"Found {len(common_names)} matching RGB-IR pairs")
    
    all_metadata = []
    
    for i, name in enumerate(sorted(common_names), 1):
        print(f"\nProcessing {i}/{len(common_names)}: {name}")
        
        rgb_path = rgb_dict[name]
        ir_path = ir_dict[name]
        
        try:
            rgb, ir = fusion.load_image_pair(rgb_path, ir_path)
            fused, metadata = fusion.fuse_images(rgb, ir)
            
            # Save fused image
            output_path = output_dir / f"{name}_fused.png"
            Image.fromarray(fused).save(output_path)
            
            metadata['filename'] = name
            metadata['timestamp'] = datetime.now().isoformat()
            all_metadata.append(metadata)
            
            print(f"Saved: {output_path.name}")
            
        except Exception as e:
            print(f"Error processing {name}: {e}")
            import traceback
            traceback.print_exc()
    
    # Save metadata
    metadata_path = output_dir / "fusion_metadata.json"
    with open(metadata_path, 'w') as f:
        json.dump(all_metadata, f, indent=2)
    
    print(f"\nBatch processing complete. {len(all_metadata)} images saved to {output_dir}")


def process_single(rgb_path: Path, ir_path: Path, output_dir: Path, config: Dict = None, model: str = 'resnet50'):
    """Process single RGB-IR image pair."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    fusion = DeepFeatureFusion(config, model_name=model)
    
    print(f"Processing: {rgb_path.name} + {ir_path.name}")
    
    rgb, ir = fusion.load_image_pair(rgb_path, ir_path)
    fused, metadata = fusion.fuse_images(rgb, ir)
    
    # Save fused image
    output_name = f"{rgb_path.stem}_fused.png"
    output_path = output_dir / output_name
    Image.fromarray(fused).save(output_path)
    
    print(f"Saved fused image to: {output_path}")
    print(f"Average IR weight: {metadata['avg_ir_weight']:.3f}")


def main():
    parser = argparse.ArgumentParser(description='Deep Feature-Based RGB-IR Fusion')
    parser.add_argument('--rgb', type=str, help='Path to single RGB image')
    parser.add_argument('--ir', type=str, help='Path to single IR image')
    parser.add_argument('--rgb_dir', type=str, help='Directory containing RGB images')
    parser.add_argument('--ir_dir', type=str, help='Directory containing IR images')
    parser.add_argument('--output_dir', type=str, default='outputs', help='Output directory')
    parser.add_argument('--fusion_weight', type=float, default=0.6, help='IR fusion weight (0-1)')
    parser.add_argument('--no_attention', action='store_true', help='Disable attention mechanism')
    parser.add_argument('--no_gpu', action='store_true', help='Disable GPU usage')
    parser.add_argument('--model', type=str, default='resnet50',
                       choices=['resnet50', 'resnet101', 'vgg19'],
                       help='CNN model (resnet50=balanced, resnet101=best quality, vgg19=rich features)')
    parser.add_argument('--colormap', type=str, default='inferno',
                       choices=['inferno', 'jet'],
                       help='Colormap for IR visualization')
    
    args = parser.parse_args()
    
    config = {
        'feature_layers': ['layer2', 'layer3', 'layer4'],
        'feature_weights': [0.3, 0.4, 0.3],
        'activation_threshold': 0.5,
        'fusion_weight': args.fusion_weight,
        'use_attention': not args.no_attention,
        'upsample_mode': 'bilinear',
        'preserve_color': True,
        'ir_colormap': args.colormap
    }
    
    output_dir = Path(args.output_dir)
    
    if args.rgb and args.ir:
        process_single(Path(args.rgb), Path(args.ir), output_dir, config, args.model)
    elif args.rgb_dir and args.ir_dir:
        process_batch(Path(args.rgb_dir), Path(args.ir_dir), output_dir, config, args.model)
    else:
        print("Error: Provide either --rgb and --ir for single image, or --rgb_dir and --ir_dir for batch processing")


if __name__ == '__main__':
    main()
