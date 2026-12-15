"""
Edge Feature-Based RGB-IR Fusion (Fast Version - No Visualizations)

This is a streamlined version that produces only the fused image without 
edge visualizations, optimized for speed and efficiency.

Usage:
    python edge_feature_fusion_fast.py --rgb_dir path/to/rgb --ir_dir path/to/ir
    python edge_feature_fusion_fast.py --rgb path/to/single_rgb.jpg --ir path/to/single_ir.jpg
"""

import argparse
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
from typing import Tuple, Dict
import json
from datetime import datetime
import time


def to_mono_u8(image: np.ndarray) -> np.ndarray:
    """Convert fused output to single-channel monochrome uint8."""
    if image.ndim == 2:
        return image.astype(np.uint8)
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.uint8)


class EdgeFeatureFusionFast:
    def __init__(self, config: Dict = None):
        """
        Initialize Edge Feature Fusion (Fast Version).
        
        Args:
            config: Dictionary with fusion parameters
        """
        self.config = config or {
            'sobel_ksize': 3,
            'canny_low': 50,
            'canny_high': 150,
            'gaussian_blur': 5,
            'edge_weight': 0.7,
            'color_preserve': 0.6,
            'contrast_enhance': True
        }
    
    def load_image_pair(self, rgb_path: Path, ir_path: Path) -> Tuple[np.ndarray, np.ndarray]:
        """Load and preprocess RGB and IR image pair."""
        if not rgb_path.exists():
            raise FileNotFoundError(f"RGB image not found: {rgb_path}")
        if not ir_path.exists():
            raise FileNotFoundError(f"IR image not found: {ir_path}")
        
        rgb = np.array(Image.open(rgb_path).convert('RGB'))
        ir = np.array(Image.open(ir_path).convert('L'))
        
        # Resize to match dimensions
        if rgb.shape[:2] != ir.shape[:2]:
            h, w = min(rgb.shape[0], ir.shape[0]), min(rgb.shape[1], ir.shape[1])
            rgb = cv2.resize(rgb, (w, h))
            ir = cv2.resize(ir, (w, h))
        
        return rgb, ir
    
    def extract_edge_features(self, image: np.ndarray, is_color: bool = False) -> np.ndarray:
        """
        Extract combined edge features from image.
        
        Args:
            image: Input image (grayscale or RGB)
            is_color: If True, convert RGB to grayscale first
            
        Returns:
            Combined edge map
        """
        if is_color and len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
        
        # Apply Gaussian blur to reduce noise
        if self.config['gaussian_blur'] > 0:
            gray = cv2.GaussianBlur(gray, (self.config['gaussian_blur'], self.config['gaussian_blur']), 0)
        
        # Sobel edge detection (X and Y gradients)
        ksize = self.config['sobel_ksize']
        sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=ksize)
        sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=ksize)
        sobel_magnitude = np.sqrt(sobel_x**2 + sobel_y**2)
        sobel_magnitude = self._normalize(sobel_magnitude)
        
        # Canny edge detection
        canny = cv2.Canny(gray, self.config['canny_low'], self.config['canny_high'])
        canny = canny.astype(np.float32) / 255.0
        
        # Laplacian edge detection
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        laplacian = self._normalize(np.abs(laplacian))
        
        # Combined edge map (weighted average)
        combined = (0.4 * sobel_magnitude + 0.3 * canny + 0.3 * laplacian)
        combined = self._normalize(combined)
        
        return combined
    
    def compute_fusion_weights(self, rgb_edge: np.ndarray, ir_edge: np.ndarray) -> np.ndarray:
        """
        Compute adaptive fusion weights based on edge strength.
        
        Args:
            rgb_edge: Edge features from RGB image
            ir_edge: Edge features from IR image
            
        Returns:
            Weight map (H, W) where higher values favor IR
        """
        # Compute local edge strength
        rgb_strength = cv2.GaussianBlur(rgb_edge, (7, 7), 0)
        ir_strength = cv2.GaussianBlur(ir_edge, (7, 7), 0)
        
        # Adaptive weight: favor the modality with stronger edges
        total_strength = rgb_strength + ir_strength + 1e-6
        ir_weight = ir_strength / total_strength
        
        # Apply edge weight parameter
        ir_weight = ir_weight * self.config['edge_weight']
        ir_weight = np.clip(ir_weight, 0, 1)
        
        return ir_weight
    
    def fuse_images(self, rgb: np.ndarray, ir: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        Fuse RGB and IR images using edge features.
        
        Args:
            rgb: RGB image (H, W, 3)
            ir: IR image (H, W)
            
        Returns:
            Fused image and processing time
        """
        start_time = time.time()
        
        # Extract edge features
        rgb_edge = self.extract_edge_features(rgb, is_color=True)
        ir_edge = self.extract_edge_features(ir, is_color=False)
        
        # Compute fusion weights
        ir_weight = self.compute_fusion_weights(rgb_edge, ir_edge)
        rgb_weight = 1.0 - ir_weight
        
        # Convert to float for processing
        rgb_f = rgb.astype(np.float32)
        ir_3ch = np.stack([ir, ir, ir], axis=-1).astype(np.float32)
        
        # Apply contrast enhancement to IR if enabled
        if self.config['contrast_enhance']:
            ir_3ch = self._enhance_contrast(ir_3ch)
        
        # Weight-based fusion
        weight_3ch = np.stack([ir_weight, ir_weight, ir_weight], axis=-1)
        fused = rgb_weight[..., None] * rgb_f + weight_3ch * ir_3ch
        
        # Color preservation: blend with original RGB
        color_preserve = self.config['color_preserve']
        fused = color_preserve * rgb_f + (1 - color_preserve) * fused
        
        # Edge enhancement: add edge details
        edge_detail = (rgb_edge + ir_edge) * 0.5
        edge_detail_3ch = np.stack([edge_detail, edge_detail, edge_detail], axis=-1) * 50
        fused = fused + edge_detail_3ch
        
        # Clip and convert to uint8
        fused = np.clip(fused, 0, 255).astype(np.uint8)
        
        processing_time = time.time() - start_time
        
        return fused, processing_time
    
    def _normalize(self, arr: np.ndarray) -> np.ndarray:
        """Normalize array to [0, 1] range."""
        min_val = arr.min()
        max_val = arr.max()
        if max_val - min_val < 1e-6:
            return np.zeros_like(arr)
        return (arr - min_val) / (max_val - min_val)
    
    def _enhance_contrast(self, image: np.ndarray) -> np.ndarray:
        """Apply CLAHE contrast enhancement."""
        result = np.zeros_like(image)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        for i in range(3):
            result[..., i] = clahe.apply(image[..., i].astype(np.uint8))
        return result.astype(np.float32)


def process_batch(rgb_dir: Path, ir_dir: Path, output_dir: Path, config: Dict = None):
    """
    Process batch of RGB-IR image pairs.
    
    Args:
        rgb_dir: Directory containing RGB images
        ir_dir: Directory containing IR images
        output_dir: Directory to save fused images
        config: Fusion configuration
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    fusion = EdgeFeatureFusionFast(config)
    
    rgb_files = sorted(rgb_dir.glob('*.jpg')) + sorted(rgb_dir.glob('*.png'))
    ir_files = sorted(ir_dir.glob('*.jpg')) + sorted(ir_dir.glob('*.png'))
    
    # Match by filename
    rgb_dict = {f.stem: f for f in rgb_files}
    ir_dict = {f.stem: f for f in ir_files}
    
    common_names = set(rgb_dict.keys()) & set(ir_dict.keys())
    
    print(f"Found {len(common_names)} matching RGB-IR pairs")
    print(f"Output directory: {output_dir}\n")
    
    all_timings = []
    total_start = time.time()
    
    for i, name in enumerate(sorted(common_names), 1):
        rgb_path = rgb_dict[name]
        ir_path = ir_dict[name]
        
        try:
            print(f"[{i}/{len(common_names)}] Processing: {name}...", end=' ')
            
            rgb, ir = fusion.load_image_pair(rgb_path, ir_path)
            fused, proc_time = fusion.fuse_images(rgb, ir)
            
            # Save fused image
            output_path = output_dir / f"{name}_fused.png"
            Image.fromarray(to_mono_u8(fused)).save(output_path)
            
            print(f"Done! (Time: {proc_time:.3f}s)")
            
            all_timings.append({
                'filename': name,
                'processing_time_seconds': proc_time,
                'timestamp': datetime.now().isoformat()
            })
            
        except Exception as e:
            print(f"Error: {e}")
    
    total_time = time.time() - total_start
    
    # Save timing statistics
    timing_stats = {
        'total_images': len(all_timings),
        'total_time_seconds': total_time,
        'average_time_per_image': total_time / len(all_timings) if all_timings else 0,
        'images': all_timings
    }
    
    timing_path = output_dir / "timing_stats.json"
    with open(timing_path, 'w') as f:
        json.dump(timing_stats, f, indent=2)
    
    print(f"\n{'='*60}")
    print(f"Batch processing complete!")
    print(f"{'='*60}")
    print(f"Images processed: {len(all_timings)}")
    print(f"Total time: {total_time:.2f}s")
    print(f"Average time per image: {total_time/len(all_timings):.3f}s" if all_timings else "N/A")
    print(f"Output saved to: {output_dir}")
    print(f"Timing statistics saved to: {timing_path.name}")


def process_single(rgb_path: Path, ir_path: Path, output_dir: Path, config: Dict = None):
    """Process single RGB-IR image pair."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    fusion = EdgeFeatureFusionFast(config)
    
    print(f"Processing: {rgb_path.name} + {ir_path.name}")
    print(f"Output directory: {output_dir}\n")
    
    total_start = time.time()
    
    # Load images
    print("Loading images...", end=' ')
    load_start = time.time()
    rgb, ir = fusion.load_image_pair(rgb_path, ir_path)
    load_time = time.time() - load_start
    print(f"Done! ({load_time:.3f}s)")
    
    # Fuse images
    print("Fusing images...", end=' ')
    fused, proc_time = fusion.fuse_images(rgb, ir)
    print(f"Done! ({proc_time:.3f}s)")
    
    # Save fused image
    print("Saving output...", end=' ')
    save_start = time.time()
    output_name = f"{rgb_path.stem}_fused.png"
    output_path = output_dir / output_name
    Image.fromarray(to_mono_u8(fused)).save(output_path)
    save_time = time.time() - save_start
    print(f"Done! ({save_time:.3f}s)")
    
    total_time = time.time() - total_start
    
    # Save timing info
    timing_info = {
        'filename': rgb_path.stem,
        'load_time_seconds': load_time,
        'fusion_time_seconds': proc_time,
        'save_time_seconds': save_time,
        'total_time_seconds': total_time,
        'timestamp': datetime.now().isoformat()
    }
    
    timing_path = output_dir / f"{rgb_path.stem}_timing.json"
    with open(timing_path, 'w') as f:
        json.dump(timing_info, f, indent=2)
    
    print(f"\n{'='*60}")
    print(f"Processing complete!")
    print(f"{'='*60}")
    print(f"Load time: {load_time:.3f}s")
    print(f"Fusion time: {proc_time:.3f}s")
    print(f"Save time: {save_time:.3f}s")
    print(f"Total time: {total_time:.3f}s")
    print(f"\nFused image saved to: {output_path}")
    print(f"Timing info saved to: {timing_path}")


def main():
    parser = argparse.ArgumentParser(
        description='Edge Feature-Based RGB-IR Fusion (Fast - No Visualizations)')
    parser.add_argument('--rgb', type=str, help='Path to single RGB image')
    parser.add_argument('--ir', type=str, help='Path to single IR image')
    parser.add_argument('--rgb_dir', type=str, help='Directory containing RGB images')
    parser.add_argument('--ir_dir', type=str, help='Directory containing IR images')
    parser.add_argument('--output_dir', type=str, default='outputs_fast', 
                       help='Output directory (default: outputs_fast)')
    parser.add_argument('--edge_weight', type=float, default=0.7, 
                       help='Edge fusion weight (0-1, default: 0.7)')
    parser.add_argument('--color_preserve', type=float, default=0.6, 
                       help='Color preservation factor (0-1, default: 0.6)')
    
    args = parser.parse_args()
    
    config = {
        'sobel_ksize': 3,
        'canny_low': 50,
        'canny_high': 150,
        'gaussian_blur': 5,
        'edge_weight': args.edge_weight,
        'color_preserve': args.color_preserve,
        'contrast_enhance': True
    }
    
    output_dir = Path(args.output_dir)
    
    print("="*60)
    print("Edge Feature-Based RGB-IR Fusion (Fast Version)")
    print("="*60)
    print(f"Configuration:")
    print(f"  Edge weight: {config['edge_weight']}")
    print(f"  Color preservation: {config['color_preserve']}")
    print(f"  Contrast enhancement: {config['contrast_enhance']}")
    print("="*60 + "\n")
    
    if args.rgb and args.ir:
        # Single image processing
        process_single(Path(args.rgb), Path(args.ir), output_dir, config)
    elif args.rgb_dir and args.ir_dir:
        # Batch processing
        process_batch(Path(args.rgb_dir), Path(args.ir_dir), output_dir, config)
    else:
        print("Error: Provide either --rgb and --ir for single image, or --rgb_dir and --ir_dir for batch processing")
        parser.print_help()
        return


if __name__ == '__main__':
    main()
