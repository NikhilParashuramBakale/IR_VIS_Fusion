"""
Edge Feature-Based RGB-IR Fusion for Object Detection

This approach extracts edge features from both RGB and IR images using multiple edge detectors
(Sobel, Canny, Laplacian) and fuses them to enhance object boundaries for better detection.

Key Features:
- Multi-scale edge extraction
- Adaptive edge weight computation
- Color preservation with edge enhancement
- Batch processing support

Usage:
    python edge_feature_fusion.py --rgb_dir path/to/rgb --ir_dir path/to/ir
    python edge_feature_fusion.py --rgb path/to/single_rgb.jpg --ir path/to/single_ir.jpg
"""

import argparse
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
from typing import Tuple, Dict
import json
from datetime import datetime


def to_mono_u8(image: np.ndarray) -> np.ndarray:
    """Convert fused output to single-channel monochrome uint8."""
    if image.ndim == 2:
        return image.astype(np.uint8)
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.uint8)


class EdgeFeatureFusion:
    def __init__(self, config: Dict = None):
        """
        Initialize Edge Feature Fusion.
        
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
    
    def extract_edge_features(self, image: np.ndarray, is_color: bool = False) -> Dict[str, np.ndarray]:
        """
        Extract multiple edge features from image.
        
        Args:
            image: Input image (grayscale or RGB)
            is_color: If True, convert RGB to grayscale first
            
        Returns:
            Dictionary containing different edge maps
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
        
        return {
            'sobel': sobel_magnitude,
            'canny': canny,
            'laplacian': laplacian,
            'combined': combined
        }
    
    def compute_fusion_weights(self, rgb_edges: Dict, ir_edges: Dict) -> np.ndarray:
        """
        Compute adaptive fusion weights based on edge strength.
        
        Args:
            rgb_edges: Edge features from RGB image
            ir_edges: Edge features from IR image
            
        Returns:
            Weight map (H, W) where higher values favor IR
        """
        rgb_edge = rgb_edges['combined']
        ir_edge = ir_edges['combined']
        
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
    
    def fuse_images(self, rgb: np.ndarray, ir: np.ndarray) -> Tuple[np.ndarray, Dict]:
        """
        Fuse RGB and IR images using edge features.
        
        Args:
            rgb: RGB image (H, W, 3)
            ir: IR image (H, W)
            
        Returns:
            Fused image and fusion metadata
        """
        # Extract edge features
        rgb_edges = self.extract_edge_features(rgb, is_color=True)
        ir_edges = self.extract_edge_features(ir, is_color=False)
        
        # Compute fusion weights
        ir_weight = self.compute_fusion_weights(rgb_edges, ir_edges)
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
        edge_detail = (rgb_edges['combined'] + ir_edges['combined']) * 0.5
        edge_detail_3ch = np.stack([edge_detail, edge_detail, edge_detail], axis=-1) * 50
        fused = fused + edge_detail_3ch
        
        # Clip and convert to uint8
        fused = np.clip(fused, 0, 255).astype(np.uint8)
        
        # Metadata
        metadata = {
            'rgb_edge_strength': float(np.mean(rgb_edges['combined'])),
            'ir_edge_strength': float(np.mean(ir_edges['combined'])),
            'avg_ir_weight': float(np.mean(ir_weight)),
            'config': self.config
        }
        
        return fused, metadata
    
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
    
    def save_edge_visualizations(self, rgb: np.ndarray, ir: np.ndarray, 
                                 rgb_edges: Dict, ir_edges: Dict, 
                                 output_dir: Path, base_name: str):
        """
        Save edge visualization images.
        
        Args:
            rgb: Original RGB image
            ir: Original IR image
            rgb_edges: Edge features from RGB
            ir_edges: Edge features from IR
            output_dir: Directory to save visualizations
            base_name: Base filename for outputs
        """
        vis_dir = output_dir / 'edge_visualizations'
        vis_dir.mkdir(exist_ok=True)
        
        # Convert edge maps to uint8
        rgb_edge_img = (rgb_edges['combined'] * 255).astype(np.uint8)
        ir_edge_img = (ir_edges['combined'] * 255).astype(np.uint8)
        
        # Save individual edge maps
        Image.fromarray(rgb_edge_img).save(vis_dir / f"{base_name}_rgb_edges.png")
        Image.fromarray(ir_edge_img).save(vis_dir / f"{base_name}_ir_edges.png")
        
        # Create colorized edge maps
        rgb_edge_color = cv2.applyColorMap(rgb_edge_img, cv2.COLORMAP_JET)
        rgb_edge_color = cv2.cvtColor(rgb_edge_color, cv2.COLOR_BGR2RGB)
        
        ir_edge_color = cv2.applyColorMap(ir_edge_img, cv2.COLORMAP_HOT)
        ir_edge_color = cv2.cvtColor(ir_edge_color, cv2.COLOR_BGR2RGB)
        
        # Save colorized edges
        Image.fromarray(rgb_edge_color).save(vis_dir / f"{base_name}_rgb_edges_color.png")
        Image.fromarray(ir_edge_color).save(vis_dir / f"{base_name}_ir_edges_color.png")
        
        # Create comparison grid (2x3: originals and edges)
        ir_rgb = cv2.cvtColor(ir, cv2.COLOR_GRAY2RGB)
        
        # Add labels
        def add_label(img, text):
            labeled = img.copy()
            cv2.putText(labeled, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                       1, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(labeled, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                       1, (0, 0, 0), 1, cv2.LINE_AA)
            return labeled
        
        rgb_labeled = add_label(rgb, 'RGB Original')
        ir_labeled = add_label(ir_rgb, 'IR Original')
        rgb_edge_labeled = add_label(rgb_edge_color, 'RGB Edges')
        ir_edge_labeled = add_label(ir_edge_color, 'IR Edges')
        
        # Combined edge map
        combined_edge = ((rgb_edges['combined'] + ir_edges['combined']) * 0.5 * 255).astype(np.uint8)
        combined_color = cv2.applyColorMap(combined_edge, cv2.COLORMAP_VIRIDIS)
        combined_color = cv2.cvtColor(combined_color, cv2.COLOR_BGR2RGB)
        combined_labeled = add_label(combined_color, 'Combined Edges')
        
        # Edge overlay on RGB
        edge_overlay = cv2.addWeighted(rgb, 0.6, rgb_edge_color, 0.4, 0)
        overlay_labeled = add_label(edge_overlay, 'RGB + Edges Overlay')
        
        # Create grid
        row1 = np.hstack([rgb_labeled, ir_labeled])
        row2 = np.hstack([rgb_edge_labeled, ir_edge_labeled])
        row3 = np.hstack([combined_labeled, overlay_labeled])
        grid = np.vstack([row1, row2, row3])
        
        Image.fromarray(grid).save(vis_dir / f"{base_name}_edge_comparison.png")
        
        print(f"  Edge visualizations saved to: {vis_dir.name}/")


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
    
    fusion = EdgeFeatureFusion(config)
    
    rgb_files = sorted(rgb_dir.glob('*.jpg')) + sorted(rgb_dir.glob('*.png'))
    ir_files = sorted(ir_dir.glob('*.jpg')) + sorted(ir_dir.glob('*.png'))
    
    # Match by filename
    rgb_dict = {f.stem: f for f in rgb_files}
    ir_dict = {f.stem: f for f in ir_files}
    
    common_names = set(rgb_dict.keys()) & set(ir_dict.keys())
    
    print(f"Found {len(common_names)} matching RGB-IR pairs")
    
    all_metadata = []
    
    for i, name in enumerate(sorted(common_names), 1):
        print(f"Processing {i}/{len(common_names)}: {name}")
        
        rgb_path = rgb_dict[name]
        ir_path = ir_dict[name]
        
        try:
            rgb, ir = fusion.load_image_pair(rgb_path, ir_path)
            
            # Extract edges for visualization
            rgb_edges = fusion.extract_edge_features(rgb, is_color=True)
            ir_edges = fusion.extract_edge_features(ir, is_color=False)
            
            fused, metadata = fusion.fuse_images(rgb, ir)
            
            # Save fused image
            output_path = output_dir / f"{name}_fused.png"
            Image.fromarray(to_mono_u8(fused)).save(output_path)
            
            # Save edge visualizations
            fusion.save_edge_visualizations(rgb, ir, rgb_edges, ir_edges, output_dir, name)
            
            metadata['filename'] = name
            metadata['timestamp'] = datetime.now().isoformat()
            all_metadata.append(metadata)
            
        except Exception as e:
            print(f"Error processing {name}: {e}")
    
    # Save metadata
    metadata_path = output_dir / "fusion_metadata.json"
    with open(metadata_path, 'w') as f:
        json.dump(all_metadata, f, indent=2)
    
    print(f"\nBatch processing complete. {len(all_metadata)} images saved to {output_dir}")


def process_single(rgb_path: Path, ir_path: Path, output_dir: Path, config: Dict = None):
    """Process single RGB-IR image pair."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    fusion = EdgeFeatureFusion(config)
    
    print(f"Processing: {rgb_path.name} + {ir_path.name}")
    
    rgb, ir = fusion.load_image_pair(rgb_path, ir_path)
    
    # Extract edges for visualization
    rgb_edges = fusion.extract_edge_features(rgb, is_color=True)
    ir_edges = fusion.extract_edge_features(ir, is_color=False)
    
    fused, metadata = fusion.fuse_images(rgb, ir)
    
    # Save fused image
    output_name = f"{rgb_path.stem}_fused.png"
    output_path = output_dir / output_name
    Image.fromarray(to_mono_u8(fused)).save(output_path)
    
    # Save edge visualizations
    fusion.save_edge_visualizations(rgb, ir, rgb_edges, ir_edges, output_dir, rgb_path.stem)
    
    print(f"Saved fused image to: {output_path}")
    print(f"Fusion stats: RGB edge strength={metadata['rgb_edge_strength']:.3f}, "
          f"IR edge strength={metadata['ir_edge_strength']:.3f}")


def main():
    parser = argparse.ArgumentParser(description='Edge Feature-Based RGB-IR Fusion')
    parser.add_argument('--rgb', type=str, help='Path to single RGB image')
    parser.add_argument('--ir', type=str, help='Path to single IR image')
    parser.add_argument('--rgb_dir', type=str, help='Directory containing RGB images')
    parser.add_argument('--ir_dir', type=str, help='Directory containing IR images')
    parser.add_argument('--output_dir', type=str, default='outputs', help='Output directory')
    parser.add_argument('--edge_weight', type=float, default=0.7, help='Edge fusion weight (0-1)')
    parser.add_argument('--color_preserve', type=float, default=0.6, help='Color preservation factor (0-1)')
    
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
    
    if args.rgb and args.ir:
        # Single image processing
        process_single(Path(args.rgb), Path(args.ir), output_dir, config)
    elif args.rgb_dir and args.ir_dir:
        # Batch processing
        process_batch(Path(args.rgb_dir), Path(args.ir_dir), output_dir, config)
    else:
        print("Error: Provide either --rgb and --ir for single image, or --rgb_dir and --ir_dir for batch processing")
        return


if __name__ == '__main__':
    main()
