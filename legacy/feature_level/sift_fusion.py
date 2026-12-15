"""
SIFT Feature-Based RGB-IR Fusion for Object Detection

Uses SIFT (Scale-Invariant Feature Transform) keypoints and descriptors to identify
salient regions and guide fusion. Emphasizes areas with rich texture and structural
information from both modalities.

Key Features:
- SIFT keypoint detection and matching
- Feature density-based fusion weights
- Multi-scale feature extraction
- Salient region enhancement

Usage:
    python sift_feature_fusion.py --rgb_dir path/to/rgb --ir_dir path/to/ir
    python sift_feature_fusion.py --rgb path/to/single_rgb.jpg --ir path/to/single_ir.jpg
"""

import argparse
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
from typing import Tuple, Dict, List
import json
from datetime import datetime


class SIFTFeatureFusion:
    def __init__(self, config: Dict = None, detector_type: str = 'sift'):
        """
        Initialize Feature Fusion with multiple detector options.
        
        Args:
            config: Dictionary with fusion parameters
            detector_type: Feature detector ('sift', 'orb', 'akaze', 'brisk', 'auto')
        """
        self.config = config or {
            'nfeatures': 1000,  # Increased for better coverage
            'nOctaveLayers': 4,  # More scale levels
            'contrastThreshold': 0.03,  # Lower for more features
            'edgeThreshold': 10,
            'sigma': 1.6,
            'feature_weight': 0.7,
            'gaussian_sigma': 25,
            'min_keypoints': 20,
            'use_gms_matching': True,  # Graph-based Motion Statistics
            'use_ransac': True,  # RANSAC filtering
            'multi_scale': True,  # Multi-scale fusion
            'detail_enhance': True  # Detail enhancement
        }
        
        self.detector_type = detector_type
        self.detector = self._create_detector(detector_type)
        print(f"Initialized with {detector_type.upper()} detector")
    
    def _create_detector(self, detector_type: str):
        """Create feature detector based on type."""
        if detector_type == 'sift':
            return cv2.SIFT_create(
                nfeatures=self.config['nfeatures'],
                nOctaveLayers=self.config['nOctaveLayers'],
                contrastThreshold=self.config['contrastThreshold'],
                edgeThreshold=self.config['edgeThreshold'],
                sigma=self.config['sigma']
            )
        elif detector_type == 'orb':
            # ORB - Fast and efficient, rotation invariant
            return cv2.ORB_create(
                nfeatures=self.config['nfeatures'],
                scaleFactor=1.2,
                nlevels=8,
                edgeThreshold=31,
                firstLevel=0,
                WTA_K=2,
                scoreType=cv2.ORB_HARRIS_SCORE,
                patchSize=31
            )
        elif detector_type == 'akaze':
            # AKAZE - Good for structured scenes
            return cv2.AKAZE_create(
                descriptor_type=cv2.AKAZE_DESCRIPTOR_MLDB,
                descriptor_size=0,
                descriptor_channels=3,
                threshold=0.0005,  # Lower for more features
                nOctaves=4,
                nOctaveLayers=4
            )
        elif detector_type == 'brisk':
            # BRISK - Very fast, good for real-time
            return cv2.BRISK_create(
                thresh=20,
                octaves=4,
                patternScale=1.0
            )
        elif detector_type == 'auto':
            # Try SIFT first, fallback to ORB
            try:
                return cv2.SIFT_create(nfeatures=self.config['nfeatures'])
            except:
                print("  SIFT not available, using ORB")
                return cv2.ORB_create(nfeatures=self.config['nfeatures'])
        else:
            print(f"  Unknown detector '{detector_type}', defaulting to SIFT")
            return cv2.SIFT_create(nfeatures=self.config['nfeatures'])
    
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
    
    def detect_sift_features(self, image: np.ndarray, is_color: bool = False) -> Tuple[List, np.ndarray]:
        """
        Detect feature keypoints and compute descriptors with preprocessing.
        
        Args:
            image: Input image (RGB or grayscale)
            is_color: If True, convert RGB to grayscale first
            
        Returns:
            Keypoints and descriptors
        """
        if is_color and len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
        
        # Adaptive histogram equalization for better feature detection
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        gray_enhanced = clahe.apply(gray)
        
        # Detect keypoints and compute descriptors
        keypoints, descriptors = self.detector.detectAndCompute(gray_enhanced, None)
        
        # If too few features, try with original image
        if keypoints is None or len(keypoints) < self.config['min_keypoints']:
            keypoints, descriptors = self.detector.detectAndCompute(gray, None)
        
        return keypoints, descriptors
    
    def create_feature_density_map(self, keypoints: List, image_shape: Tuple[int, int]) -> np.ndarray:
        """
        Create feature density map from SIFT keypoints.
        
        Args:
            keypoints: List of SIFT keypoints
            image_shape: (height, width) of the image
            
        Returns:
            Feature density map (H, W) normalized to [0, 1]
        """
        h, w = image_shape
        density_map = np.zeros((h, w), dtype=np.float32)
        
        if len(keypoints) == 0:
            return density_map
        
        # Create density map based on keypoint locations and responses
        for kp in keypoints:
            x, y = int(kp.pt[0]), int(kp.pt[1])
            response = kp.response
            size = int(kp.size)
            
            # Create Gaussian kernel around keypoint
            y1 = max(0, y - size)
            y2 = min(h, y + size)
            x1 = max(0, x - size)
            x2 = min(w, x + size)
            
            # Add weighted contribution
            for yi in range(y1, y2):
                for xi in range(x1, x2):
                    dist = np.sqrt((xi - x)**2 + (yi - y)**2)
                    if dist < size:
                        weight = response * np.exp(-dist**2 / (2 * (size/3)**2))
                        density_map[yi, xi] += weight
        
        # Normalize
        if density_map.max() > 0:
            density_map = density_map / density_map.max()
        
        # Smooth the density map
        density_map = cv2.GaussianBlur(density_map, (0, 0), self.config['gaussian_sigma'])
        
        # Re-normalize after blur
        if density_map.max() > 0:
            density_map = density_map / density_map.max()
        
        return density_map
    
    def match_features(self, desc1: np.ndarray, desc2: np.ndarray, 
                      kp1: List, kp2: List, img_shape: Tuple,
                      ratio_thresh: float = 0.75) -> List:
        """
        Match features with advanced filtering (Lowe's ratio + RANSAC).
        
        Args:
            desc1: Descriptors from image 1
            desc2: Descriptors from image 2
            kp1: Keypoints from image 1
            kp2: Keypoints from image 2
            img_shape: Image shape for GMS matching
            ratio_thresh: Ratio threshold for Lowe's test
            
        Returns:
            List of good matches
        """
        if desc1 is None or desc2 is None or len(desc1) == 0 or len(desc2) == 0:
            return []
        
        # Choose matcher based on descriptor type
        if self.detector_type in ['orb', 'brisk', 'akaze']:
            # Binary descriptors - use Hamming distance
            matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        else:
            # Float descriptors (SIFT) - use FLANN
            FLANN_INDEX_KDTREE = 1
            index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
            search_params = dict(checks=50)
            matcher = cv2.FlannBasedMatcher(index_params, search_params)
        
        # KNN matching
        matches = matcher.knnMatch(desc1, desc2, k=2)
        
        # Apply Lowe's ratio test
        good_matches = []
        for match_pair in matches:
            if len(match_pair) == 2:
                m, n = match_pair
                if m.distance < ratio_thresh * n.distance:
                    good_matches.append(m)
        
        # RANSAC filtering if enabled and enough matches
        if self.config['use_ransac'] and len(good_matches) >= 10:
            src_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
            dst_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
            
            # Find homography with RANSAC
            _, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
            
            if mask is not None:
                good_matches = [m for m, inlier in zip(good_matches, mask.ravel()) if inlier]
        
        return good_matches
    
    def compute_fusion_weights(self, rgb_density: np.ndarray, ir_density: np.ndarray,
                              rgb: np.ndarray, ir: np.ndarray) -> np.ndarray:
        """
        Compute adaptive fusion weights with multi-scale analysis.
        
        Args:
            rgb_density: Feature density map from RGB image
            ir_density: Feature density map from IR image
            rgb: Original RGB image
            ir: Original IR image
            
        Returns:
            Weight map (H, W) for IR contribution
        """
        # Combine density maps
        total_density = rgb_density + ir_density + 1e-6
        
        # IR weight proportional to its feature density
        ir_weight = ir_density / total_density
        
        # Multi-scale analysis for better weights
        if self.config['multi_scale']:
            # Compute gradient magnitude for both images
            rgb_gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) if len(rgb.shape) == 3 else rgb
            
            grad_rgb_x = cv2.Sobel(rgb_gray, cv2.CV_64F, 1, 0, ksize=3)
            grad_rgb_y = cv2.Sobel(rgb_gray, cv2.CV_64F, 0, 1, ksize=3)
            grad_rgb = np.sqrt(grad_rgb_x**2 + grad_rgb_y**2)
            
            grad_ir_x = cv2.Sobel(ir, cv2.CV_64F, 1, 0, ksize=3)
            grad_ir_y = cv2.Sobel(ir, cv2.CV_64F, 0, 1, ksize=3)
            grad_ir = np.sqrt(grad_ir_x**2 + grad_ir_y**2)
            
            # Normalize gradients
            grad_rgb = grad_rgb / (grad_rgb.max() + 1e-6)
            grad_ir = grad_ir / (grad_ir.max() + 1e-6)
            
            # Combine with gradient information
            grad_weight = grad_ir / (grad_rgb + grad_ir + 1e-6)
            ir_weight = 0.6 * ir_weight + 0.4 * grad_weight
        
        # Apply feature weight parameter
        ir_weight = ir_weight * self.config['feature_weight']
        
        # Adaptive clipping based on density
        high_density = (rgb_density + ir_density) > 0.5
        ir_weight[high_density] = np.clip(ir_weight[high_density], 0.3, 0.7)
        ir_weight[~high_density] = np.clip(ir_weight[~high_density], 0.2, 0.8)
        
        return ir_weight
    
    def enhance_salient_regions(self, image: np.ndarray, density_map: np.ndarray, 
                               strength: float = 1.5) -> np.ndarray:
        """
        Enhance regions with high feature density.
        
        Args:
            image: Input image
            density_map: Feature density map
            strength: Enhancement strength
            
        Returns:
            Enhanced image
        """
        if len(image.shape) == 2:
            # Grayscale
            enhanced = image.astype(np.float32)
            enhanced = enhanced * (1.0 + density_map * strength)
        else:
            # RGB
            enhanced = image.astype(np.float32)
            density_3ch = np.stack([density_map, density_map, density_map], axis=-1)
            enhanced = enhanced * (1.0 + density_3ch * strength)
        
        return np.clip(enhanced, 0, 255).astype(np.uint8)
    
    def fuse_images(self, rgb: np.ndarray, ir: np.ndarray) -> Tuple[np.ndarray, Dict, np.ndarray, np.ndarray, List, List]:
        """
        Fuse RGB and IR images using feature detection with enhancements.
        
        Args:
            rgb: RGB image (H, W, 3)
            ir: IR image (H, W)
            
        Returns:
            Fused image, metadata, density maps, keypoints
        """
        h, w = rgb.shape[:2]
        
        # Detect features
        rgb_kp, rgb_desc = self.detect_sift_features(rgb, is_color=True)
        ir_kp, ir_desc = self.detect_sift_features(ir, is_color=False)
        
        # Create feature density maps
        rgb_density = self.create_feature_density_map(rgb_kp, (h, w))
        ir_density = self.create_feature_density_map(ir_kp, (h, w))
        
        # Match features with improved matching
        matches = self.match_features(rgb_desc, ir_desc, rgb_kp, ir_kp, (h, w))
        
        # Compute fusion weights with multi-scale
        ir_weight = self.compute_fusion_weights(rgb_density, ir_density, rgb, ir)
        
        # Prepare images
        rgb_f = rgb.astype(np.float32)
        ir_f = ir.astype(np.float32)
        
        # Enhanced IR preprocessing with brightness normalization
        ir_uint8 = ir.astype(np.uint8)
        
        # Apply adaptive histogram equalization with higher clip limit for brightness
        clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))
        ir_enhanced = clahe.apply(ir_uint8).astype(np.float32)
        
        # Normalize IR intensity to match RGB brightness
        ir_mean = np.mean(ir_enhanced)
        rgb_mean = np.mean(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
        if ir_mean > 0:
            brightness_ratio = rgb_mean / ir_mean
            ir_enhanced = ir_enhanced * np.clip(brightness_ratio, 0.8, 1.5)
        
        # Bilateral filter for noise reduction while preserving edges
        ir_enhanced = cv2.bilateralFilter(ir_enhanced.astype(np.uint8), 5, 50, 50).astype(np.float32)
        
        # Convert IR to 3-channel
        ir_3ch = np.stack([ir_enhanced, ir_enhanced, ir_enhanced], axis=-1)
        
        # Reduce IR weight slightly to preserve RGB brightness
        ir_weight_adjusted = ir_weight * 0.85  # Reduce IR contribution by 15%
        
        # Weighted fusion with brightness preservation
        weight_3ch = np.stack([ir_weight_adjusted, ir_weight_adjusted, ir_weight_adjusted], axis=-1)
        fused = (1 - weight_3ch) * rgb_f + weight_3ch * ir_3ch
        
        # Preserve original brightness level
        rgb_brightness = np.mean(rgb_f)
        fused_brightness = np.mean(fused)
        if fused_brightness > 0:
            brightness_correction = rgb_brightness / fused_brightness
            fused = fused * np.clip(brightness_correction, 0.9, 1.3)
        
        # Detail enhancement if enabled
        if self.config['detail_enhance']:
            # Extract high-frequency details from IR
            ir_blur = cv2.GaussianBlur(ir_enhanced, (5, 5), 2.0)
            ir_detail = ir_enhanced - ir_blur
            ir_detail_3ch = np.stack([ir_detail, ir_detail, ir_detail], axis=-1)
            
            # Add details to fused image
            combined_density = (rgb_density + ir_density) * 0.5
            detail_weight = np.stack([combined_density, combined_density, combined_density], axis=-1)
            fused = fused + ir_detail_3ch * detail_weight * 0.5
        
        # Enhance salient regions with reduced strength to avoid darkening
        combined_density = (rgb_density + ir_density) * 0.5
        fused = self.enhance_salient_regions(fused, combined_density, strength=0.15)
        
        # Gentle sharpening that preserves brightness
        kernel_sharp = np.array([[-0.2, -0.2, -0.2],
                                [-0.2,  2.6, -0.2],
                                [-0.2, -0.2, -0.2]])
        fused = cv2.filter2D(fused, -1, kernel_sharp)
        
        # Clip to valid range
        fused = np.clip(fused, 0, 255)
        
        # Adaptive gamma correction for better visibility
        fused_normalized = fused / 255.0
        mean_brightness = np.mean(fused_normalized)
        
        # Apply gamma correction if image is too dark
        if mean_brightness < 0.4:
            gamma = 1.0 + (0.4 - mean_brightness) * 0.8  # Adaptive gamma
            fused_normalized = np.power(fused_normalized, 1.0/gamma)
            fused = fused_normalized * 255.0
        elif mean_brightness < 0.5:
            # Mild brightness boost for slightly dark images
            fused = fused * 1.1
        
        # Final clip and convert
        fused = np.clip(fused, 0, 255).astype(np.uint8)
        
        # Apply final CLAHE for better local contrast without darkening
        lab = cv2.cvtColor(fused, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        clahe_final = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l = clahe_final.apply(l)
        fused = cv2.merge([l, a, b])
        fused = cv2.cvtColor(fused, cv2.COLOR_LAB2RGB)
        
        # Metadata
        metadata = {
            'detector': self.detector_type,
            'rgb_keypoints': len(rgb_kp),
            'ir_keypoints': len(ir_kp),
            'matched_features': len(matches),
            'match_ratio': float(len(matches)) / min(len(rgb_kp), len(ir_kp)) if min(len(rgb_kp), len(ir_kp)) > 0 else 0,
            'avg_rgb_density': float(np.mean(rgb_density)),
            'avg_ir_density': float(np.mean(ir_density)),
            'avg_ir_weight': float(np.mean(ir_weight)),
            'max_ir_weight': float(np.max(ir_weight)),
            'min_ir_weight': float(np.min(ir_weight)),
            'config': self.config
        }
        
        return fused, metadata, rgb_density, ir_density, rgb_kp, ir_kp
    
    def visualize_features(self, rgb: np.ndarray, ir: np.ndarray, 
                          rgb_kp: List, ir_kp: List, output_path: Path):
        """Create visualization showing detected features."""
        # Draw keypoints
        rgb_with_kp = cv2.drawKeypoints(rgb, rgb_kp, None, 
                                       flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
        ir_rgb = cv2.cvtColor(ir, cv2.COLOR_GRAY2RGB)
        ir_with_kp = cv2.drawKeypoints(ir_rgb, ir_kp, None,
                                      flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
        
        # Create side-by-side comparison
        vis = np.hstack([rgb_with_kp, ir_with_kp])
        Image.fromarray(vis).save(output_path)


def save_feature_visualizations(rgb: np.ndarray, ir: np.ndarray, fused: np.ndarray,
                               rgb_density: np.ndarray, ir_density: np.ndarray,
                               rgb_kp: List, ir_kp: List, output_dir: Path, base_name: str):
    """Save comprehensive feature visualizations."""
    
    # 1. Keypoint visualizations
    rgb_with_kp = cv2.drawKeypoints(rgb, rgb_kp, None, 
                                   flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    ir_rgb = cv2.cvtColor(ir, cv2.COLOR_GRAY2RGB)
    ir_with_kp = cv2.drawKeypoints(ir_rgb, ir_kp, None,
                                  flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    
    Image.fromarray(rgb_with_kp).save(output_dir / f"{base_name}_rgb_keypoints.png")
    Image.fromarray(ir_with_kp).save(output_dir / f"{base_name}_ir_keypoints.png")
    
    # 2. Density maps
    rgb_density_vis = (rgb_density * 255).astype(np.uint8)
    rgb_density_colored = cv2.applyColorMap(rgb_density_vis, cv2.COLORMAP_JET)
    rgb_density_colored = cv2.cvtColor(rgb_density_colored, cv2.COLOR_BGR2RGB)
    Image.fromarray(rgb_density_colored).save(output_dir / f"{base_name}_rgb_density.png")
    
    ir_density_vis = (ir_density * 255).astype(np.uint8)
    ir_density_colored = cv2.applyColorMap(ir_density_vis, cv2.COLORMAP_JET)
    ir_density_colored = cv2.cvtColor(ir_density_colored, cv2.COLOR_BGR2RGB)
    Image.fromarray(ir_density_colored).save(output_dir / f"{base_name}_ir_density.png")
    
    # 3. Density overlays
    rgb_density_overlay = cv2.addWeighted(rgb, 0.6, rgb_density_colored, 0.4, 0)
    Image.fromarray(rgb_density_overlay).save(output_dir / f"{base_name}_rgb_density_overlay.png")
    
    ir_density_overlay = cv2.addWeighted(ir_rgb, 0.6, ir_density_colored, 0.4, 0)
    Image.fromarray(ir_density_overlay).save(output_dir / f"{base_name}_ir_density_overlay.png")
    
    # 4. Comprehensive grid (3x3)
    def add_label(img, text):
        labeled = img.copy()
        cv2.putText(labeled, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                   1, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(labeled, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                   1, (0, 0, 0), 1, cv2.LINE_AA)
        return labeled
    
    rgb_labeled = add_label(rgb, 'RGB Original')
    ir_labeled = add_label(ir_rgb, 'IR Original')
    fused_labeled = add_label(fused, 'Fused Result')
    rgb_kp_labeled = add_label(rgb_with_kp, f'RGB Features ({len(rgb_kp)})')
    ir_kp_labeled = add_label(ir_with_kp, f'IR Features ({len(ir_kp)})')
    rgb_dens_labeled = add_label(rgb_density_colored, 'RGB Density')
    ir_dens_labeled = add_label(ir_density_colored, 'IR Density')
    rgb_overlay_labeled = add_label(rgb_density_overlay, 'RGB+Density')
    ir_overlay_labeled = add_label(ir_density_overlay, 'IR+Density')
    
    row1 = np.hstack([rgb_labeled, ir_labeled, fused_labeled])
    row2 = np.hstack([rgb_kp_labeled, ir_kp_labeled, rgb_dens_labeled])
    row3 = np.hstack([ir_dens_labeled, rgb_overlay_labeled, ir_overlay_labeled])
    grid = np.vstack([row1, row2, row3])
    
    Image.fromarray(grid).save(output_dir / f"{base_name}_complete_visualization.png")


def process_batch(rgb_dir: Path, ir_dir: Path, output_dir: Path, config: Dict = None, detector: str = 'sift'):
    """Process batch of RGB-IR image pairs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    vis_dir = output_dir / 'visualizations'
    vis_dir.mkdir(exist_ok=True)
    
    fusion = SIFTFeatureFusion(config, detector_type=detector)
    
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
            fused, metadata, rgb_density, ir_density, rgb_kp, ir_kp = fusion.fuse_images(rgb, ir)
            
            # Save fused image
            output_path = output_dir / f"{name}_fused.png"
            Image.fromarray(fused).save(output_path)
            
            # Save visualizations
            save_feature_visualizations(rgb, ir, fused, rgb_density, ir_density,
                                      rgb_kp, ir_kp, vis_dir, name)
            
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


def process_single(rgb_path: Path, ir_path: Path, output_dir: Path, config: Dict = None, detector: str = 'sift'):
    """Process single RGB-IR image pair."""
    output_dir.mkdir(parents=True, exist_ok=True)
    vis_dir = output_dir / 'feature_visualizations'
    vis_dir.mkdir(exist_ok=True)
    
    fusion = SIFTFeatureFusion(config, detector_type=detector)
    
    print(f"Processing with {detector.upper()} detector: {rgb_path.name} + {ir_path.name}")
    
    rgb, ir = fusion.load_image_pair(rgb_path, ir_path)
    fused, metadata, rgb_density, ir_density, rgb_kp, ir_kp = fusion.fuse_images(rgb, ir)
    
    # Save fused image
    output_name = f"{rgb_path.stem}_fused.png"
    output_path = output_dir / output_name
    Image.fromarray(fused).save(output_path)
    
    # Save visualizations
    save_feature_visualizations(rgb, ir, fused, rgb_density, ir_density, 
                               rgb_kp, ir_kp, vis_dir, rgb_path.stem)
    
    print(f"Saved fused image to: {output_path}")
    print(f"Features: RGB={metadata['rgb_keypoints']}, IR={metadata['ir_keypoints']}, "
          f"Matched={metadata['matched_features']} (ratio: {metadata['match_ratio']:.2%})")
    print(f"  Visualizations saved to: {vis_dir.name}/")


def main():
    parser = argparse.ArgumentParser(description='SIFT Feature-Based RGB-IR Fusion')
    parser.add_argument('--rgb', type=str, help='Path to single RGB image')
    parser.add_argument('--ir', type=str, help='Path to single IR image')
    parser.add_argument('--rgb_dir', type=str, help='Directory containing RGB images')
    parser.add_argument('--ir_dir', type=str, help='Directory containing IR images')
    parser.add_argument('--output_dir', type=str, default='outputs', help='Output directory')
    parser.add_argument('--nfeatures', type=int, default=1000, help='Number of features to detect')
    parser.add_argument('--feature_weight', type=float, default=0.7, help='Feature density weight (0-1)')
    parser.add_argument('--detector', type=str, default='sift',
                       choices=['sift', 'orb', 'akaze', 'brisk', 'auto'],
                       help='Feature detector (sift=best quality, orb=fast, akaze=structured, brisk=fastest)')
    
    args = parser.parse_args()
    
    config = {
        'nfeatures': args.nfeatures,
        'nOctaveLayers': 4,
        'contrastThreshold': 0.03,
        'edgeThreshold': 10,
        'sigma': 1.6,
        'feature_weight': args.feature_weight,
        'gaussian_sigma': 25,
        'min_keypoints': 20,
        'use_gms_matching': True,
        'use_ransac': True,
        'multi_scale': True,
        'detail_enhance': True
    }
    
    output_dir = Path(args.output_dir)
    
    if args.rgb and args.ir:
        process_single(Path(args.rgb), Path(args.ir), output_dir, config, args.detector)
    elif args.rgb_dir and args.ir_dir:
        process_batch(Path(args.rgb_dir), Path(args.ir_dir), output_dir, config, args.detector)
    else:
        print("Error: Provide either --rgb and --ir for single image, or --rgb_dir and --ir_dir for batch processing")


if __name__ == '__main__':
    main()
