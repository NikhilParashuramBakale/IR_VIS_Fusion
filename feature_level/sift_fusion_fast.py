"""
SIFT Feature Fusion - Fast Version (No Visualizations)
Produces only the final fused image with timing information.
"""

import cv2
import numpy as np
from pathlib import Path
from PIL import Image
import argparse
import time
from typing import Tuple, List


def to_mono_u8(image: np.ndarray) -> np.ndarray:
    """Convert fused output to single-channel monochrome uint8."""
    if image.ndim == 2:
        return image.astype(np.uint8)
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.uint8)

class SIFTFeatureFusionFast:
    """Fast SIFT-based feature fusion without visualizations."""
    
    def __init__(self, detector_type: str = 'sift', config: dict = None):
        """
        Initialize feature fusion with specified detector.
        
        Args:
            detector_type: Type of feature detector ('sift', 'orb', 'akaze', 'brisk')
            config: Configuration dictionary
        """
        self.detector_type = detector_type.lower()
        
        # Default configuration
        self.config = {
            'nfeatures': 5000,
            'min_keypoints': 100,
            'gaussian_sigma': 15,
            'multi_scale': True,
            'use_ransac': True,
            'ransac_threshold': 5.0
        }
        if config:
            self.config.update(config)
        
        # Initialize detector
        print(f"Initializing {self.detector_type.upper()} detector...")
        self.detector = self._create_detector()
        print(f"  Detector initialized with {self.config['nfeatures']} max features")
    
    def _create_detector(self):
        """Create the specified feature detector."""
        if self.detector_type == 'sift':
            try:
                return cv2.SIFT_create(nfeatures=self.config['nfeatures'])
            except:
                print("  SIFT not available, using ORB")
                return cv2.ORB_create(nfeatures=self.config['nfeatures'])
        elif self.detector_type == 'orb':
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
        elif self.detector_type == 'akaze':
            return cv2.AKAZE_create(
                descriptor_type=cv2.AKAZE_DESCRIPTOR_MLDB,
                descriptor_size=0,
                descriptor_channels=3,
                threshold=0.0005,
                nOctaves=4,
                nOctaveLayers=4
            )
        elif self.detector_type == 'brisk':
            return cv2.BRISK_create(
                thresh=20,
                octaves=4,
                patternScale=1.0
            )
        else:
            print(f"  Unknown detector '{self.detector_type}', defaulting to SIFT")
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
        """Detect feature keypoints and compute descriptors."""
        # Convert to grayscale if needed
        if is_color and len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image.copy()
        
        # Detect features
        keypoints, descriptors = self.detector.detectAndCompute(gray, None)
        
        # If too few keypoints, try with preprocessing
        if keypoints is None or len(keypoints) < self.config['min_keypoints']:
            keypoints, descriptors = self.detector.detectAndCompute(gray, None)
        
        return keypoints, descriptors
    
    def create_feature_density_map(self, keypoints: List, image_shape: Tuple[int, int]) -> np.ndarray:
        """Create feature density map from keypoints - optimized version."""
        h, w = image_shape
        density_map = np.zeros((h, w), dtype=np.float32)
        
        if len(keypoints) == 0:
            return density_map
        
        # Vectorized approach for faster density map creation
        for kp in keypoints:
            x, y = int(kp.pt[0]), int(kp.pt[1])
            if 0 <= x < w and 0 <= y < h:
                # Simple weighted point instead of Gaussian kernel
                density_map[y, x] += kp.response * (1 + kp.size / 100.0)
        
        # Apply Gaussian blur for smoothing
        adaptive_sigma = self.config['gaussian_sigma'] * 0.7
        density_map = cv2.GaussianBlur(density_map, (0, 0), adaptive_sigma)
        
        # Robust normalization using percentile
        percentile_99 = np.percentile(density_map, 99)
        if percentile_99 > 0:
            density_map = np.clip(density_map / percentile_99, 0, 1)
        elif density_map.max() > 0:
            density_map = density_map / density_map.max()
        
        return density_map
    
    def match_features(self, desc1: np.ndarray, desc2: np.ndarray, 
                      kp1: List, kp2: List, img_shape: Tuple,
                      ratio_thresh: float = 0.75) -> List:
        """Match features with advanced filtering."""
        if desc1 is None or desc2 is None or len(desc1) == 0 or len(desc2) == 0:
            return []
        
        # Choose matcher
        if self.detector_type in ['orb', 'brisk', 'akaze']:
            matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        else:
            FLANN_INDEX_KDTREE = 1
            index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
            search_params = dict(checks=100)
            matcher = cv2.FlannBasedMatcher(index_params, search_params)
        
        # KNN matching
        matches = matcher.knnMatch(desc1, desc2, k=2)
        
        # Apply ratio test with distance filtering
        good_matches = []
        for match_pair in matches:
            if len(match_pair) == 2:
                m, n = match_pair
                if m.distance < ratio_thresh * n.distance:
                    max_dist = 200 if self.detector_type == 'sift' else 100
                    if m.distance < max_dist:
                        good_matches.append(m)
        
        # RANSAC filtering if enabled
        if self.config['use_ransac'] and len(good_matches) >= 10:
            src_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
            dst_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
            
            _, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 
                                        self.config['ransac_threshold'])
            
            if mask is not None:
                good_matches = [m for m, keep in zip(good_matches, mask.ravel()) if keep]
        
        return good_matches
    
    def compute_adaptive_weights(self, rgb_density: np.ndarray, ir_density: np.ndarray,
                              rgb: np.ndarray, ir: np.ndarray) -> np.ndarray:
        """Compute adaptive fusion weights with multi-scale analysis."""
        # Combine density maps
        total_density = rgb_density + ir_density + 1e-6
        ir_weight = ir_density / total_density
        
        # Multi-scale analysis
        if self.config['multi_scale']:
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
            
            # Combine with density weights
            grad_weight = grad_ir / (grad_rgb + grad_ir + 1e-6)
            ir_weight = 0.7 * ir_weight + 0.3 * grad_weight
        
        # Smooth weights
        ir_weight = cv2.GaussianBlur(ir_weight, (21, 21), 0)
        rgb_weight = 1.0 - ir_weight
        
        return rgb_weight, ir_weight
    
    def fuse_images(self, rgb: np.ndarray, ir: np.ndarray,
                   rgb_weight: np.ndarray, ir_weight: np.ndarray) -> np.ndarray:
        """Perform weighted fusion with post-processing."""
        # Convert IR to 3-channel for fusion
        if len(ir.shape) == 2:
            ir_3ch = cv2.cvtColor(ir, cv2.COLOR_GRAY2RGB)
        else:
            ir_3ch = ir
        
        # Ensure float type
        rgb_float = rgb.astype(np.float32)
        ir_float = ir_3ch.astype(np.float32)
        
        # Weighted fusion
        fused = (rgb_float * rgb_weight[:,:,np.newaxis] + 
                ir_float * ir_weight[:,:,np.newaxis])
        
        # Sharpen
        kernel_sharp = np.array([[-0.2, -0.2, -0.2],
                                [-0.2, 2.6, -0.2],
                                [-0.2, -0.2, -0.2]])
        fused = cv2.filter2D(fused, -1, kernel_sharp)
        fused = np.clip(fused, 0, 255)
        
        # Adaptive gamma correction
        fused_normalized = fused / 255.0
        mean_brightness = np.mean(fused_normalized)
        
        if mean_brightness < 0.35:
            gamma = 1.0 + (0.35 - mean_brightness) * 0.6
            fused_normalized = np.power(fused_normalized, 1.0/gamma)
            fused = fused_normalized * 255.0
        elif mean_brightness < 0.45:
            fused = fused * 1.05
        
        # Bilateral filter for smoothing
        fused = np.clip(fused, 0, 255).astype(np.uint8)
        fused = cv2.bilateralFilter(fused, 7, 40, 40)
        fused = np.clip(fused, 0, 255).astype(np.uint8)
        
        return fused
    
    def process(self, rgb_path: Path, ir_path: Path, output_path: Path) -> dict:
        """
        Process image pair and generate fused output with timing.
        
        Returns:
            Dictionary with timing information
        """
        timing = {}
        total_start = time.time()
        
        # Load images
        print("\n1. Loading images...")
        load_start = time.time()
        rgb, ir = self.load_image_pair(rgb_path, ir_path)
        timing['load'] = time.time() - load_start
        print(f"   Loaded in {timing['load']:.3f}s")
        print(f"   Image size: {rgb.shape[1]}x{rgb.shape[0]}")
        
        # Feature detection
        print("\n2. Detecting features...")
        detect_start = time.time()
        rgb_kp, rgb_des = self.detect_sift_features(rgb, is_color=True)
        ir_kp, ir_des = self.detect_sift_features(ir, is_color=False)
        timing['detection'] = time.time() - detect_start
        print(f"   Detected in {timing['detection']:.3f}s")
        print(f"   RGB features: {len(rgb_kp)}")
        print(f"   IR features: {len(ir_kp)}")
        
        # Feature matching
        print("\n3. Matching features...")
        match_start = time.time()
        matches = self.match_features(rgb_des, ir_des, rgb_kp, ir_kp, rgb.shape[:2])
        timing['matching'] = time.time() - match_start
        print(f"   Matched in {timing['matching']:.3f}s")
        print(f"   Good matches: {len(matches)}")
        
        # Density maps
        print("\n4. Creating density maps...")
        density_start = time.time()
        rgb_density = self.create_feature_density_map(rgb_kp, rgb.shape[:2])
        ir_density = self.create_feature_density_map(ir_kp, ir.shape[:2])
        timing['density'] = time.time() - density_start
        print(f"   Created in {timing['density']:.3f}s")
        
        # Compute weights
        print("\n5. Computing fusion weights...")
        weight_start = time.time()
        rgb_weight, ir_weight = self.compute_adaptive_weights(rgb_density, ir_density, rgb, ir)
        timing['weights'] = time.time() - weight_start
        print(f"   Computed in {timing['weights']:.3f}s")
        
        # Fusion
        print("\n6. Fusing images...")
        fusion_start = time.time()
        fused = self.fuse_images(rgb, ir, rgb_weight, ir_weight)
        timing['fusion'] = time.time() - fusion_start
        print(f"   Fused in {timing['fusion']:.3f}s")
        
        # Save
        print("\n7. Saving result...")
        save_start = time.time()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(to_mono_u8(fused)).save(output_path, quality=95)
        timing['save'] = time.time() - save_start
        print(f"   Saved in {timing['save']:.3f}s")
        print(f"   Output: {output_path}")
        
        timing['total'] = time.time() - total_start
        
        return timing


def main():
    parser = argparse.ArgumentParser(
        description='Fast SIFT Feature Fusion (No Visualizations)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python sift_feature_fusion_fast.py --rgb rgb1.jpg --ir ir1.jpg
  python sift_feature_fusion_fast.py --rgb rgb1.jpg --ir ir1.jpg --detector orb
  python sift_feature_fusion_fast.py --rgb rgb1.jpg --ir ir1.jpg --output custom_output.jpg
        """
    )
    
    parser.add_argument('--rgb', type=str, required=True,
                       help='Path to RGB input image')
    parser.add_argument('--ir', type=str, required=True,
                       help='Path to IR input image')
    parser.add_argument('--output', type=str, default=None,
                       help='Output path (default: outputs_fast/fused_<detector>.jpg)')
    parser.add_argument('--detector', type=str, default='sift',
                       choices=['sift', 'orb', 'akaze', 'brisk'],
                       help='Feature detector type (default: sift)')
    
    args = parser.parse_args()
    
    # Setup paths
    rgb_path = Path(args.rgb)
    ir_path = Path(args.ir)
    
    if args.output:
        output_path = Path(args.output)
    else:
        output_dir = Path('outputs_fast')
        rgb_name = rgb_path.stem
        output_path = output_dir / f'fused_{args.detector}_{rgb_name}.jpg'
    
    # Initialize and process
    print("="*60)
    print("SIFT FEATURE FUSION - FAST VERSION")
    print("="*60)
    
    fusion = SIFTFeatureFusionFast(detector_type=args.detector)
    timing = fusion.process(rgb_path, ir_path, output_path)
    
    # Print timing summary
    print("\n" + "="*60)
    print("TIMING SUMMARY")
    print("="*60)
    print(f"Load images:      {timing['load']:.3f}s")
    print(f"Feature detection: {timing['detection']:.3f}s")
    print(f"Feature matching:  {timing['matching']:.3f}s")
    print(f"Density maps:      {timing['density']:.3f}s")
    print(f"Fusion weights:    {timing['weights']:.3f}s")
    print(f"Image fusion:      {timing['fusion']:.3f}s")
    print(f"Save result:       {timing['save']:.3f}s")
    print("-"*60)
    print(f"TOTAL TIME:        {timing['total']:.3f}s")
    print("="*60)


if __name__ == '__main__':
    main()
