"""
Segment Feature-Based RGB-IR Fusion (Fast Version - No Visualizations)

This is a streamlined version that produces only the fused image without 
segmentation visualizations, optimized for speed and efficiency.

Usage:
    python segment_feature_fusion_fast.py --rgb_dir path/to/rgb --ir_dir path/to/ir
    python segment_feature_fusion_fast.py --rgb path/to/single_rgb.jpg --ir path/to/single_ir.jpg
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

try:
    import torch
    import torchvision
    from torchvision import transforms
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("Warning: PyTorch not available. Using fallback segmentation.")


class SegmentFeatureFusionFast:
    # Class-level model cache to avoid reloading
    _cached_model = None
    _cached_device = None
    _cached_model_name = None
    
    def __init__(self, config: Dict = None, use_gpu: bool = True, use_fast_mode: bool = False, model_name: str = 'deeplabv3_resnet101', use_compile: bool = False):
        """
        Initialize Segment Feature Fusion (Fast Version).
        
        Args:
            config: Dictionary with fusion parameters
            use_gpu: Use GPU if available
            use_fast_mode: Use faster fallback segmentation (no deep learning)
            model_name: CNN model to use ('deeplabv3_resnet101', 'deeplabv3_resnet50', 
                       'fcn_resnet101', 'fcn_resnet50', 'deeplabv3_mobilenet', 'yolov8')
            use_compile: Use torch.compile() for 30% speedup (PyTorch 2.0+)
        """
        self.config = config or {
            'seg_threshold': 0.5,
            'object_weight': 0.9,
            'background_weight': 0.2,
            'blur_kernel': 11,
            'use_clahe': True,
            'edge_enhance': True
        }
        
        self.use_fast_mode = use_fast_mode
        self.model_name = model_name
        self.use_compile = use_compile
        self.device = 'cuda' if (use_gpu and torch.cuda.is_available() and TORCH_AVAILABLE) else 'cpu'
        self.model = None
        
        if TORCH_AVAILABLE and not use_fast_mode:
            self._load_segmentation_model()
        else:
            if not use_fast_mode:
                print("PyTorch not available or fast mode enabled. Using optimized fallback segmentation.")
    
    def _load_segmentation_model(self):
        """Load pretrained segmentation model with caching."""
        # Check if model is already cached
        if (SegmentFeatureFusionFast._cached_model is not None and 
            SegmentFeatureFusionFast._cached_device == self.device and
            SegmentFeatureFusionFast._cached_model_name == self.model_name):
            print(f"Using cached {self.model_name} model on {self.device}")
            self.model = SegmentFeatureFusionFast._cached_model
            self.object_categories = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 16, 17, 18, 19, 20]
            return
        
        print(f"Loading {self.model_name} segmentation model on {self.device}...")
        print("  (First load will download pretrained weights, ~50-250MB)")
        
        # Check for YOLOv8
        if self.model_name.startswith('yolov8'):
            try:
                from ultralytics import YOLO
                print(f"  Loading {self.model_name} (ultralytics YOLOv8-seg)...")
                # Map model names
                yolo_model_map = {
                    'yolov8': 'yolov8x-seg.pt',
                    'yolov8x': 'yolov8x-seg.pt',
                    'yolov8l': 'yolov8l-seg.pt',
                    'yolov8m': 'yolov8m-seg.pt',
                    'yolov8s': 'yolov8s-seg.pt',
                    'yolov8n': 'yolov8n-seg.pt'
                }
                model_file = yolo_model_map.get(self.model_name, 'yolov8x-seg.pt')
                self.model = YOLO(model_file)
                self.model.to(self.device)
                
                # Cache the model
                SegmentFeatureFusionFast._cached_model = self.model
                SegmentFeatureFusionFast._cached_device = self.device
                SegmentFeatureFusionFast._cached_model_name = self.model_name
                
                self.object_categories = 'yolo'
                print(f"  ✓ Loaded {self.model_name} (YOLO-seg - 5-10x faster than DeepLab)")
                print(f"  Model ready on {self.device} (80 COCO classes)")
                return
            except ImportError:
                print("  ⚠ ultralytics not installed. Install with: pip install ultralytics")
                print("  Falling back to DeepLabV3-ResNet50...")
                self.model_name = 'deeplabv3_resnet50'
        
        try:
            if self.model_name == 'deeplabv3_resnet101':
                self.model = torchvision.models.segmentation.deeplabv3_resnet101(
                    weights=torchvision.models.segmentation.DeepLabV3_ResNet101_Weights.DEFAULT
                )
                print("  ✓ Loaded DeepLabV3-ResNet101 (Best Quality)")
                
            elif self.model_name == 'deeplabv3_resnet50':
                self.model = torchvision.models.segmentation.deeplabv3_resnet50(
                    weights=torchvision.models.segmentation.DeepLabV3_ResNet50_Weights.DEFAULT
                )
                print("  ✓ Loaded DeepLabV3-ResNet50 (Balanced)")
                
            elif self.model_name == 'fcn_resnet101':
                self.model = torchvision.models.segmentation.fcn_resnet101(
                    weights=torchvision.models.segmentation.FCN_ResNet101_Weights.DEFAULT
                )
                print("  ✓ Loaded FCN-ResNet101 (Dense Prediction)")
                
            elif self.model_name == 'fcn_resnet50':
                self.model = torchvision.models.segmentation.fcn_resnet50(
                    weights=torchvision.models.segmentation.FCN_ResNet50_Weights.DEFAULT
                )
                print("  ✓ Loaded FCN-ResNet50 (Fast)")
                
            elif self.model_name == 'deeplabv3_mobilenet':
                self.model = torchvision.models.segmentation.deeplabv3_mobilenet_v3_large(
                    weights=torchvision.models.segmentation.DeepLabV3_MobileNet_V3_Large_Weights.DEFAULT
                )
                print("  ✓ Loaded DeepLabV3-MobileNetV3 (Fastest)")
                
            else:
                print(f"  ⚠ Unknown model '{self.model_name}', using deeplabv3_resnet101")
                self.model = torchvision.models.segmentation.deeplabv3_resnet101(
                    weights=torchvision.models.segmentation.DeepLabV3_ResNet101_Weights.DEFAULT
                )
                
        except Exception as e:
            print(f"  ⚠ Error loading {self.model_name}: {e}")
            print("  Falling back to DeepLabV3-ResNet50...")
            self.model = torchvision.models.segmentation.deeplabv3_resnet50(
                weights=torchvision.models.segmentation.DeepLabV3_ResNet50_Weights.DEFAULT
            )
        
        self.model.to(self.device)
        self.model.eval()
        
        # Apply torch.compile for speedup (PyTorch 2.0+)
        if self.use_compile:
            try:
                import torch
                if hasattr(torch, 'compile'):
                    print("  Applying torch.compile() optimization...")
                    self.model = torch.compile(self.model, mode="reduce-overhead")
                    print("  ✓ Model compiled (expect 20-30% speedup)")
                else:
                    print("  ⚠ torch.compile not available (requires PyTorch 2.0+)")
            except Exception as e:
                print(f"  ⚠ torch.compile failed: {e}")
        
        # Cache the model
        SegmentFeatureFusionFast._cached_model = self.model
        SegmentFeatureFusionFast._cached_device = self.device
        SegmentFeatureFusionFast._cached_model_name = self.model_name
        
        self.object_categories = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 16, 17, 18, 19, 20]
        
        print(f"  Model ready on {self.device} (tracking {len(self.object_categories)} object classes)")
    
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
    
    def segment_image(self, rgb: np.ndarray) -> np.ndarray:
        """
        Segment RGB image to identify object regions.
        
        Args:
            rgb: RGB image (H, W, 3)
            
        Returns:
            Binary object mask (H, W)
        """
        if self.use_fast_mode or not TORCH_AVAILABLE or self.model is None:
            return self._fallback_segmentation(rgb)
        
        # Handle YOLOv8
        if self.object_categories == 'yolo':
            return self._segment_with_yolo(rgb)
        
        h, w = rgb.shape[:2]
        
        # Enhanced preprocessing
        rgb_enhanced = rgb.copy()
        for i in range(3):
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            rgb_enhanced[:, :, i] = clahe.apply(rgb[:, :, i])
        
        # Prepare input
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        input_tensor = transform(rgb_enhanced).unsqueeze(0).to(self.device)
        
        # Run segmentation
        with torch.no_grad():
            if self.device == 'cuda':
                with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
                    output = self.model(input_tensor)['out'][0]
            else:
                output = self.model(input_tensor)['out'][0]
        
        # Get predictions
        output_softmax = torch.nn.functional.softmax(output, dim=0)
        confidence_scores = output_softmax.max(0)[0].cpu().numpy()
        output_predictions = output.argmax(0).cpu().numpy()
        
        # Create binary mask
        object_mask = np.zeros((h, w), dtype=np.uint8)
        confidence_threshold = 0.3
        
        for cat_id in self.object_categories:
            cat_mask = (output_predictions == cat_id) & (confidence_scores > confidence_threshold)
            if cat_mask.any():
                object_mask = np.logical_or(object_mask, cat_mask)
        
        object_mask = object_mask.astype(np.uint8)
        
        # Morphological operations
        kernel_small = np.ones((3, 3), np.uint8)
        object_mask = cv2.morphologyEx(object_mask, cv2.MORPH_OPEN, kernel_small)
        
        kernel_large = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        object_mask = cv2.morphologyEx(object_mask, cv2.MORPH_CLOSE, kernel_large)
        
        # Final refinement
        object_mask_float = object_mask.astype(np.float32)
        object_mask_smooth = cv2.bilateralFilter(object_mask_float, 5, 50, 50)
        object_mask = (object_mask_smooth > 0.5).astype(np.uint8)
        
        return object_mask
    
    def _segment_with_yolo(self, rgb: np.ndarray) -> np.ndarray:
        """
        Segment using YOLOv8-seg model (much faster than DeepLab).
        
        Args:
            rgb: RGB image (H, W, 3)
            
        Returns:
            Binary object mask (H, W)
        """
        h, w = rgb.shape[:2]
        
        # Run YOLOv8 inference
        results = self.model(rgb, verbose=False, device=self.device)
        
        # Extract masks
        object_mask = np.zeros((h, w), dtype=np.uint8)
        
        if results[0].masks is not None:
            masks = results[0].masks.data.cpu().numpy()
            
            # Combine all detected object masks
            for mask in masks:
                # Resize mask to image size if needed
                if mask.shape != (h, w):
                    mask_resized = cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)
                else:
                    mask_resized = mask
                
                # Threshold and add to combined mask
                mask_binary = (mask_resized > 0.5).astype(np.uint8)
                object_mask = np.logical_or(object_mask, mask_binary).astype(np.uint8)
        
        # Light morphological cleanup
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        object_mask = cv2.morphologyEx(object_mask, cv2.MORPH_CLOSE, kernel)
        
        return object_mask

    def segment_ir_mask(self, ir: np.ndarray) -> np.ndarray:
        """Derive an IR-based mask using simple thresholding for IR (faster fallback)."""
        # For IR images, use simpler thresholding approach
        # IR is already grayscale, use adaptive thresholding
        ir_uint8 = ir.astype(np.uint8)
        
        # Apply CLAHE to enhance IR contrast
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        ir_enhanced = clahe.apply(ir_uint8)
        
        # Use adaptive thresholding to find bright regions (potential objects)
        thresh = cv2.adaptiveThreshold(ir_enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                      cv2.THRESH_BINARY, 15, -5)
        
        # Morphological operations
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)
        
        # Convert to binary mask
        ir_mask = (thresh > 0).astype(np.uint8)
        
        return ir_mask
    
    def _fallback_segmentation(self, rgb: np.ndarray) -> np.ndarray:
        """
        Optimized fallback segmentation using traditional CV methods.
        """
        h, w = rgb.shape[:2]
        
        # Saliency detection
        saliency = cv2.saliency.StaticSaliencyFineGrained_create()
        success, saliency_map = saliency.computeSaliency(rgb)
        if success:
            saliency_map = (saliency_map * 255).astype(np.uint8)
            _, saliency_thresh = cv2.threshold(saliency_map, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        else:
            saliency_thresh = np.zeros((h, w), dtype=np.uint8)
        
        # Edge-based detection
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        gray_filtered = cv2.bilateralFilter(gray, 9, 75, 75)
        
        edges1 = cv2.Canny(gray_filtered, 30, 100)
        edges2 = cv2.Canny(gray_filtered, 50, 150)
        edges_combined = cv2.bitwise_or(edges1, edges2)
        
        # Morphological operations
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        dilated = cv2.dilate(edges_combined, kernel, iterations=2)
        closed = cv2.morphologyEx(dilated, cv2.MORPH_CLOSE, kernel, iterations=2)
        
        # Combine saliency and edges
        combined = cv2.bitwise_or(saliency_thresh, closed)
        
        # Filter by contour size and compactness
        contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        object_mask = np.zeros((h, w), dtype=np.uint8)
        min_area = (h * w) * 0.005
        max_area = (h * w) * 0.8
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if min_area < area < max_area:
                perimeter = cv2.arcLength(contour, True)
                if perimeter > 0:
                    circularity = 4 * np.pi * area / (perimeter * perimeter)
                    if circularity > 0.05:
                        cv2.drawContours(object_mask, [contour], -1, 1, -1)
        
        # Fill holes
        kernel_fill = np.ones((5, 5), np.uint8)
        object_mask = cv2.morphologyEx(object_mask, cv2.MORPH_CLOSE, kernel_fill, iterations=2)
        
        return object_mask
    
    def compute_fusion_weights(self, object_mask: np.ndarray) -> np.ndarray:
        """
        Compute adaptive fusion weights based on object segmentation.
        
        Args:
            object_mask: Binary object mask (H, W)
            
        Returns:
            Weight map (H, W) for IR contribution
        """
        weights = np.where(object_mask > 0, 
                          self.config['object_weight'],
                          self.config['background_weight'])
        
        blur_size = self.config['blur_kernel']
        if blur_size > 0:
            weights = cv2.GaussianBlur(weights.astype(np.float32), 
                                      (blur_size, blur_size), 0)
        
        return weights
    
    def fuse_images(self, rgb: np.ndarray, ir: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        Fuse RGB and IR images using segment features.
        
        Args:
            rgb: RGB image (H, W, 3)
            ir: IR image (H, W)
            
        Returns:
            Fused image and processing time
        """
        start_time = time.time()
        
        # Segment image to find objects
        object_mask = self.segment_image(rgb)
        ir_mask = self.segment_ir_mask(ir)
        combined_mask = np.logical_or(object_mask, ir_mask).astype(np.uint8)
        
        # Compute fusion weights
        ir_weight = self.compute_fusion_weights(combined_mask)
        
        # Prepare images
        rgb_f = rgb.astype(np.float32)
        ir_f = ir.astype(np.float32)
        
        # Apply CLAHE to IR if enabled
        if self.config['use_clahe']:
            ir_uint8 = ir.astype(np.uint8)
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
            ir_f = clahe.apply(ir_uint8).astype(np.float32)
        
        # Convert IR to 3-channel
        ir_3ch = np.stack([ir_f, ir_f, ir_f], axis=-1)
        
        # Weighted fusion
        weight_3ch = np.stack([ir_weight, ir_weight, ir_weight], axis=-1)
        fused = (1 - weight_3ch) * rgb_f + weight_3ch * ir_3ch
        
        # Edge enhancement if enabled
        if self.config['edge_enhance']:
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            edges = cv2.Canny(gray, 50, 150)
            edges_3ch = np.stack([edges, edges, edges], axis=-1).astype(np.float32) / 255.0
            fused = fused + edges_3ch * 30
        
        # Clip and convert
        fused = np.clip(fused, 0, 255).astype(np.uint8)
        
        processing_time = time.time() - start_time
        
        return fused, processing_time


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
    
    use_fast = config.get('use_fast_mode', False) if config else False
    use_gpu = config.get('use_gpu', True) if config else True
    model_name = config.get('model_name', 'deeplabv3_resnet101') if config else 'deeplabv3_resnet101'
    use_compile = config.get('use_compile', False) if config else False
    fusion = SegmentFeatureFusionFast(config, use_gpu=use_gpu, use_fast_mode=use_fast, model_name=model_name, use_compile=use_compile)
    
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
    
    use_fast = config.get('use_fast_mode', False) if config else False
    use_gpu = config.get('use_gpu', True) if config else True
    model_name = config.get('model_name', 'deeplabv3_resnet101') if config else 'deeplabv3_resnet101'
    use_compile = config.get('use_compile', False) if config else False
    fusion = SegmentFeatureFusionFast(config, use_gpu=use_gpu, use_fast_mode=use_fast, model_name=model_name, use_compile=use_compile)
    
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
    print("Fusing images (with segmentation)...", end=' ')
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
    print(f"Fusion time (incl. segmentation): {proc_time:.3f}s")
    print(f"Save time: {save_time:.3f}s")
    print(f"Total time: {total_time:.3f}s")
    print(f"\nFused image saved to: {output_path}")
    print(f"Timing info saved to: {timing_path}")


def main():
    parser = argparse.ArgumentParser(
        description='Segment Feature-Based RGB-IR Fusion (Fast - No Visualizations)')
    parser.add_argument('--rgb', type=str, help='Path to single RGB image')
    parser.add_argument('--ir', type=str, help='Path to single IR image')
    parser.add_argument('--rgb_dir', type=str, help='Directory containing RGB images')
    parser.add_argument('--ir_dir', type=str, help='Directory containing IR images')
    parser.add_argument('--output_dir', type=str, default='outputs_fast', 
                       help='Output directory (default: outputs_fast)')
    parser.add_argument('--object_weight', type=float, default=0.9, 
                       help='IR weight for objects (0-1, default: 0.9)')
    parser.add_argument('--background_weight', type=float, default=0.2, 
                       help='IR weight for background (0-1, default: 0.2)')
    parser.add_argument('--no_gpu', action='store_true', help='Disable GPU usage')
    parser.add_argument('--fast', action='store_true', 
                       help='Use fast mode (no deep learning, 10x faster)')
    parser.add_argument('--model', type=str, default='deeplabv3_resnet101',
                       choices=['deeplabv3_resnet101', 'deeplabv3_resnet50', 'fcn_resnet101', 
                               'fcn_resnet50', 'deeplabv3_mobilenet', 
                               'yolov8', 'yolov8x', 'yolov8l', 'yolov8m', 'yolov8s', 'yolov8n'],
                       help='Segmentation model (default: deeplabv3_resnet101, fastest: yolov8)')
    parser.add_argument('--compile', action='store_true',
                       help='Use torch.compile() for 20-30%% speedup (requires PyTorch 2.0+)')
    
    args = parser.parse_args()
    
    config = {
        'seg_threshold': 0.5,
        'object_weight': args.object_weight,
        'background_weight': args.background_weight,
        'blur_kernel': 11,
        'use_clahe': True,
        'edge_enhance': True,
        'use_fast_mode': args.fast,
        'use_gpu': not args.no_gpu,
        'model_name': args.model,
        'use_compile': args.compile
    }
    
    output_dir = Path(args.output_dir)
    
    print("="*60)
    print("Segment Feature-Based RGB-IR Fusion (Fast Version)")
    print("="*60)
    if args.fast:
        print("🚀 FAST MODE enabled - using optimized fallback (10x faster)")
    print(f"Configuration:")
    print(f"  Object weight: {config['object_weight']}")
    print(f"  Background weight: {config['background_weight']}")
    print(f"  Model: {config['model_name']}" if not args.fast else "  Mode: Fast (no deep learning)")
    print(f"  Device: {'GPU' if not args.no_gpu else 'CPU'}" if not args.fast else "")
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
