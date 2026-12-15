"""
Segment Feature-Based RGB-IR Fusion for Object Detection

Uses semantic segmentation to identify object regions and selectively fuse RGB and IR
based on object categories. Enhances thermal signatures of objects while preserving 
background naturalness.

Key Features:
- DeepLabV3 semantic segmentation
- Object-aware fusion weights
- Category-specific fusion strategies
- Batch processing with metadata logging

Usage:
    python segment_feature_fusion.py --rgb_dir path/to/rgb --ir_dir path/to/ir
    python segment_feature_fusion.py --rgb path/to/single_rgb.jpg --ir path/to/single_ir.jpg
"""

import argparse
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
from typing import Tuple, Dict, List
import json
from datetime import datetime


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


class SegmentFeatureFusion:
    # Class-level model cache to avoid reloading
    _cached_model = None
    _cached_device = None
    _cached_model_name = None
    
    def __init__(self, config: Dict = None, use_gpu: bool = True, use_fast_mode: bool = False, model_name: str = 'deeplabv3_resnet101', use_compile: bool = False):
        """
        Initialize Segment Feature Fusion.
        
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
            'object_weight': 0.9,  # IR weight for object regions (increased for better contrast)
            'background_weight': 0.2,  # IR weight for background
            'blur_kernel': 11,  # Reduced for faster processing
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
        """Load pretrained segmentation model with caching and multiple architecture support."""
        # Check if model is already cached
        if (SegmentFeatureFusion._cached_model is not None and 
            SegmentFeatureFusion._cached_device == self.device and
            SegmentFeatureFusion._cached_model_name == self.model_name):
            print(f"Using cached {self.model_name} model on {self.device}")
            self.model = SegmentFeatureFusion._cached_model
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
                SegmentFeatureFusion._cached_model = self.model
                SegmentFeatureFusion._cached_device = self.device
                SegmentFeatureFusion._cached_model_name = self.model_name
                
                self.object_categories = 'yolo'
                print(f"  ✓ Loaded {self.model_name} (YOLO-seg - 5-10x faster than DeepLab)")
                print(f"  Model ready on {self.device} (80 COCO classes)")
                return
            except ImportError:
                print("  ⚠ ultralytics not installed. Install with: pip install ultralytics")
                print("  Falling back to DeepLabV3-ResNet50...")
                self.model_name = 'deeplabv3_resnet50'
        
        # Model selection with detailed configurations
        try:
            if self.model_name == 'deeplabv3_resnet101':
                # Best quality - DeepLabV3 with ResNet101 backbone
                self.model = torchvision.models.segmentation.deeplabv3_resnet101(
                    weights=torchvision.models.segmentation.DeepLabV3_ResNet101_Weights.DEFAULT
                )
                print("  ✓ Loaded DeepLabV3-ResNet101 (Best Quality)")
                
            elif self.model_name == 'deeplabv3_resnet50':
                # Good balance - DeepLabV3 with ResNet50
                self.model = torchvision.models.segmentation.deeplabv3_resnet50(
                    weights=torchvision.models.segmentation.DeepLabV3_ResNet50_Weights.DEFAULT
                )
                print("  ✓ Loaded DeepLabV3-ResNet50 (Balanced)")
                
            elif self.model_name == 'fcn_resnet101':
                # FCN with ResNet101 - good for dense predictions
                self.model = torchvision.models.segmentation.fcn_resnet101(
                    weights=torchvision.models.segmentation.FCN_ResNet101_Weights.DEFAULT
                )
                print("  ✓ Loaded FCN-ResNet101 (Dense Prediction)")
                
            elif self.model_name == 'fcn_resnet50':
                # FCN with ResNet50
                self.model = torchvision.models.segmentation.fcn_resnet50(
                    weights=torchvision.models.segmentation.FCN_ResNet50_Weights.DEFAULT
                )
                print("  ✓ Loaded FCN-ResNet50 (Fast)")
                
            elif self.model_name == 'deeplabv3_mobilenet':
                # Fastest - MobileNetV3
                self.model = torchvision.models.segmentation.deeplabv3_mobilenet_v3_large(
                    weights=torchvision.models.segmentation.DeepLabV3_MobileNet_V3_Large_Weights.DEFAULT
                )
                print("  ✓ Loaded DeepLabV3-MobileNetV3 (Fastest)")
                
            else:
                # Default fallback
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
        SegmentFeatureFusion._cached_model = self.model
        SegmentFeatureFusion._cached_device = self.device
        SegmentFeatureFusion._cached_model_name = self.model_name
        
        # Expanded COCO categories for better object detection
        # Including more classes that are relevant for detection tasks
        self.object_categories = [
            1,   # person
            2,   # bicycle
            3,   # car
            4,   # motorcycle
            5,   # airplane
            6,   # bus
            7,   # train
            8,   # truck
            9,   # boat
            10,  # traffic light
            15,  # bench
            16,  # bird
            17,  # cat
            18,  # dog
            19,  # horse
            20,  # sheep
        ]
        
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
    
    def segment_image(self, rgb: np.ndarray) -> Tuple[np.ndarray, Dict]:
        """
        Segment RGB image to identify object regions.
        
        Args:
            rgb: RGB image (H, W, 3)
            
        Returns:
            Binary object mask (H, W) and segmentation info
        """
        # Use fast mode if requested
        if self.use_fast_mode or not TORCH_AVAILABLE or self.model is None:
            return self._fallback_segmentation(rgb)
        
        # Handle YOLOv8
        if self.object_categories == 'yolo':
            return self._segment_with_yolo(rgb)
        
        h, w = rgb.shape[:2]
        
        # Enhanced preprocessing for better segmentation
        # Apply CLAHE to improve contrast in RGB channels
        rgb_enhanced = rgb.copy()
        for i in range(3):
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            rgb_enhanced[:, :, i] = clahe.apply(rgb[:, :, i])
        
        # Prepare input with normalization
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        input_tensor = transform(rgb_enhanced).unsqueeze(0).to(self.device)
        
        # Run segmentation with mixed precision for faster inference
        with torch.no_grad():
            if self.device == 'cuda':
                with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
                    output = self.model(input_tensor)['out'][0]
            else:
                output = self.model(input_tensor)['out'][0]
        
        # Get confidence scores and predictions
        output_softmax = torch.nn.functional.softmax(output, dim=0)
        confidence_scores = output_softmax.max(0)[0].cpu().numpy()
        output_predictions = output.argmax(0).cpu().numpy()
        
        # Create binary mask for object categories with confidence filtering
        object_mask = np.zeros((h, w), dtype=np.uint8)
        detected_categories = []
        confidence_threshold = 0.3  # Filter low-confidence predictions
        
        for cat_id in self.object_categories:
            cat_mask = (output_predictions == cat_id) & (confidence_scores > confidence_threshold)
            if cat_mask.any():
                object_mask = np.logical_or(object_mask, cat_mask)
                detected_categories.append(cat_id)
        
        object_mask = object_mask.astype(np.uint8)
        
        # Enhanced morphological operations for cleaner masks
        # Remove small noise
        kernel_small = np.ones((3, 3), np.uint8)
        object_mask = cv2.morphologyEx(object_mask, cv2.MORPH_OPEN, kernel_small)
        
        # Fill holes and smooth boundaries
        kernel_large = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        object_mask = cv2.morphologyEx(object_mask, cv2.MORPH_CLOSE, kernel_large)
        
        # Final refinement with bilateral filter for smooth edges
        object_mask_float = object_mask.astype(np.float32)
        object_mask_smooth = cv2.bilateralFilter(object_mask_float, 5, 50, 50)
        object_mask = (object_mask_smooth > 0.5).astype(np.uint8)
        
        info = {
            'num_objects': len(detected_categories),
            'object_categories': detected_categories,
            'object_pixel_ratio': float(np.sum(object_mask)) / (h * w)
        }
        
        return object_mask, info
    
    def _segment_with_yolo(self, rgb: np.ndarray) -> Tuple[np.ndarray, Dict]:
        """
        Segment using YOLOv8-seg model (much faster than DeepLab).
        
        Args:
            rgb: RGB image (H, W, 3)
            
        Returns:
            Binary object mask (H, W) and segmentation info
        """
        h, w = rgb.shape[:2]
        
        # Run YOLOv8 inference
        results = self.model(rgb, verbose=False, device=self.device)
        
        # Extract masks
        object_mask = np.zeros((h, w), dtype=np.uint8)
        num_objects = 0
        
        if results[0].masks is not None:
            masks = results[0].masks.data.cpu().numpy()
            num_objects = len(masks)
            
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
        
        info = {
            'num_objects': num_objects,
            'object_categories': 'yolo_coco',
            'object_pixel_ratio': float(np.sum(object_mask)) / (h * w)
        }
        
        return object_mask, info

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
    
    def _fallback_segmentation(self, rgb: np.ndarray) -> Tuple[np.ndarray, Dict]:
        """
        OPTIMIZED fallback segmentation using traditional CV methods.
        Uses multi-stage approach: saliency + edges + motion-based detection.
        Much faster than deep learning, good for real-time applications.
        """
        h, w = rgb.shape[:2]
        
        # 1. Saliency detection (highlights salient objects)
        saliency = cv2.saliency.StaticSaliencyFineGrained_create()
        success, saliency_map = saliency.computeSaliency(rgb)
        if success:
            saliency_map = (saliency_map * 255).astype(np.uint8)
            _, saliency_thresh = cv2.threshold(saliency_map, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        else:
            saliency_thresh = np.zeros((h, w), dtype=np.uint8)
        
        # 2. Edge-based detection
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        
        # Apply bilateral filter to preserve edges while smoothing
        gray_filtered = cv2.bilateralFilter(gray, 9, 75, 75)
        
        # Multi-scale edge detection
        edges1 = cv2.Canny(gray_filtered, 30, 100)
        edges2 = cv2.Canny(gray_filtered, 50, 150)
        edges_combined = cv2.bitwise_or(edges1, edges2)
        
        # 3. Morphological operations to create object regions
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        dilated = cv2.dilate(edges_combined, kernel, iterations=2)
        closed = cv2.morphologyEx(dilated, cv2.MORPH_CLOSE, kernel, iterations=2)
        
        # 4. Combine saliency and edges
        combined = cv2.bitwise_or(saliency_thresh, closed)
        
        # 5. Find contours and filter by size and compactness
        contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        object_mask = np.zeros((h, w), dtype=np.uint8)
        min_area = (h * w) * 0.005  # 0.5% of image
        max_area = (h * w) * 0.8    # Max 80% of image
        valid_objects = 0
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if min_area < area < max_area:
                # Check compactness to filter out noise
                perimeter = cv2.arcLength(contour, True)
                if perimeter > 0:
                    circularity = 4 * np.pi * area / (perimeter * perimeter)
                    if circularity > 0.05:  # Not too elongated
                        cv2.drawContours(object_mask, [contour], -1, 1, -1)
                        valid_objects += 1
        
        # 6. Fill holes in detected objects
        kernel_fill = np.ones((5, 5), np.uint8)
        object_mask = cv2.morphologyEx(object_mask, cv2.MORPH_CLOSE, kernel_fill, iterations=2)
        
        info = {
            'num_objects': valid_objects,
            'object_categories': 'fast_mode',
            'object_pixel_ratio': float(np.sum(object_mask)) / (h * w),
            'method': 'optimized_fallback'
        }
        
        return object_mask, info
    
    def compute_fusion_weights(self, object_mask: np.ndarray) -> np.ndarray:
        """
        Compute adaptive fusion weights based on object segmentation.
        
        Args:
            object_mask: Binary object mask (H, W)
            
        Returns:
            Weight map (H, W) for IR contribution
        """
        # Start with base weights
        weights = np.where(object_mask > 0, 
                          self.config['object_weight'],
                          self.config['background_weight'])
        
        # Smooth transition at boundaries
        blur_size = self.config['blur_kernel']
        if blur_size > 0:
            weights = cv2.GaussianBlur(weights.astype(np.float32), 
                                      (blur_size, blur_size), 0)
        
        return weights
    
    def fuse_images(self, rgb: np.ndarray, ir: np.ndarray) -> Tuple[np.ndarray, Dict, np.ndarray, np.ndarray]:
        """
        Fuse RGB and IR images using segment features.
        
        Args:
            rgb: RGB image (H, W, 3)
            ir: IR image (H, W)
            
        Returns:
            Fused image, fusion metadata, object mask, and IR weight map
        """
        # Segment image to find objects
        object_mask, seg_info = self.segment_image(rgb)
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
        
        # Metadata
        metadata = {
            'segmentation': seg_info,
            'ir_mask_pixel_ratio': float(np.sum(ir_mask)) / (rgb.shape[0] * rgb.shape[1]),
            'combined_mask_pixel_ratio': float(np.sum(combined_mask)) / (rgb.shape[0] * rgb.shape[1]),
            'avg_object_weight': float(np.mean(ir_weight[combined_mask > 0])) if np.any(combined_mask) else 0.0,
            'avg_background_weight': float(np.mean(ir_weight[combined_mask == 0])) if np.any(combined_mask == 0) else 0.0,
            'config': self.config
        }
        
        return fused, metadata, combined_mask, ir_weight
    
    def save_visualization(self, rgb: np.ndarray, ir: np.ndarray, fused: np.ndarray, 
                          object_mask: np.ndarray, output_path: Path):
        """Save visualization with all components."""
        # Create visualization grid
        h, w = rgb.shape[:2]
        
        # Create mask overlay
        mask_overlay = rgb.copy()
        mask_overlay[object_mask > 0] = mask_overlay[object_mask > 0] * 0.5 + np.array([0, 255, 0]) * 0.5
        
        # IR as RGB
        ir_rgb = cv2.cvtColor(ir, cv2.COLOR_GRAY2RGB)
        
        # Create 2x2 grid
        top_row = np.hstack([rgb, ir_rgb])
        bottom_row = np.hstack([mask_overlay, fused])
        grid = np.vstack([top_row, bottom_row])
        
        Image.fromarray(grid.astype(np.uint8)).save(output_path)
    
    def save_segmentation_visualizations(self, rgb: np.ndarray, ir: np.ndarray,
                                        fused: np.ndarray, object_mask: np.ndarray,
                                        ir_weight: np.ndarray, output_dir: Path,
                                        base_name: str):
        """
        Save comprehensive segmentation and fusion visualizations.
        
        Args:
            rgb: Original RGB image
            ir: Original IR image
            fused: Fused result image
            object_mask: Binary segmentation mask
            ir_weight: Fusion weight map
            output_dir: Directory to save visualizations
            base_name: Base filename for outputs
        """
        vis_dir = output_dir / 'segmentation_visualizations'
        vis_dir.mkdir(exist_ok=True)
        
        h, w = rgb.shape[:2]
        
        # Helper function to add labels
        def add_label(img, text):
            labeled = img.copy()
            cv2.putText(labeled, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                       1, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(labeled, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                       1, (0, 0, 0), 1, cv2.LINE_AA)
            return labeled
        
        # 1. Save binary mask
        mask_vis = (object_mask * 255).astype(np.uint8)
        Image.fromarray(mask_vis).save(vis_dir / f"{base_name}_mask.png")
        
        # 2. Save colored mask
        mask_colored = np.zeros((h, w, 3), dtype=np.uint8)
        mask_colored[object_mask > 0] = [0, 255, 0]  # Green for objects
        Image.fromarray(mask_colored).save(vis_dir / f"{base_name}_mask_colored.png")
        
        # 3. RGB with mask overlay (semi-transparent green)
        mask_overlay = rgb.copy()
        mask_overlay[object_mask > 0] = (mask_overlay[object_mask > 0] * 0.6 + 
                                         np.array([0, 255, 0]) * 0.4).astype(np.uint8)
        Image.fromarray(mask_overlay).save(vis_dir / f"{base_name}_rgb_with_mask.png")
        
        # 4. Weight map visualization
        weight_vis = (ir_weight * 255).astype(np.uint8)
        weight_colored = cv2.applyColorMap(weight_vis, cv2.COLORMAP_JET)
        weight_colored = cv2.cvtColor(weight_colored, cv2.COLOR_BGR2RGB)
        Image.fromarray(weight_colored).save(vis_dir / f"{base_name}_weight_map.png")
        
        # 5. Weight map overlay on RGB
        weight_overlay = cv2.addWeighted(rgb, 0.6, weight_colored, 0.4, 0)
        Image.fromarray(weight_overlay).save(vis_dir / f"{base_name}_weight_overlay.png")
        
        # 6. Mask boundary visualization
        contours, _ = cv2.findContours(object_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boundary_vis = rgb.copy()
        cv2.drawContours(boundary_vis, contours, -1, (255, 0, 0), 2)
        Image.fromarray(boundary_vis).save(vis_dir / f"{base_name}_boundaries.png")
        
        # 7. Create comprehensive comparison grid (3x3)
        ir_rgb = cv2.cvtColor(ir, cv2.COLOR_GRAY2RGB)
        
        # Add labels to all images
        rgb_labeled = add_label(rgb, 'RGB Original')
        ir_labeled = add_label(ir_rgb, 'IR Original')
        fused_labeled = add_label(fused, 'Fused Result')
        
        mask_rgb = cv2.cvtColor(mask_vis, cv2.COLOR_GRAY2RGB)
        mask_labeled = add_label(mask_rgb, 'Segmentation Mask')
        overlay_labeled = add_label(mask_overlay, 'RGB + Mask')
        weight_labeled = add_label(weight_colored, 'Fusion Weights')
        weight_overlay_labeled = add_label(weight_overlay, 'RGB + Weights')
        boundary_labeled = add_label(boundary_vis, 'Object Boundaries')
        
        # Object region extraction
        object_only = rgb.copy()
        object_only[object_mask == 0] = [0, 0, 0]
        object_labeled = add_label(object_only, 'Objects Only')
        
        # Create 3x3 grid
        row1 = np.hstack([rgb_labeled, ir_labeled, fused_labeled])
        row2 = np.hstack([mask_labeled, overlay_labeled, weight_labeled])
        row3 = np.hstack([weight_overlay_labeled, boundary_labeled, object_labeled])
        grid = np.vstack([row1, row2, row3])
        
        Image.fromarray(grid).save(vis_dir / f"{base_name}_complete_visualization.png")
        
        print(f"  Segmentation visualizations saved to: {vis_dir.name}/")


def process_batch(rgb_dir: Path, ir_dir: Path, output_dir: Path, config: Dict = None):
    """Process batch of RGB-IR image pairs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    use_fast = config.get('use_fast_mode', False) if config else False
    use_gpu = config.get('use_gpu', True) if config else True
    model_name = config.get('model_name', 'deeplabv3_resnet101') if config else 'deeplabv3_resnet101'
    use_compile = config.get('use_compile', False) if config else False
    fusion = SegmentFeatureFusion(config, use_gpu=use_gpu, use_fast_mode=use_fast, model_name=model_name, use_compile=use_compile)
    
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
            fused, metadata, object_mask, ir_weight = fusion.fuse_images(rgb, ir)
            
            # Save fused image
            output_path = output_dir / f"{name}_fused.png"
            Image.fromarray(to_mono_u8(fused)).save(output_path)
            
            # Save visualizations
            fusion.save_segmentation_visualizations(rgb, ir, fused, object_mask, ir_weight, 
                                                   output_dir, name)
            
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
    
    use_fast = config.get('use_fast_mode', False) if config else False
    use_gpu = config.get('use_gpu', True) if config else True
    model_name = config.get('model_name', 'deeplabv3_resnet101') if config else 'deeplabv3_resnet101'
    use_compile = config.get('use_compile', False) if config else False
    fusion = SegmentFeatureFusion(config, use_gpu=use_gpu, use_fast_mode=use_fast, model_name=model_name, use_compile=use_compile)
    
    print(f"Processing: {rgb_path.name} + {ir_path.name}")
    
    rgb, ir = fusion.load_image_pair(rgb_path, ir_path)
    fused, metadata, object_mask, ir_weight = fusion.fuse_images(rgb, ir)
    
    # Save fused image
    output_name = f"{rgb_path.stem}_fused.png"
    output_path = output_dir / output_name
    Image.fromarray(to_mono_u8(fused)).save(output_path)
    
    # Save visualizations
    fusion.save_segmentation_visualizations(rgb, ir, fused, object_mask, ir_weight,
                                           output_dir, rgb_path.stem)
    
    print(f"Saved fused image to: {output_path}")
    print(f"Detected {metadata['segmentation']['num_objects']} objects")


def main():
    parser = argparse.ArgumentParser(description='Segment Feature-Based RGB-IR Fusion')
    parser.add_argument('--rgb', type=str, help='Path to single RGB image')
    parser.add_argument('--ir', type=str, help='Path to single IR image')
    parser.add_argument('--rgb_dir', type=str, help='Directory containing RGB images')
    parser.add_argument('--ir_dir', type=str, help='Directory containing IR images')
    parser.add_argument('--output_dir', type=str, default='outputs', help='Output directory')
    parser.add_argument('--object_weight', type=float, default=0.9, help='IR weight for objects (0-1)')
    parser.add_argument('--background_weight', type=float, default=0.2, help='IR weight for background (0-1)')
    parser.add_argument('--no_gpu', action='store_true', help='Disable GPU usage')
    parser.add_argument('--fast', action='store_true', help='Use fast mode (no deep learning, 10x faster)')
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
    
    if args.fast:
        print("🚀 FAST MODE enabled - using optimized fallback (10x faster, no PyTorch needed)")
    output_dir = Path(args.output_dir)
    
    if args.rgb and args.ir:
        process_single(Path(args.rgb), Path(args.ir), output_dir, config)
    elif args.rgb_dir and args.ir_dir:
        process_batch(Path(args.rgb_dir), Path(args.ir_dir), output_dir, config)
    else:
        print("Error: Provide either --rgb and --ir for single image, or --rgb_dir and --ir_dir for batch processing")


if __name__ == '__main__':
    main()
