import os

import cv2
import numpy as np
import torch
from ultralytics import YOLO

def load_rgb(path: str) -> np.ndarray:
    """Load image as uint8 BGR (OpenCV native). Raises if missing."""
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return img                          # BGR uint8, H×W×3

def load_gray_f32(path: str) -> np.ndarray:
    """Load image as float32 [0,1] grayscale."""
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = img.astype(np.float32)
    mn, mx = img.min(), img.max()
    if mx > mn:
        img = (img - mn) / (mx - mn)
    return img                          # float32, H×W, [0,1]

def bgr_to_gray_f32(bgr: np.ndarray) -> np.ndarray:
    """Convert uint8 BGR → float32 [0,1] gray."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return gray.astype(np.float32) / 255.0

def gray_to_bgr_u8(gray: np.ndarray) -> np.ndarray:
    """Convert float32 [0,1] gray → uint8 BGR (for YOLO)."""
    g8 = np.clip(gray * 255.0, 0, 255).astype(np.uint8)
    return cv2.cvtColor(g8, cv2.COLOR_GRAY2BGR)

def save_gray(path: str, img: np.ndarray) -> None:
    """Save float32 [0,1] array as 8-bit PNG/JPG."""
    out = np.clip(img * 255.0, 0, 255).astype(np.uint8)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    cv2.imwrite(path, out)

def resize_to_match(target: np.ndarray, source: np.ndarray) -> np.ndarray:
    """Resize `source` to match `target` spatial dimensions (H, W)."""
    th, tw = target.shape[:2]
    sh, sw = source.shape[:2]
    if (sh, sw) != (th, tw):
        source = cv2.resize(source, (tw, th), interpolation=cv2.INTER_LINEAR)
    return source

def build_yolo_mask(bgr_img: np.ndarray,
                    model_name: str = "yolov8n-seg.pt",
                    conf_threshold: float = 0.25,
                    iou_threshold: float = 0.45,
                    use_gpu: bool = True) -> np.ndarray:
    """
    Run YOLOv8 segmentation on a BGR uint8 image.

    Returns
    -------
    mask : np.ndarray, float32, H×W, values in [0, 1]
        1.0 = salient (any detected object), 0.0 = background.
        If YOLO detects nothing, returns an all-zero mask.

    Model
    -----
    yolov8n-seg.pt  (~6 MB) — nano, fastest, good enough for mask generation.
    Downloaded automatically on first run to ~/.cache/ultralytics/
    Swap for yolov8s-seg.pt / yolov8m-seg.pt for better recall on small objects.
    """
    device = "cuda" if (use_gpu and torch.cuda.is_available()) else "cpu"
    print(f"  YOLO device         : {device.upper()}"
          + (f"  [{torch.cuda.get_device_name(0)}]" if device == "cuda" else ""))

    model = YOLO(model_name)            # auto-downloads on first call

    h, w  = bgr_img.shape[:2]
    mask  = np.zeros((h, w), dtype=np.float32)

    results = model.predict(
        source=bgr_img,
        conf=conf_threshold,
        iou=iou_threshold,
        device=device,
        verbose=False,
    )

    result = results[0]                 # single image → first result

    n_detected = 0
    if result.masks is not None:
        segs = result.masks.data        # tensor: (N, H', W')  values {0,1}
        for seg in segs:
            seg_np = seg.cpu().numpy().astype(np.float32)   # H'×W'
            # Resize segmentation mask back to original image resolution
            seg_resized = cv2.resize(seg_np, (w, h), interpolation=cv2.INTER_LINEAR)
            mask = np.maximum(mask, seg_resized)             # union of all segments
            n_detected += 1

    # Binarise (threshold at 0.5 after resize smoothing)
    mask = (mask >= 0.5).astype(np.float32)

    print(f"  YOLO detections     : {n_detected} object(s)")
    if n_detected == 0:
        print("  [WARNING] No objects detected — mask will be all-zero.")
        print("            Try lowering --conf (e.g. --conf 0.15) or use a larger model.")

    return mask                         # float32, H×W, {0.0, 1.0}

def refine_mask_guided_filter(mask: np.ndarray,
                               guidance: np.ndarray,
                               radius: int = 16,
                               eps: float = 1e-2) -> np.ndarray:
    """
    Refine a binary mask using the Guided Filter with the IR image as guidance.

    Why Guided Filter?
    ------------------
    GrabCut / YOLO masks often have jagged edges that don't align with real
    object boundaries in the infrared image. The Guided Filter smooths the
    mask while *preserving edges that exist in the guidance image* (IR here).
    Result: soft mask whose transitions align with thermal contours.

    Parameters
    ----------
    mask     : float32 H×W, values {0, 1}  — raw YOLO mask
    guidance : float32 H×W, [0,1]          — IR image used as structural guide
    radius   : spatial neighbourhood radius (larger → smoother)
    eps      : regularisation (smaller → sharper edge-preservation)

    Returns
    -------
    refined  : float32 H×W, [0,1]  — soft, edge-aligned mask
    """
    # cv2.ximgproc.guidedFilter expects uint8 or float32 inputs [0,255] or [0,1]
    # We keep everything in float32 [0,1] — guidedFilter accepts it fine.
    mask_f   = mask.astype(np.float32)
    guide_f  = guidance.astype(np.float32)

    # guidedFilter(guide, src, radius, eps, dDepth=-1)
    refined = cv2.ximgproc.guidedFilter(
        guide=guide_f,
        src=mask_f,
        radius=radius,
        eps=eps,
        dDepth=-1          # keep same depth as src
    )

    # Clip to [0,1] (filter can produce tiny overshoots)
    refined = np.clip(refined, 0.0, 1.0)
    return refined.astype(np.float32)

def region_adaptive_fuse(vis_gray: np.ndarray,
                          ir_gray: np.ndarray,
                          soft_mask: np.ndarray,
                          alpha: float = 0.6) -> np.ndarray:
    """
    Fuse visible-gray and IR images using a soft region-adaptive mask.

    Fusion rules
    ------------
    Salient pixels  (soft_mask → 1):
        fused = α * IR  +  (1-α) * visible
        Higher α → more thermal info; lower α → more visible texture.
        Default α=0.6 gives slight thermal emphasis.

    Background pixels (soft_mask → 0):
        fused = visible
        Keeps background close to RGB appearance.

    The soft mask interpolates smoothly between these two rules:
        fused = mask * [α*IR + (1-α)*vis]  +  (1-mask) * [0.5*IR + 0.5*vis]

    Parameters
    ----------
    vis_gray  : float32 H×W [0,1]  — visible image (already grayscale)
    ir_gray   : float32 H×W [0,1]  — infrared image
    soft_mask : float32 H×W [0,1]  — refined soft mask (1=salient, 0=bg)
    alpha     : float [0,1]         — IR weight in salient region

    Returns
    -------
    fused : float32 H×W [0,1]
    """
    m   = soft_mask
    m1  = 1.0 - m

    # Salient-region blend
    salient_blend = alpha * ir_gray + (1.0 - alpha) * vis_gray

    # Background blend
    bg_blend = vis_gray

    fused = m * salient_blend + m1 * bg_blend
    return np.clip(fused, 0.0, 1.0).astype(np.float32)
