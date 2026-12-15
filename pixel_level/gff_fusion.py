import cv2
import numpy as np
from ._shared import rgb_to_ycrcb, ycrcb_to_rgb


def fuse_gff_improved(rgb, ir, *, backend="auto"):
    """Improved Guided Filter Fusion with better parameters"""
    Y, Cr, Cb = rgb_to_ycrcb(rgb)
    Ir = ir.astype(np.float32)
    
    if backend not in {"auto", "bilateral"}:
        raise ValueError("GFF backend must be auto or bilateral")
    # The explicit option selects the original fallback on contrib-enabled installs.
    guided = getattr(getattr(cv2, "ximgproc", None), "guidedFilter", None)
    if backend == "auto" and guided is not None:
        r = 16
        eps = 0.01
        
        baseY = guided(Y.astype(np.float32), Y.astype(np.float32), r, eps)
        baseI = guided(Ir, Ir, r, eps)
    else:
        baseY = cv2.bilateralFilter(Y.astype(np.float32), 9, 75, 75)
        baseI = cv2.bilateralFilter(Ir.astype(np.float32), 9, 75, 75)
    
    detY = Y - baseY
    detI = Ir - baseI
    
    # Adaptive fusion based on detail strength
    detail_strength_Y = np.abs(detY)
    detail_strength_I = np.abs(detI)
    
    weight = detail_strength_I / (detail_strength_Y + detail_strength_I + 1e-10)
    
    baseF = 0.5 * baseY + 0.5 * baseI
    detF = weight * detI + (1 - weight) * detY
    
    Yf = np.clip(baseF + detF, 0, 255).astype(np.uint8)
    return ycrcb_to_rgb(Yf, Cr, Cb)
