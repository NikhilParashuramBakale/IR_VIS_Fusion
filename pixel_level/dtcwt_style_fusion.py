import cv2
import numpy as np
from ._shared import rgb_to_ycrcb, ycrcb_to_rgb


def fuse_dtcwt_improved(rgb, ir):
    """Improved DT-CWT with better filters"""
    Y, Cr, Cb = rgb_to_ycrcb(rgb)
    Ir = ir.astype(np.float32)
    
    pad = 12
    Yp = cv2.copyMakeBorder(Y, pad, pad, pad, pad, cv2.BORDER_REFLECT)
    Ip = cv2.copyMakeBorder(Ir, pad, pad, pad, pad, cv2.BORDER_REFLECT)
    
    # Simple approximation using Gaussian and Laplacian
    lowY = cv2.GaussianBlur(Yp, (5, 5), 1.0)
    lowI = cv2.GaussianBlur(Ip, (5, 5), 1.0)
    
    highY = Yp - lowY
    highI = Ip - lowI
    
    # Weighted fusion
    fused = (0.5*lowY + 0.5*lowI) + np.where(np.abs(highY) >= np.abs(highI), highY, highI)
    fused = fused[pad:-pad, pad:-pad]
    
    return ycrcb_to_rgb(np.clip(fused, 0, 255), Cr, Cb)
