import cv2
import numpy as np
from ._shared import rgb_to_ycrcb, ycrcb_to_rgb, pad_to_multiple, unpad


def fuse_laplacian_improved(rgb, ir, levels=5):
    """Improved Laplacian pyramid with more levels and better fusion"""
    Y, Cr, Cb = rgb_to_ycrcb(rgb)
    Ir = ir.astype(np.float32)
    
    mult = 2**levels
    Yp, orig = pad_to_multiple(Y, mult)
    Ip, _ = pad_to_multiple(Ir, mult)
    
    # Build Gaussian pyramids
    GY, GI = [Yp], [Ip]
    for _ in range(levels):
        GY.append(cv2.pyrDown(GY[-1]))
        GI.append(cv2.pyrDown(GI[-1]))
    
    # Build Laplacian pyramids
    LY, LI = [], []
    for i in range(levels):
        LY.append(GY[i] - cv2.pyrUp(GY[i+1], dstsize=GY[i].shape[::-1]))
        LI.append(GI[i] - cv2.pyrUp(GI[i+1], dstsize=GI[i].shape[::-1]))
    
    # Fusion with local energy-based weighting
    LF = []
    for ly, li in zip(LY, LI):
        # Calculate local variance as salience measure
        kernel_size = 5
        var_y = cv2.boxFilter(ly**2, -1, (kernel_size, kernel_size)) - \
                cv2.boxFilter(ly, -1, (kernel_size, kernel_size))**2
        var_i = cv2.boxFilter(li**2, -1, (kernel_size, kernel_size)) - \
                cv2.boxFilter(li, -1, (kernel_size, kernel_size))**2
        
        # Weighted fusion based on variance
        weight = var_i / (var_y + var_i + 1e-10)
        LF.append(weight * li + (1 - weight) * ly)
    
    # Weighted base
    low = 0.5*GY[-1] + 0.5*GI[-1]
    
    # Reconstruct
    curr = low
    for i in reversed(range(levels)):
        curr = cv2.pyrUp(curr, dstsize=LF[i].shape[::-1]) + LF[i]
    
    Yf = unpad(np.clip(curr, 0, 255), orig)
    return ycrcb_to_rgb(Yf, Cr, Cb)
