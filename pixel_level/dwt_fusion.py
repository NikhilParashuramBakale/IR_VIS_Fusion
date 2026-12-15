import pywt
import numpy as np
from ._shared import rgb_to_ycrcb, ycrcb_to_rgb, pad_to_multiple, unpad


def fuse_dwt_improved(rgb, ir, wavelet='db4', level=3):
    """Improved DWT fusion with better wavelet and adaptive fusion"""
    Y, Cr, Cb = rgb_to_ycrcb(rgb)
    Ir = ir.astype(np.float32)
    
    mult = 2**level
    Yp, orig = pad_to_multiple(Y, mult)
    Irp, _ = pad_to_multiple(Ir, mult)
    
    coeff_Y = pywt.wavedec2(Yp, wavelet, level=level)
    coeff_I = pywt.wavedec2(Irp, wavelet, level=level)
    
    # Use weighted average for approximation coefficients
    fused = [0.6*coeff_Y[0] + 0.4*coeff_I[0]]
    
    # Max absolute value selection for detail coefficients
    for (cHY, cVY, cDY), (cHI, cVI, cDI) in zip(coeff_Y[1:], coeff_I[1:]):
        fused.append((
            np.where(np.abs(cHY) >= np.abs(cHI), cHY, cHI),
            np.where(np.abs(cVY) >= np.abs(cVI), cVY, cVI),
            np.where(np.abs(cDY) >= np.abs(cDI), cDY, cDI),
        ))
    
    Yf_p = pywt.waverec2(fused, wavelet)
    Yf = unpad(np.clip(Yf_p, 0, 255), orig)
    
    return ycrcb_to_rgb(Yf, Cr, Cb)
