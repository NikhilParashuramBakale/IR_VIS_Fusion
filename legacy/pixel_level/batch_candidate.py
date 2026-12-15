"""Pixel-level fusion methods extracted from final_fusion.py."""

from __future__ import annotations

import cv2
import numpy as np
import pywt


def rgb_to_ycrcb(rgb_bgr: np.ndarray):
    ycrcb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = cv2.split(ycrcb)
    return y.astype(np.float32), cr, cb


def ycrcb_to_rgb(y: np.ndarray, cr: np.ndarray, cb: np.ndarray) -> np.ndarray:
    merged = cv2.merge([y.clip(0, 255).astype(np.uint8), cr, cb])
    return cv2.cvtColor(merged, cv2.COLOR_YCrCb2BGR)


def to_mono_u8(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img.astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.uint8)


def pad_to_multiple(img: np.ndarray, multiple: int):
    h, w = img.shape[:2]
    new_h = ((h + multiple - 1) // multiple) * multiple
    new_w = ((w + multiple - 1) // multiple) * multiple
    pad_h = new_h - h
    pad_w = new_w - w
    padded = cv2.copyMakeBorder(img, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT)
    return padded, (h, w)


def unpad(img: np.ndarray, orig_hw):
    h, w = orig_hw
    return img[:h, :w]


def fuse_dwt_improved(rgb: np.ndarray, ir: np.ndarray, wavelet: str = "db4", level: int = 3) -> np.ndarray:
    y, cr, cb = rgb_to_ycrcb(rgb)
    irf = ir.astype(np.float32)

    mult = 2**level
    yp, orig = pad_to_multiple(y, mult)
    irp, _ = pad_to_multiple(irf, mult)

    coeff_y = pywt.wavedec2(yp, wavelet, level=level)
    coeff_i = pywt.wavedec2(irp, wavelet, level=level)

    fused = [0.6 * coeff_y[0] + 0.4 * coeff_i[0]]
    for (c_hy, c_vy, c_dy), (c_hi, c_vi, c_di) in zip(coeff_y[1:], coeff_i[1:]):
        fused.append(
            (
                np.where(np.abs(c_hy) >= np.abs(c_hi), c_hy, c_hi),
                np.where(np.abs(c_vy) >= np.abs(c_vi), c_vy, c_vi),
                np.where(np.abs(c_dy) >= np.abs(c_di), c_dy, c_di),
            )
        )

    yf_p = pywt.waverec2(fused, wavelet)
    yf = unpad(np.clip(yf_p, 0, 255), orig)
    return ycrcb_to_rgb(yf, cr, cb)


def fuse_dtcwt_improved(rgb: np.ndarray, ir: np.ndarray) -> np.ndarray:
    y, cr, cb = rgb_to_ycrcb(rgb)
    irf = ir.astype(np.float32)

    pad = 12
    yp = cv2.copyMakeBorder(y, pad, pad, pad, pad, cv2.BORDER_REFLECT)
    ip = cv2.copyMakeBorder(irf, pad, pad, pad, pad, cv2.BORDER_REFLECT)

    low_y = cv2.GaussianBlur(yp, (5, 5), 1.0)
    low_i = cv2.GaussianBlur(ip, (5, 5), 1.0)

    high_y = yp - low_y
    high_i = ip - low_i

    fused = (0.5 * low_y + 0.5 * low_i) + np.where(np.abs(high_y) >= np.abs(high_i), high_y, high_i)
    fused = fused[pad:-pad, pad:-pad]

    return ycrcb_to_rgb(np.clip(fused, 0, 255), cr, cb)


def fuse_laplacian_improved(rgb: np.ndarray, ir: np.ndarray, levels: int = 5) -> np.ndarray:
    y, cr, cb = rgb_to_ycrcb(rgb)
    irf = ir.astype(np.float32)

    mult = 2**levels
    yp, orig = pad_to_multiple(y, mult)
    ip, _ = pad_to_multiple(irf, mult)

    gy, gi = [yp], [ip]
    for _ in range(levels):
        gy.append(cv2.pyrDown(gy[-1]))
        gi.append(cv2.pyrDown(gi[-1]))

    ly, li = [], []
    for i in range(levels):
        ly.append(gy[i] - cv2.pyrUp(gy[i + 1], dstsize=gy[i].shape[::-1]))
        li.append(gi[i] - cv2.pyrUp(gi[i + 1], dstsize=gi[i].shape[::-1]))

    lf = []
    for ly_i, li_i in zip(ly, li):
        kernel = (5, 5)
        var_y = cv2.boxFilter(ly_i**2, -1, kernel) - cv2.boxFilter(ly_i, -1, kernel) ** 2
        var_i = cv2.boxFilter(li_i**2, -1, kernel) - cv2.boxFilter(li_i, -1, kernel) ** 2
        weight = var_i / (var_y + var_i + 1e-10)
        lf.append(weight * li_i + (1 - weight) * ly_i)

    low = 0.5 * gy[-1] + 0.5 * gi[-1]
    curr = low
    for i in reversed(range(levels)):
        curr = cv2.pyrUp(curr, dstsize=lf[i].shape[::-1]) + lf[i]

    yf = unpad(np.clip(curr, 0, 255), orig)
    return ycrcb_to_rgb(yf, cr, cb)


def fuse_gff_improved(rgb: np.ndarray, ir: np.ndarray) -> np.ndarray:
    y, cr, cb = rgb_to_ycrcb(rgb)
    irf = ir.astype(np.float32)

    try:
        r = 16
        eps = 0.01
        base_y = cv2.ximgproc.guidedFilter(y.astype(np.float32), y.astype(np.float32), r, eps)
        base_i = cv2.ximgproc.guidedFilter(irf, irf, r, eps)
    except AttributeError:
        base_y = cv2.bilateralFilter(y.astype(np.float32), 9, 75, 75)
        base_i = cv2.bilateralFilter(irf.astype(np.float32), 9, 75, 75)

    det_y = y - base_y
    det_i = irf - base_i

    strength_y = np.abs(det_y)
    strength_i = np.abs(det_i)
    weight = strength_i / (strength_y + strength_i + 1e-10)

    base_f = 0.5 * base_y + 0.5 * base_i
    det_f = weight * det_i + (1 - weight) * det_y

    yf = np.clip(base_f + det_f, 0, 255).astype(np.uint8)
    return ycrcb_to_rgb(yf, cr, cb)


PIXEL_TECHNIQUES = {
    "dwt": fuse_dwt_improved,
    "dtcwt": fuse_dtcwt_improved,
    "laplacian": fuse_laplacian_improved,
    "gff": fuse_gff_improved,
}
