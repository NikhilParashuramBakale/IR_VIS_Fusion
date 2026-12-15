import cv2
import numpy as np


def rgb_to_ycrcb(rgb_bgr):
    ycrcb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2YCrCb)
    Y, Cr, Cb = cv2.split(ycrcb)
    return Y.astype(np.float32), Cr, Cb

def ycrcb_to_rgb(Y, Cr, Cb):
    merged = cv2.merge([Y.clip(0, 255).astype(np.uint8), Cr, Cb])
    return cv2.cvtColor(merged, cv2.COLOR_YCrCb2BGR)

def to_monochrome(img):
    """Convert image to monochrome (grayscale)"""
    if len(img.shape) == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img

def pad_to_multiple(img, multiple):
    h, w = img.shape[:2]
    new_h = ((h + multiple - 1) // multiple) * multiple
    new_w = ((w + multiple - 1) // multiple) * multiple
    pad_h = new_h - h
    pad_w = new_w - w
    padded = cv2.copyMakeBorder(img, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT)
    return padded, (h, w)

def unpad(img, orig):
    h, w = orig
    return img[:h, :w]
