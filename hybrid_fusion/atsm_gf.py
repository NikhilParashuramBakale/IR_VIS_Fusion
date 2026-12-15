
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Parameters:
    scales: tuple[float, ...] = (1.0, 3.0, 7.0)
    guided_radius: int = 8
    guided_epsilon: float = 0.0025
    thermal_gain: float = 1.0
    visible_gain: float = 1.0

    def __post_init__(self):
        if len(self.scales) != 3 or not 0 < self.scales[0] < self.scales[1] < self.scales[2]:
            raise ValueError("Expected three strictly increasing positive scales")
        values = (*self.scales, self.guided_epsilon, self.thermal_gain, self.visible_gain)
        if self.guided_radius < 1 or not all(np.isfinite(v) and v > 0 for v in values):
            raise ValueError("Guidance and gains must be finite and positive")


def blur(image, sigma):
    return cv2.GaussianBlur(image, (0, 0), sigma, borderType=cv2.BORDER_REFLECT_101)


def decompose(image, scales):
    first, second, coarse = (blur(image, sigma) for sigma in scales)
    return coarse, (image - first, first - second, second - coarse)


def gradient(image):
    dx = cv2.Sobel(image, cv2.CV_32F, 1, 0, scale=0.125)
    dy = cv2.Sobel(image, cv2.CV_32F, 0, 1, scale=0.125)
    return cv2.magnitude(dx, dy)


def response(value, scale):
    return value / (value + scale)


def weights(thermal_evidence, visible_evidence, floor):
    return (floor + thermal_evidence) / (2 * floor + thermal_evidence + visible_evidence)


def fuse(visible, infrared, parameters=Parameters(), *, diagnostics=False):
    """Fuse registered 8-bit grayscale arrays using a fixed intensity range."""
    if (visible.ndim != 2 or visible.shape != infrared.shape or visible.size == 0
            or visible.dtype != np.uint8 or infrared.dtype != np.uint8):
        raise ValueError("Expected two nonempty, same-size uint8 grayscale images")
    vis = visible.astype(np.float32) / 255
    ir = infrared.astype(np.float32) / 255
    thermal_clean = blur(ir, 0.8)
    local3 = np.maximum(thermal_clean - blur(thermal_clean, 3), 0)
    local7 = np.maximum(thermal_clean - blur(thermal_clean, 7), 0)
    thermal_boundary = response(gradient(thermal_clean), 0.035)
    saliency = response(0.55 * local3 + 0.45 * local7, 0.035)
    saliency *= 0.7 + 0.3 * thermal_boundary

    illumination = blur(vis, 4)
    exposure = np.clip((illumination - 0.035) / 0.21, 0, 1)
    exposure *= np.clip((0.995 - illumination) / 0.16, 0, 1)
    contrast = np.sqrt(np.maximum(blur(vis * vis, 3) - blur(vis, 3) ** 2, 0))
    vis_structure = 0.55 * response(gradient(blur(vis, 0.65)), 0.035) + 0.45 * response(contrast, 0.055)
    reliability = exposure * vis_structure

    thermal = parameters.thermal_gain * (0.85 * saliency + 0.10 * (1 - exposure) * thermal_boundary)
    visible_score = parameters.visible_gain * 0.75 * reliability
    raw = weights(thermal, visible_score, 0.20)
    guide = cv2.merge((blur(ir, 0.65), blur(vis, 0.65), illumination))
    base_weight = cv2.ximgproc.guidedFilter(
        guide, raw, parameters.guided_radius, parameters.guided_epsilon
    )
    base_weight = np.clip(base_weight, 0.08, 0.92)
    ir_base, ir_bands = decompose(ir, parameters.scales)
    vis_base, vis_bands = decompose(vis, parameters.scales)
    base = base_weight * ir_base + (1 - base_weight) * vis_base

    detail_results = []
    detail_weights = []
    for scale, ir_band, vis_band in zip(parameters.scales, ir_bands, vis_bands):
        radius = max(1, round(2 * scale))
        ir_energy = response(blur(np.abs(ir_band), scale), 0.025)
        vis_energy = response(blur(np.abs(vis_band), scale), 0.025)
        ir_score = thermal + 0.35 * ir_energy * (0.45 + 0.55 * saliency)
        vis_score = visible_score + 0.40 * vis_energy * exposure
        detail_weight = cv2.ximgproc.guidedFilter(
            guide, weights(ir_score, vis_score, 0.20), radius, parameters.guided_epsilon
        )
        detail_weight = np.clip(0.75 * detail_weight + 0.25 * base_weight, 0.08, 0.92)
        detail_results.append(detail_weight * ir_band + (1 - detail_weight) * vis_band)
        if diagnostics:
            detail_weights.append(detail_weight)

    result = np.rint(255 * np.clip(base + sum(detail_results), 0, 1)).astype(np.uint8)
    if not diagnostics:
        return result
    return result, {
        "thermal_saliency": saliency, "visible_reliability": reliability,
        "raw_ir_weight": raw, "refined_ir_weight": base_weight,
        "base": base, "details": detail_results, "detail_weights": detail_weights,
    }


def validate():
    random = np.random.default_rng(22).integers(0, 256, (61, 75), dtype=np.uint8)
    flat = np.full_like(random, 108)
    data = random.astype(np.float32) / 255
    base, bands = decompose(data, Parameters().scales)
    np.testing.assert_allclose(base + sum(bands), data, atol=2e-7)
    output, maps = fuse(random, flat, diagnostics=True)
    np.testing.assert_array_equal(fuse(random, random), random)
    np.testing.assert_array_equal(fuse(flat, flat), flat)
    assert output.shape == random.shape and output.dtype == np.uint8
    for weight in [maps["refined_ir_weight"], *maps["detail_weights"]]:
        assert np.isfinite(weight).all() and weight.min() >= 0.0799 and weight.max() <= 0.9201
        np.testing.assert_allclose(weight + (1 - weight), 1)
    try:
        fuse(random, flat[:, :-1])
    except ValueError:
        pass
    else:
        raise AssertionError("Fusion accepted different image sizes")
