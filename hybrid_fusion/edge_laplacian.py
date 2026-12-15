from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

try:
    import cupy as cp
except ImportError:
    cp = None

def normalize01(arr: np.ndarray) -> np.ndarray:
    mn = float(arr.min())
    mx = float(arr.max())
    if mx - mn < 1e-8:
        return np.zeros_like(arr, dtype=np.float32)
    return ((arr - mn) / (mx - mn)).astype(np.float32)

def to_gray_u8(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img.astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.uint8)

class EdgeFeatureFusionGray:
    def __init__(self, config: Optional[Dict] = None, use_gpu: bool = True, gpu_backend: str = "auto"):
        self.config = config or {
            "sobel_ksize": 3,
            "canny_low": 50,
            "canny_high": 150,
            "gaussian_blur": 5,
            "edge_weight": 0.8,
            "detail_gain": 0.35,
            "contrast_enhance": False,
        }
        self.use_gpu_requested = bool(use_gpu)
        self.gpu_backend = self._resolve_gpu_backend(gpu_backend)
        self.use_gpu = self.gpu_backend != "cpu"
        self._gpu_fallback_warned = False

    def _resolve_gpu_backend(self, gpu_backend: str) -> str:
        backend = (gpu_backend or "auto").lower()
        if not self.use_gpu_requested:
            return "cpu"

        cuda_device_count = 0
        if hasattr(cv2, "cuda") and hasattr(cv2.cuda, "getCudaEnabledDeviceCount"):
            try:
                cuda_device_count = int(cv2.cuda.getCudaEnabledDeviceCount())
            except Exception:
                cuda_device_count = 0

        if backend in {"auto", "opencv", "opencv_cuda"} and cuda_device_count > 0:
            return "opencv_cuda"

        if backend in {"auto", "cupy"} and cp is not None:
            return "cupy"

        return "cpu"

    @staticmethod
    def _gpu_kernel_size(value: int, max_supported: int = 7) -> int:
        k = max(1, int(value))
        if k % 2 == 0:
            k += 1
        return min(k, max_supported)

    def load_pair(self, rgb_path: Path, ir_path: Path) -> Tuple[np.ndarray, np.ndarray]:
        rgb = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
        ir = cv2.imread(str(ir_path), cv2.IMREAD_GRAYSCALE)
        if rgb is None:
            raise FileNotFoundError(f"Cannot read RGB: {rgb_path}")
        if ir is None:
            raise FileNotFoundError(f"Cannot read IR: {ir_path}")

        rgb_g = to_gray_u8(rgb)
        if rgb_g.shape != ir.shape:
            ir = cv2.resize(ir, (rgb_g.shape[1], rgb_g.shape[0]), interpolation=cv2.INTER_LINEAR)
        return rgb_g, ir

    def extract_edges(self, gray: np.ndarray) -> Dict[str, np.ndarray]:
        if self.gpu_backend == "opencv_cuda":
            try:
                return self._extract_edges_cuda(gray)
            except Exception as ex:
                if not self._gpu_fallback_warned:
                    print(f"[WARN] GPU edge path failed, falling back to CPU: {ex}")
                    self._gpu_fallback_warned = True
                self.gpu_backend = "cpu"
                self.use_gpu = False

        if self.gpu_backend == "cupy":
            try:
                return self._extract_edges_cupy(gray)
            except Exception as ex:
                if not self._gpu_fallback_warned:
                    print(f"[WARN] CuPy edge path failed, falling back to CPU: {ex}")
                    self._gpu_fallback_warned = True
                self.gpu_backend = "cpu"
                self.use_gpu = False

        return self._extract_edges_cpu(gray)

    def _extract_edges_cpu(self, gray: np.ndarray) -> Dict[str, np.ndarray]:
        k_blur = int(self.config["gaussian_blur"])
        if k_blur > 0:
            if k_blur % 2 == 0:
                k_blur += 1
            gray = cv2.GaussianBlur(gray, (k_blur, k_blur), 0)

        ksize = int(self.config["sobel_ksize"])
        sx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=ksize)
        sy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=ksize)
        sobel_mag = normalize01(np.sqrt(sx * sx + sy * sy))

        canny = cv2.Canny(gray, int(self.config["canny_low"]), int(self.config["canny_high"])).astype(np.float32) / 255.0
        lap = normalize01(np.abs(cv2.Laplacian(gray, cv2.CV_32F)))

        combined = normalize01(0.45 * sobel_mag + 0.25 * canny + 0.30 * lap)
        return {"sobel": sobel_mag, "canny": canny, "laplacian": lap, "combined": combined}

    def _extract_edges_cupy(self, gray: np.ndarray) -> Dict[str, np.ndarray]:
        if cp is None:
            raise RuntimeError("CuPy is not available")

        gray_f = gray.astype(np.float32)
        gray_gpu = cp.asarray(gray_f)

        k_blur = int(self.config["gaussian_blur"])
        if k_blur > 0:
            if k_blur % 2 == 0:
                k_blur += 1
            from cupyx.scipy.ndimage import gaussian_filter  # type: ignore[import-not-found]

            gray_gpu = gaussian_filter(gray_gpu, sigma=max(0.1, k_blur / 3.0))

        sobel_x = cp.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=cp.float32)
        sobel_y = cp.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=cp.float32)
        from cupyx.scipy.ndimage import correlate, laplace  # type: ignore[import-not-found]

        sx = correlate(gray_gpu, sobel_x, mode="nearest")
        sy = correlate(gray_gpu, sobel_y, mode="nearest")
        sobel_mag = normalize01(cp.asnumpy(cp.sqrt(sx * sx + sy * sy)))

        canny = cv2.Canny(gray_f.astype(np.uint8), int(self.config["canny_low"]), int(self.config["canny_high"]))
        canny = canny.astype(np.float32) / 255.0

        lap = normalize01(np.abs(cp.asnumpy(laplace(gray_gpu))))

        combined = normalize01(0.45 * sobel_mag + 0.25 * canny + 0.30 * lap)
        return {"sobel": sobel_mag, "canny": canny, "laplacian": lap, "combined": combined}

    def _extract_edges_cuda(self, gray: np.ndarray) -> Dict[str, np.ndarray]:
        gray = np.ascontiguousarray(gray)
        cuda_mod = getattr(cv2, "cuda", None)
        gpu_mat_ctor = getattr(cv2, "cuda_GpuMat", None)
        if cuda_mod is None or gpu_mat_ctor is None:
            raise RuntimeError("OpenCV CUDA support is not available")

        gpu_gray = gpu_mat_ctor()
        gpu_gray.upload(gray)

        k_blur = int(self.config["gaussian_blur"])
        if k_blur > 0:
            if k_blur % 2 == 0:
                k_blur += 1
            blur_filter_factory = getattr(cuda_mod, "createGaussianFilter", None)
            if blur_filter_factory is None:
                raise RuntimeError("OpenCV CUDA Gaussian filter is not available")
            blur_filter = blur_filter_factory(cv2.CV_8UC1, cv2.CV_8UC1, (k_blur, k_blur), 0)
            gpu_gray = blur_filter.apply(gpu_gray)

        sobel_ksize = self._gpu_kernel_size(int(self.config["sobel_ksize"]))
        sobel_factory = getattr(cuda_mod, "createSobelFilter", None)
        if sobel_factory is None:
            raise RuntimeError("OpenCV CUDA Sobel filter is not available")
        sobel_x_filter = sobel_factory(cv2.CV_8UC1, cv2.CV_32F, 1, 0, sobel_ksize)
        sobel_y_filter = sobel_factory(cv2.CV_8UC1, cv2.CV_32F, 0, 1, sobel_ksize)
        sx = sobel_x_filter.apply(gpu_gray).download()
        sy = sobel_y_filter.apply(gpu_gray).download()
        sobel_mag = normalize01(np.sqrt(sx * sx + sy * sy))

        try:
            canny_factory = getattr(cuda_mod, "createCannyEdgeDetector", None)
            if canny_factory is None:
                raise RuntimeError("OpenCV CUDA Canny detector is not available")
            canny_detector = canny_factory(int(self.config["canny_low"]), int(self.config["canny_high"]))
            canny = canny_detector.detect(gpu_gray).download().astype(np.float32) / 255.0
        except Exception:
            canny = cv2.Canny(gpu_gray.download(), int(self.config["canny_low"]), int(self.config["canny_high"]))
            canny = canny.astype(np.float32) / 255.0

        lap_factory = getattr(cuda_mod, "createLaplacianFilter", None)
        if lap_factory is None:
            raise RuntimeError("OpenCV CUDA Laplacian filter is not available")
        lap_filter = lap_factory(cv2.CV_8UC1, cv2.CV_32F, sobel_ksize)
        lap = lap_filter.apply(gpu_gray).download()
        lap = normalize01(np.abs(lap))

        combined = normalize01(0.45 * sobel_mag + 0.25 * canny + 0.30 * lap)
        return {"sobel": sobel_mag, "canny": canny, "laplacian": lap, "combined": combined}

    def compute_ir_weight(self, rgb_edges: Dict[str, np.ndarray], ir_edges: Dict[str, np.ndarray]) -> np.ndarray:
        r = cv2.GaussianBlur(rgb_edges["combined"], (7, 7), 0)
        t = cv2.GaussianBlur(ir_edges["combined"], (7, 7), 0)
        base = t / (r + t + 1e-6)
        w = np.clip(base * float(self.config["edge_weight"]), 0.0, 1.0)
        return w.astype(np.float32)

    def fuse(self, rgb_gray_u8: np.ndarray, ir_u8: np.ndarray) -> Tuple[np.ndarray, Dict, Dict]:
        rgb_f = rgb_gray_u8.astype(np.float32) / 255.0
        ir_f = ir_u8.astype(np.float32) / 255.0

        rgb_edges = self.extract_edges(rgb_gray_u8)
        ir_edges = self.extract_edges(ir_u8)
        ir_w = self.compute_ir_weight(rgb_edges, ir_edges)
        rgb_w = 1.0 - ir_w

        base = rgb_w * rgb_f + ir_w * ir_f
        edge_detail = 0.5 * (rgb_edges["combined"] + ir_edges["combined"])
        fused = base + float(self.config["detail_gain"]) * (edge_detail - cv2.GaussianBlur(edge_detail, (0, 0), 1.2))
        fused = np.clip(fused, 0.0, 1.0)

        if self.config.get("contrast_enhance", True):
            u8 = (fused * 255.0).astype(np.uint8)
            mn = float(u8.min())
            mx = float(u8.max())
            if mx > mn:
                u8 = ((u8.astype(np.float32) - mn) * (255.0 / (mx - mn))).astype(np.uint8)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            u8 = clahe.apply(u8)
            fused = u8.astype(np.float32) / 255.0

        out_u8 = (fused * 255.0).astype(np.uint8)
        meta = {
            "rgb_edge_strength": float(rgb_edges["combined"].mean()),
            "ir_edge_strength": float(ir_edges["combined"].mean()),
            "avg_ir_weight": float(ir_w.mean()),
            "config": self.config,
        }
        debug = {
            "rgb_gray": rgb_gray_u8,
            "ir_gray": ir_u8,
            "rgb_edges": rgb_edges,
            "ir_edges": ir_edges,
            "ir_weight": ir_w,
            "edge_detail": edge_detail,
            "fused_float": fused,
        }
        return out_u8, meta, debug

    def adjust_for_mode(self, mode: str, rgb_gray_u8: Optional[np.ndarray] = None):
        """Adjusts configuration based on day/night mode."""
        final_mode = mode
        if mode == "auto" and rgb_gray_u8 is not None:
            avg_brightness = float(rgb_gray_u8.mean())
            # If average brightness is below 50 (out of 255), assume night
            final_mode = "night" if avg_brightness < 50 else "day"
        
        if final_mode == "night":
            self.config["edge_weight"] = 0.95
            self.config["detail_gain"] = 0.50
            self.config["contrast_enhance"] = False
        else: # day
            self.config["edge_weight"] = 0.65
            self.config["detail_gain"] = 0.30
            self.config["contrast_enhance"] = False
            
        return final_mode
