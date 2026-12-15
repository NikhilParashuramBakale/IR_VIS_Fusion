
import csv
from concurrent.futures import ThreadPoolExecutor
from io import StringIO

import cv2
import numpy as np
import pandas as pd
from scipy.special import expit

from .common import CONFIG, DATASETS, FUSION, METHODS, RESULT, ROOT, digest, image, method_path, stamp, write_text

OUTPUT = RESULT / "Fusion_Metrics"
METRICS = ("SSIM_VIS", "SSIM_IR", "SSIM_AVG", "MI_VIS", "MI_IR", "MI_TOTAL", "Q_ABF", "EN",
           "SF", "AG", "SD", "VIFp_VIS", "VIFp_IR", "VIFp_AVG", "HIST_INTERSECTION", "BC", "BD")


def rows_csv(path, rows):
    buffer = StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    write_text(path, buffer.getvalue())


def probabilities(gray):
    return np.bincount(gray.ravel(), minlength=256) / gray.size


def entropy(prob):
    nonzero = prob[prob > 0]
    return float(-np.dot(nonzero, np.log2(nonzero)))


def mutual_information(source, fused, source_entropy, fused_entropy):
    joint = np.bincount((source.astype(np.int32) * 256 + fused).ravel(), minlength=65536) / source.size
    return max(0.0, source_entropy + fused_entropy - entropy(joint))


def ssim_state(x):
    mean = cv2.blur(x, (7, 7))
    variance = (cv2.blur(x * x, (7, 7)) - mean**2) * (49 / 48)
    return mean, variance


def ssim(x, y, state_x, state_y):
    mean_x, var_x = state_x
    mean_y, var_y = state_y
    cov = (cv2.blur(x * y, (7, 7)) - mean_x * mean_y) * (49 / 48)
    similarity = ((2 * mean_x * mean_y + 0.01**2) * (2 * cov + 0.03**2)
                  / ((mean_x**2 + mean_y**2 + 0.01**2) * (var_x + var_y + 0.03**2)))
    return float(similarity[3:-3, 3:-3].mean(dtype=np.float64))


def edges(image):
    dx = cv2.Sobel(image, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(image, cv2.CV_32F, 0, 1)
    return cv2.magnitude(dx, dy), np.arctan2(dy, dx)


def edge_terms(src, output):
    magnitude, angle = src
    fused_mag, fused_angle = output
    ratio = np.minimum(magnitude, fused_mag) / np.maximum(np.maximum(magnitude, fused_mag), 1e-12)
    delta = np.abs(angle - fused_angle) % np.pi
    agreement = 1 - 2 * np.minimum(delta, np.pi - delta) / np.pi
    q = 0.9994 * expit(15 * (ratio - 0.5)) * 0.9879 * expit(22 * (agreement - 0.8))
    q = np.where(fused_mag > 1e-12, q, 0)
    return float(np.sum(q * magnitude, dtype=np.float64)), float(np.sum(magnitude, dtype=np.float64))


def qabf(vis_edges, ir_edges, fused_edges):
    score_vis, weight_vis = edge_terms(vis_edges, fused_edges)
    score_ir, weight_ir = edge_terms(ir_edges, fused_edges)
    denominator = weight_vis + weight_ir
    return (score_vis + score_ir) / denominator if denominator else 0.0


def vif_pyramid(x):
    for level in range(4):
        width = 2 ** (4 - level) + 1
        sigma = width / 5
        def local(a):
            return cv2.GaussianBlur(a, (width, width), sigma)
        if level:
            pad = width // 2
            x = local(x)[pad:-pad:2, pad:-pad:2].copy()
        p = width // 2
        valid = np.s_[p:-p, p:-p]
        mean = local(x)[valid]
        var = np.maximum(local(x * x)[valid] - mean * mean, 0)
        yield x, mean, var, width


def vifp(source, fused):
    signal = reference = 0.0
    for (x, mx, vx, width), (y, my, vy, _) in zip(source, fused, strict=True):
        p = width // 2
        cov = cv2.GaussianBlur(x * y, (width, width), width / 5)[p:-p, p:-p] - mx * my
        gain = np.where((vx > 1e-4) & (vy > 1e-4), np.maximum(cov, 0) / np.maximum(vx, 1e-4), 0)
        residual = np.maximum(vy - gain * cov, 0)
        signal += np.log1p(gain * gain * vx / (residual + 2.0)).sum(dtype=np.float64)
        reference += np.log1p(vx / 2.0).sum(dtype=np.float64)
    return float(signal / reference) if reference > 0 else None


class Reference:
    def __init__(self, gray, include_vif=True):
        self.gray = gray
        self.x = gray.astype(np.float32) / 255
        self.hist = probabilities(gray)
        self.entropy = entropy(self.hist)
        self.ssim = ssim_state(self.x)
        self.edge = edges(self.x)
        self.vif = list(vif_pyramid(self.x.astype(np.float64) * 255)) if include_vif else None

    def ssim_to(self, other):
        return ssim(self.x, other.x, self.ssim, other.ssim)


def evaluate_image(vis, ir, fused):
    sv, si = vis.ssim_to(fused), ir.ssim_to(fused)
    miv = mutual_information(vis.gray, fused.gray, vis.entropy, fused.entropy)
    mii = mutual_information(ir.gray, fused.gray, ir.entropy, fused.entropy)
    dx = np.diff(fused.x, axis=1) * 255
    dy = np.diff(fused.x, axis=0) * 255
    bc = np.clip(np.sqrt(ir.hist * fused.hist).sum(), 0.0, 1.0)
    vv, vi = vifp(vis.vif, fused.vif), vifp(ir.vif, fused.vif)
    return dict(zip(METRICS, (
        sv, si, (sv + si) / 2, miv, mii, miv + mii,
        qabf(vis.edge, ir.edge, fused.edge), fused.entropy,
        float(np.sqrt(np.mean(dx**2) + np.mean(dy**2))),
        float(np.sqrt((dx[:-1, :]**2 + dy[:, :-1]**2) / 2).mean()),
        float(fused.gray.std()), vv, vi, (vv + vi) / 2 if vv is not None and vi is not None else None,
        float(np.minimum(ir.hist, fused.hist).sum()), float(bc), float(np.sqrt(1 - bc)),
    ), strict=True))


def validate():
    from skimage.metrics import structural_similarity

    step = np.zeros((128, 128), dtype=np.uint8)
    step[:, 64:] = 210
    a = Reference(step)
    shifted = Reference(np.roll(step, 1, axis=1))
    q_same = qabf(a.edge, a.edge, a.edge)
    # Use crosses with identical total edge support and conflicting orientation at their crossing.
    overlap = edge_terms((np.ones((2, 2)), np.zeros((2, 2))),
                         (np.ones((2, 2)), np.full((2, 2), np.pi / 2)))[0] / 4
    assert q_same > 0.95 and overlap < 0.01
    assert qabf(a.edge, a.edge, shifted.edge) < q_same
    sample = evaluate_image(a, a, a)
    np.testing.assert_allclose([sample["SSIM_AVG"], sample["VIFp_AVG"]], [1, 1], atol=2e-5)
    assert evaluate_image(a, a, shifted)["VIFp_AVG"] < 1
    assert sample["MI_TOTAL"] == sample["MI_VIS"] + sample["MI_IR"]
    np.testing.assert_allclose(a.ssim_to(shifted), structural_similarity(a.x, shifted.x, data_range=1), atol=2e-5)


def matching_rows(pair):
    vis, ir = (Reference(image(method_path(pair, key))) for key in ("vis", "ir"))
    rows = []
    for method in FUSION:
        fused = Reference(image(method_path(pair, method)))
        rows.append({"dataset": pair["dataset"], "image_id": pair["id"], "method": method,
                     "category": METHODS[method][1], **evaluate_image(vis, ir, fused)})
    return rows


def summarize(frame, group):
    result = frame.groupby(group, sort=False)[list(METRICS)].agg(["mean", "std"])
    result.columns = [f"{metric}_{stat}" for metric, stat in result.columns]
    result.insert(0, "n", frame.groupby(group, sort=False).size())
    return result.reset_index()


def save_frame(path, frame):
    write_text(path, frame.to_csv(index=False, float_format="%.8f"))


def run(manifest):
    cv2.setNumThreads(1)
    validate()
    signature = digest([stamp(__file__), [(p, stamp(method_path(p, m))) for group in manifest.values()
                                          for p in group for m in METHODS]])
    cache_file = OUTPUT / "signature.txt"
    all_path = OUTPUT / "fusion_metrics_per_image.csv"
    if cache_file.is_file() and cache_file.read_text().strip() == signature and all_path.is_file():
        frame = pd.read_csv(all_path, dtype={"image_id": str})
        if len(frame) != 2739 or frame.duplicated(["dataset", "image_id", "method"]).any():
            raise ValueError("Cached fusion metrics have invalid coverage")
    else:
        rows = []
        with ThreadPoolExecutor(CONFIG["workers"]) as pool:
            for dataset, group in manifest.items():
                for count, result in enumerate(pool.map(matching_rows, group), 1):
                    rows.extend(result)
                    if count % 10 == 0 or count == len(group):
                        print(f"Fusion metrics {DATASETS[dataset][0]}: {count}/{len(group)} pairs x 11 methods",
                              flush=True)
        frame = pd.DataFrame(rows)
        assert len(frame) == 2739 and not frame.duplicated(["dataset", "image_id", "method"]).any()
        save_frame(all_path, frame)
        write_text(cache_file, signature + "\n")
    summary = summarize(frame, ["dataset", "method", "category"])
    save_frame(OUTPUT / "fusion_metrics_summary.csv", summary)
    for dataset in DATASETS:
        save_frame(OUTPUT / f"fusion_metrics_{dataset}.csv", summary[summary.dataset == dataset])
    save_frame(OUTPUT / "fusion_metrics_overall.csv", summarize(frame, ["method", "category"]))
    grouped = pd.concat([summarize(frame, ["dataset", "category"]),
                         summarize(frame, ["category"]).assign(dataset="Overall")], ignore_index=True)
    save_frame(OUTPUT / "fusion_metrics_by_category.csv", grouped)
    return frame
