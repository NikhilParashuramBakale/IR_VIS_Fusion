"""
Research-grade RGB-IR fusion evaluation with histogram-faithfulness analysis.

Focus:
- Standard fusion metrics (SSIM, MI, entropy, edge preservation, detail)
- Histogram fidelity of fused image relative to IR source
- Publication-ready outputs (CSV, LaTeX, summary plots, markdown report)

Usage examples:
  python 05_Research_Evaluation/research_fusion_evaluation.py \
      --fused_dir 01_Edge_Feature_Fusion/outputs \
      --output_dir 05_Research_Evaluation/results/edge

  python 05_Research_Evaluation/research_fusion_evaluation.py \
      --fused_dir . \
      --fused_pattern "*fused*.png" \
      --output_dir 05_Research_Evaluation/results/root_fused
"""

from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from skimage.metrics import structural_similarity as ssim


SUPPORTED_EXTS = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tif", "*.tiff")


def load_rgb_image(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Could not load image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def load_gray_image(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Could not load grayscale image: {path}")
    return img


def to_gray_u8(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img.astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.uint8)


def resize_like(source: np.ndarray, target_shape_hw: Tuple[int, int]) -> np.ndarray:
    h, w = target_shape_hw
    if source.shape[:2] == (h, w):
        return source
    return cv2.resize(source, (w, h), interpolation=cv2.INTER_AREA)


def histogram_prob(gray_u8: np.ndarray) -> np.ndarray:
    hist = cv2.calcHist([gray_u8], [0], None, [256], [0, 256]).flatten().astype(np.float64)
    denom = hist.sum()
    if denom <= 0:
        return np.zeros(256, dtype=np.float64)
    return hist / denom


def mutual_information(gray_a: np.ndarray, gray_b: np.ndarray) -> float:
    hist_2d, _, _ = np.histogram2d(gray_a.ravel(), gray_b.ravel(), bins=256, range=[[0, 255], [0, 255]])
    pxy = hist_2d / (hist_2d.sum() + 1e-12)
    px = pxy.sum(axis=1)
    py = pxy.sum(axis=0)
    px_py = px[:, None] * py[None, :]
    nz = pxy > 0
    return float(np.sum(pxy[nz] * np.log2((pxy[nz] + 1e-12) / (px_py[nz] + 1e-12))))


def entropy(gray_u8: np.ndarray) -> float:
    p = histogram_prob(gray_u8)
    return float(-np.sum(p * np.log2(p + 1e-12)))


def edge_preservation_qabf(rgb_gray: np.ndarray, ir_gray: np.ndarray, fused_gray: np.ndarray) -> float:
    def sobel_strength(img: np.ndarray) -> np.ndarray:
        gx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
        return np.sqrt(gx * gx + gy * gy)

    s_rgb = sobel_strength(rgb_gray)
    s_ir = sobel_strength(ir_gray)
    s_fused = sobel_strength(fused_gray)

    w_rgb = s_rgb / (s_rgb + s_ir + 1e-6)
    w_ir = s_ir / (s_rgb + s_ir + 1e-6)

    c = 1e-4
    q_rgb = (2 * s_rgb * s_fused + c) / (s_rgb * s_rgb + s_fused * s_fused + c)
    q_ir = (2 * s_ir * s_fused + c) / (s_ir * s_ir + s_fused * s_fused + c)

    return float(np.mean(q_rgb * w_rgb + q_ir * w_ir))


def spatial_frequency(gray_u8: np.ndarray) -> float:
    g = gray_u8.astype(np.float64)
    rf = np.sqrt(np.mean((g[:, 1:] - g[:, :-1]) ** 2))
    cf = np.sqrt(np.mean((g[1:, :] - g[:-1, :]) ** 2))
    return float(np.sqrt(rf * rf + cf * cf))


def average_gradient(gray_u8: np.ndarray) -> float:
    g = gray_u8.astype(np.float64)
    dx = g[:, 1:] - g[:, :-1]
    dy = g[1:, :] - g[:-1, :]
    return float(np.mean(np.sqrt((dx[:-1, :] ** 2 + dy[:, :-1] ** 2) / 2.0)))


def cdf_from_hist_prob(hist_prob: np.ndarray) -> np.ndarray:
    return np.cumsum(hist_prob)


def infer_method_label(fused_path: Path) -> str:
    p = str(fused_path).lower().replace("\\", "/")
    if "01_edge" in p or "edge" in p:
        return "edge"
    if "02_segment" in p or "segment" in p or "yolov8" in p or "deeplab" in p:
        return "segment"
    if "03_sift" in p or "sift" in p or "akaze" in p or "orb" in p or "brisk" in p:
        return "sift"
    if "04_deep" in p or "deep" in p or "resnet" in p or "vgg" in p:
        return "deep"
    return "unknown"


def list_images(folder: Path) -> List[Path]:
    out: List[Path] = []
    for ext in SUPPORTED_EXTS:
        out.extend(folder.glob(ext))
    return sorted(out)


def normalize_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def extract_digits(text: str) -> Optional[str]:
    m = re.search(r"(\d+)", text)
    return m.group(1) if m else None


@dataclass
class EvalResult:
    pair_key: str
    method: str
    rgb_path: str
    ir_path: str
    fused_path: str
    ssim_vs_rgb_gray: float
    ssim_vs_ir: float
    mi_rgb: float
    mi_ir: float
    mi_total: float
    entropy_fused: float
    edge_preservation_qabf: float
    spatial_frequency_fused: float
    average_gradient_fused: float
    std_fused: float
    hist_corr_ir: float
    hist_intersection_ir: float
    hist_bhattacharyya_ir: float
    hist_chisq_ir: float
    hist_cdf_rmse_ir: float
    hist_ks_ir: float
    ir_hist_faithfulness: float
    paper_score: float


class SourceIndex:
    def __init__(self, rgb_dirs: Sequence[Path], ir_dirs: Sequence[Path]):
        self.rgb_by_stem: Dict[str, Path] = {}
        self.ir_by_stem: Dict[str, Path] = {}
        self.rgb_by_norm: Dict[str, Path] = {}
        self.ir_by_norm: Dict[str, Path] = {}

        for d in rgb_dirs:
            if not d.exists():
                continue
            for p in list_images(d):
                stem = p.stem
                self.rgb_by_stem.setdefault(stem, p)
                self.rgb_by_norm.setdefault(normalize_key(stem), p)

        for d in ir_dirs:
            if not d.exists():
                continue
            for p in list_images(d):
                stem = p.stem
                self.ir_by_stem.setdefault(stem, p)
                self.ir_by_norm.setdefault(normalize_key(stem), p)

    def resolve_pair_for_fused(self, fused_path: Path) -> Optional[Tuple[Path, Path, str]]:
        stem = fused_path.stem
        tokens = [t for t in re.split(r"[^a-zA-Z0-9]+", stem) if t]
        candidates = [stem] + tokens

        # Try exact and normalized token matching first.
        for cand in candidates:
            if cand in self.rgb_by_stem:
                rgb = self.rgb_by_stem[cand]
                ir = self._find_ir_from_rgb_stem(cand)
                if ir is not None:
                    return rgb, ir, cand
            norm = normalize_key(cand)
            if norm in self.rgb_by_norm:
                rgb = self.rgb_by_norm[norm]
                ir = self._find_ir_from_rgb_stem(rgb.stem)
                if ir is not None:
                    return rgb, ir, rgb.stem

        # Try rgbX -> irX mapping from fused filename.
        for cand in candidates:
            m = re.match(r"rgb(\d+)$", cand.lower())
            if m:
                idx = m.group(1)
                rgb_stem = f"rgb{idx}"
                ir_stem = f"ir{idx}"
                rgb = self.rgb_by_stem.get(rgb_stem)
                ir = self.ir_by_stem.get(ir_stem)
                if rgb is not None and ir is not None:
                    return rgb, ir, rgb_stem

        # Try plain numeric token and zero-padded variants.
        for cand in candidates:
            digits = extract_digits(cand)
            if not digits:
                continue
            variants = [digits, digits.zfill(6), digits.zfill(3)]
            for v in variants:
                rgb = self.rgb_by_stem.get(v)
                ir = self.ir_by_stem.get(v)
                if rgb is not None and ir is not None:
                    return rgb, ir, v

        return None

    def _find_ir_from_rgb_stem(self, rgb_stem: str) -> Optional[Path]:
        if rgb_stem in self.ir_by_stem:
            return self.ir_by_stem[rgb_stem]

        m = re.match(r"rgb(\d+)$", rgb_stem.lower())
        if m:
            return self.ir_by_stem.get(f"ir{m.group(1)}")

        return None


class ResearchEvaluator:
    def evaluate_triplet(self, rgb_path: Path, ir_path: Path, fused_path: Path) -> EvalResult:
        rgb = load_rgb_image(rgb_path)
        ir = load_gray_image(ir_path)

        fused_raw = cv2.imread(str(fused_path), cv2.IMREAD_UNCHANGED)
        if fused_raw is None:
            raise ValueError(f"Could not load fused image: {fused_path}")
        if fused_raw.ndim == 2:
            fused_gray = fused_raw.astype(np.uint8)
        else:
            fused_rgb = cv2.cvtColor(fused_raw, cv2.COLOR_BGR2RGB)
            fused_gray = to_gray_u8(fused_rgb)

        # Resize to fused resolution to keep metric comparisons aligned.
        h, w = fused_gray.shape[:2]
        rgb_gray = to_gray_u8(resize_like(rgb, (h, w)))
        ir_gray = resize_like(ir, (h, w)).astype(np.uint8)

        ssim_vs_rgb_gray = float(ssim(rgb_gray, fused_gray, data_range=255))
        ssim_vs_ir = float(ssim(ir_gray, fused_gray, data_range=255))
        mi_rgb = mutual_information(rgb_gray, fused_gray)
        mi_ir = mutual_information(ir_gray, fused_gray)
        mi_total = mi_rgb + mi_ir
        entropy_fused = entropy(fused_gray)
        edge_qabf = edge_preservation_qabf(rgb_gray, ir_gray, fused_gray)
        sf_fused = spatial_frequency(fused_gray)
        ag_fused = average_gradient(fused_gray)
        std_fused = float(np.std(fused_gray))

        # Histogram fidelity wrt IR.
        p_ir = histogram_prob(ir_gray)
        p_f = histogram_prob(fused_gray)
        h_ir = p_ir.astype(np.float32)
        h_f = p_f.astype(np.float32)

        hist_corr = float(cv2.compareHist(h_ir, h_f, cv2.HISTCMP_CORREL))
        hist_intersection = float(np.minimum(p_ir, p_f).sum())
        hist_bhat = float(cv2.compareHist(h_ir, h_f, cv2.HISTCMP_BHATTACHARYYA))
        hist_chisq = float(cv2.compareHist(h_ir, h_f, cv2.HISTCMP_CHISQR))

        cdf_ir = cdf_from_hist_prob(p_ir)
        cdf_f = cdf_from_hist_prob(p_f)
        cdf_rmse = float(np.sqrt(np.mean((cdf_ir - cdf_f) ** 2)))
        ks_dist = float(np.max(np.abs(cdf_ir - cdf_f)))

        # Composite histogram faithfulness score toward IR distribution.
        corr_n = float(np.clip((hist_corr + 1.0) / 2.0, 0.0, 1.0))
        inter_n = float(np.clip(hist_intersection, 0.0, 1.0))
        bhat_n = float(np.clip(1.0 - hist_bhat, 0.0, 1.0))
        chi_n = float(1.0 / (1.0 + max(hist_chisq, 0.0)))
        cdf_n = float(np.clip(1.0 - cdf_rmse, 0.0, 1.0))
        ks_n = float(np.clip(1.0 - ks_dist, 0.0, 1.0))

        ir_hist_faithfulness = (
            0.25 * corr_n
            + 0.20 * inter_n
            + 0.20 * bhat_n
            + 0.15 * chi_n
            + 0.10 * cdf_n
            + 0.10 * ks_n
        )

        # Paper score balances general fusion quality and histogram objective.
        # MI normalization to [0,1] uses /5 cap as in prior project scripts.
        mi_score = min(mi_total / 5.0, 1.0)
        detail_score = min(sf_fused / (max(spatial_frequency(rgb_gray), spatial_frequency(ir_gray)) + 1e-6), 1.0)

        quality_core = 0.30 * ((ssim_vs_rgb_gray + ssim_vs_ir) / 2.0) + 0.25 * mi_score + 0.25 * edge_qabf + 0.20 * detail_score
        paper_score = 0.60 * quality_core + 0.40 * ir_hist_faithfulness

        pair_key = rgb_path.stem
        method = infer_method_label(fused_path)

        return EvalResult(
            pair_key=pair_key,
            method=method,
            rgb_path=str(rgb_path),
            ir_path=str(ir_path),
            fused_path=str(fused_path),
            ssim_vs_rgb_gray=ssim_vs_rgb_gray,
            ssim_vs_ir=ssim_vs_ir,
            mi_rgb=mi_rgb,
            mi_ir=mi_ir,
            mi_total=mi_total,
            entropy_fused=entropy_fused,
            edge_preservation_qabf=edge_qabf,
            spatial_frequency_fused=sf_fused,
            average_gradient_fused=ag_fused,
            std_fused=std_fused,
            hist_corr_ir=hist_corr,
            hist_intersection_ir=hist_intersection,
            hist_bhattacharyya_ir=hist_bhat,
            hist_chisq_ir=hist_chisq,
            hist_cdf_rmse_ir=cdf_rmse,
            hist_ks_ir=ks_dist,
            ir_hist_faithfulness=ir_hist_faithfulness,
            paper_score=paper_score,
        )


def write_latex_table(df: pd.DataFrame, out_path: Path) -> None:
    cols = [
        "method",
        "pair_key",
        "ssim_vs_ir",
        "mi_total",
        "edge_preservation_qabf",
        "hist_corr_ir",
        "hist_bhattacharyya_ir",
        "ir_hist_faithfulness",
        "paper_score",
    ]
    d = df[cols].copy()

    header = (
        "\\begin{table}[h]\n"
        "\\centering\n"
        "\\caption{Research Evaluation with IR Histogram Fidelity Metrics}\n"
        "\\label{tab:research_eval_hist}\n"
        "\\resizebox{\\textwidth}{!}{%\n"
        "\\begin{tabular}{|l|l|c|c|c|c|c|c|c|}\n"
        "\\hline\n"
        "Method & Pair & SSIM$_{IR}$ & MI$_{Total}$ & Q$^{AB/F}$ & HistCorr & BhatDist & HistScore & PaperScore \\\\ \n"
        "\\hline\n"
    )

    lines = []
    for _, row in d.iterrows():
        lines.append(
            f"{row['method']} & {row['pair_key']} & {row['ssim_vs_ir']:.4f} & {row['mi_total']:.4f} & "
            f"{row['edge_preservation_qabf']:.4f} & {row['hist_corr_ir']:.4f} & {row['hist_bhattacharyya_ir']:.4f} & "
            f"{row['ir_hist_faithfulness']:.4f} & {row['paper_score']:.4f} \\\\"
        )

    avg = d.mean(numeric_only=True)
    lines.append("\\hline")
    lines.append(
        f"\\textbf{{avg}} & -- & {avg['ssim_vs_ir']:.4f} & {avg['mi_total']:.4f} & {avg['edge_preservation_qabf']:.4f} & "
        f"{avg['hist_corr_ir']:.4f} & {avg['hist_bhattacharyya_ir']:.4f} & {avg['ir_hist_faithfulness']:.4f} & {avg['paper_score']:.4f} \\\\"
    )

    footer = (
        "\\hline\n"
        "\\end{tabular}%\n"
        "}\n"
        "\\end{table}\n"
    )

    out_path.write_text(header + "\n".join(lines) + "\n" + footer, encoding="utf-8")


def plot_hist_overlay(ir_gray: np.ndarray, fused_gray: np.ndarray, out_path: Path, title: str) -> None:
    p_ir = histogram_prob(ir_gray)
    p_f = histogram_prob(fused_gray)
    x = np.arange(256)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    ax = axes[0]
    ax.plot(x, p_ir, color="red", linewidth=2, label="IR")
    ax.plot(x, p_f, color="green", linewidth=2, label="Fused")
    ax.set_title("Histogram (PDF)")
    ax.set_xlabel("Intensity")
    ax.set_ylabel("Probability")
    ax.grid(alpha=0.25)
    ax.legend()

    ax = axes[1]
    ax.plot(x, np.cumsum(p_ir), color="red", linewidth=2, label="IR CDF")
    ax.plot(x, np.cumsum(p_f), color="green", linewidth=2, label="Fused CDF")
    ax.set_title("Cumulative Distribution (CDF)")
    ax.set_xlabel("Intensity")
    ax.set_ylabel("Cumulative probability")
    ax.grid(alpha=0.25)
    ax.legend()

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_summary(df: pd.DataFrame, out_dir: Path) -> None:
    order = np.argsort(-df["paper_score"].to_numpy())
    ranked = df.iloc[order].reset_index(drop=True)
    labels = [f"{m}:{k}" for m, k in zip(ranked["method"], ranked["pair_key"])]

    fig, axes = plt.subplots(2, 1, figsize=(14, 9))

    ax = axes[0]
    ax.bar(range(len(ranked)), ranked["paper_score"], color="#2d7f5e", edgecolor="black", alpha=0.85)
    ax.set_title("Paper Score Ranking")
    ax.set_ylabel("Paper score")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=50, ha="right", fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    ax = axes[1]
    ax.bar(range(len(ranked)), ranked["ir_hist_faithfulness"], color="#b23b3b", edgecolor="black", alpha=0.85)
    ax.set_title("IR Histogram Faithfulness Ranking")
    ax.set_ylabel("Hist score")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=50, ha="right", fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / "summary_ranking.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_paper_summary(df: pd.DataFrame, out_path: Path) -> None:
    ranked = df.sort_values("paper_score", ascending=False).reset_index(drop=True)
    best = ranked.iloc[0]

    by_method = (
        df.groupby("method")[["paper_score", "ir_hist_faithfulness", "ssim_vs_ir", "mi_total"]]
        .mean()
        .sort_values("paper_score", ascending=False)
    )

    lines = []
    lines.append("# Research Evaluation Summary")
    lines.append("")
    lines.append("## Best Result")
    lines.append(
        f"- Method: {best['method']}, Pair: {best['pair_key']}, PaperScore: {best['paper_score']:.4f}, "
        f"HistScore: {best['ir_hist_faithfulness']:.4f}"
    )
    lines.append("")
    lines.append("## What to report in paper")
    lines.append("- Maximize: HistCorr, HistIntersection, IR histogram faithfulness score, PaperScore.")
    lines.append("- Minimize: Bhattacharyya distance, Chi-square distance, KS distance, CDF RMSE.")
    lines.append("- Include both structure metrics (SSIM, QAB/F, MI) and histogram fidelity metrics.")
    lines.append("")
    lines.append("## Method-wise mean scores")
    for method, row in by_method.iterrows():
        lines.append(
            f"- {method}: PaperScore={row['paper_score']:.4f}, HistScore={row['ir_hist_faithfulness']:.4f}, "
            f"SSIM_IR={row['ssim_vs_ir']:.4f}, MI_Total={row['mi_total']:.4f}"
        )

    lines.append("")
    lines.append("## Notes")
    lines.append("- This evaluation assumes grayscale comparison for fair RGB-IR-fused analysis.")
    lines.append("- Histogram targets are computed against IR because thermal intensity preservation is the objective.")

    out_path.write_text("\n".join(lines), encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Research evaluation for fused images with histogram fidelity")
    parser.add_argument("--fused_dir", type=str, required=True, help="Directory containing fused images")
    parser.add_argument("--fused_pattern", type=str, default="*fused*.*", help="Glob pattern inside fused_dir")
    parser.add_argument("--rgb_dirs", nargs="+", default=["RGB", "."], help="RGB search directories")
    parser.add_argument("--ir_dirs", nargs="+", default=["IR", "."], help="IR search directories")
    parser.add_argument("--output_dir", type=str, default="05_Research_Evaluation/results", help="Output directory")
    parser.add_argument("--max_images", type=int, default=0, help="Limit number of fused images (0 = all)")
    return parser


def main() -> None:
    args = build_parser().parse_args()

    root = Path.cwd()
    fused_dir = (root / args.fused_dir).resolve()
    output_dir = (root / args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    rgb_dirs = [(root / p).resolve() for p in args.rgb_dirs]
    ir_dirs = [(root / p).resolve() for p in args.ir_dirs]

    all_fused = sorted(fused_dir.glob(args.fused_pattern))
    all_fused = [p for p in all_fused if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}]

    if args.max_images > 0:
        all_fused = all_fused[: args.max_images]

    if not all_fused:
        raise SystemExit("No fused images found with given directory/pattern.")

    index = SourceIndex(rgb_dirs, ir_dirs)
    evaluator = ResearchEvaluator()

    results: List[EvalResult] = []
    skipped: List[Dict[str, str]] = []

    per_image_dir = output_dir / "per_image_histograms"
    per_image_dir.mkdir(parents=True, exist_ok=True)

    for fused_path in all_fused:
        pair = index.resolve_pair_for_fused(fused_path)
        if pair is None:
            skipped.append({"fused_path": str(fused_path), "reason": "No matching RGB/IR source pair found"})
            continue

        rgb_path, ir_path, pair_key = pair

        try:
            result = evaluator.evaluate_triplet(rgb_path, ir_path, fused_path)
            result.pair_key = pair_key
            results.append(result)

            # Per-image histogram publication plot.
            ir_gray = load_gray_image(ir_path)
            fused_loaded = cv2.imread(str(fused_path), cv2.IMREAD_UNCHANGED)
            if fused_loaded is None:
                continue
            fused_gray = fused_loaded if fused_loaded.ndim == 2 else cv2.cvtColor(fused_loaded, cv2.COLOR_BGR2GRAY)
            fused_gray = resize_like(fused_gray, ir_gray.shape[:2]).astype(np.uint8)
            plot_hist_overlay(
                ir_gray,
                fused_gray,
                per_image_dir / f"{Path(fused_path).stem}_hist_overlay.png",
                title=f"IR vs Fused Histogram: {Path(fused_path).stem}",
            )
        except Exception as exc:
            skipped.append({"fused_path": str(fused_path), "reason": str(exc)})

    if not results:
        raise SystemExit("No valid evaluations produced. Check naming/matching between fused and RGB/IR files.")

    df = pd.DataFrame([asdict(r) for r in results])
    df = df.sort_values("paper_score", ascending=False).reset_index(drop=True)

    # Core outputs.
    df.to_csv(output_dir / "research_evaluation_results.csv", index=False, float_format="%.6f")
    write_latex_table(df, output_dir / "research_evaluation_table.tex")
    plot_summary(df, output_dir)
    write_paper_summary(df, output_dir / "paper_summary.md")

    topn = min(10, len(df))
    df.head(topn).to_csv(output_dir / "top_ranked_results.csv", index=False, float_format="%.6f")

    metadata = {
        "total_fused_found": len(all_fused),
        "total_evaluated": len(results),
        "total_skipped": len(skipped),
        "fused_dir": str(fused_dir),
        "rgb_dirs": [str(d) for d in rgb_dirs],
        "ir_dirs": [str(d) for d in ir_dirs],
    }

    (output_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (output_dir / "skipped_items.json").write_text(json.dumps(skipped, indent=2), encoding="utf-8")

    print("=" * 72)
    print("RESEARCH EVALUATION COMPLETE")
    print("=" * 72)
    print(f"Fused images found: {len(all_fused)}")
    print(f"Evaluated: {len(results)}")
    print(f"Skipped: {len(skipped)}")
    print(f"Output directory: {output_dir}")

    best = df.iloc[0]
    print("\nTop result:")
    print(
        f"  Method={best['method']}, Pair={best['pair_key']}, "
        f"PaperScore={best['paper_score']:.4f}, HistScore={best['ir_hist_faithfulness']:.4f}"
    )


if __name__ == "__main__":
    main()
