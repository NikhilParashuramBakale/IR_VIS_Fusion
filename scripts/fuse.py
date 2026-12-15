"""Generate one fused image or a manifest subset."""
import argparse
import importlib
import os
import tempfile
from pathlib import Path

import cv2
import numpy as np
from evaluation.common import ROOT, read_json, image

PIXEL = {
    "laplacian": "laplacian_pyramid",
    "dwt": "dwt_fusion",
    "dtcwt": "dtcwt_style_fusion",
    "gff": "gff_fusion",
}
FEATURE = {
    "edge": ("edge_fusion", "EdgeFeatureFusion"),
    "segment": ("segment_fusion", "SegmentFeatureFusion"),
    "sift": ("sift_fusion_fast", "SIFTFeatureFusionFast"),
    "deep": ("deep_feature_fusion_fast", "DeepFeatureFusionFast"),
}

def fuse(method, vis, ir, *, weights=None, cpu=False, gff_backend="bilateral", feature_export="native"):
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "runs" / "ultralytics"))
    if method in PIXEL:
        from pixel_level._shared import to_monochrome
        kernel = getattr(importlib.import_module("pixel_level." + PIXEL[method]), f"fuse_{method}_improved")
        options = {"backend": gff_backend} if method == "gff" else {}
        return to_monochrome(kernel(image(vis, cv2.IMREAD_COLOR), image(ir), **options))
    if method in FEATURE:
        module, cls = FEATURE[method]
        kwargs = {"use_gpu": not cpu} if method in ("segment", "deep") else {}
        engine = getattr(importlib.import_module("feature_level." + module), cls)(**kwargs)
        if method == "sift":
            run_dir = ROOT / "runs"
            run_dir.mkdir(exist_ok=True)
            with tempfile.TemporaryDirectory(dir=run_dir) as temp:
                fused_path = Path(temp) / "sift.png"
                engine.process(vis, ir, fused_path)
                return image(fused_path)
        fused = engine.fuse_images(*engine.load_image_pair(vis, ir))[0]
        # The archive-compatible channel convention was observed for Edge and Segment.
        conversion = (cv2.COLOR_BGR2GRAY if feature_export == "archive" and method in ("edge", "segment")
                      else cv2.COLOR_RGB2GRAY)
        return cv2.cvtColor(fused, conversion) if fused.ndim == 3 else fused
    if method == "edge_lap":
        from hybrid_fusion.edge_laplacian import EdgeFeatureFusionGray
        config = read_json(ROOT / "configs/edge_laplacian.json")
        engine = EdgeFeatureFusionGray(config, use_gpu=False)
        v, i = engine.load_pair(vis, ir)
        engine.adjust_for_mode("auto", v)
        return engine.fuse(v, i)[0]
    if method == "atsm_gf":
        from hybrid_fusion.atsm_gf import fuse as atsm, Parameters
        config = read_json(ROOT / "configs/atsm_gf_selected.json")["parameters"]
        return atsm(image(vis), image(ir), Parameters(**config))
    if method == "segment_gff":
        from hybrid_fusion import segment_gff as seg
        cfg = read_json(ROOT / "configs/segment_gff.json")
        checkpoint = Path(weights or ROOT / cfg["weights"]).resolve(strict=True)
        v = seg.load_rgb(str(vis))
        vg = seg.bgr_to_gray_f32(v)
        ig = seg.resize_to_match(vg, seg.load_gray_f32(str(ir)))
        masks = [seg.build_yolo_mask(a, str(checkpoint), cfg["confidence"], cfg["iou"], not cpu)
                 for a in (v, seg.gray_to_bgr_u8(ig))]
        union = np.clip(masks[0] + masks[1], 0, 1).astype(np.float32)
        soft = seg.refine_mask_guided_filter(union, ig, cfg["radius"], cfg["eps"])
        return seg.region_adaptive_fuse(vg, ig, soft, cfg["alpha"])
    raise ValueError(method)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("method", choices=[*PIXEL,*FEATURE,"edge_lap","segment_gff","atsm_gf"])
    p.add_argument("--vis", type=Path)
    p.add_argument("--ir", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--dataset", choices=["D1","D2","D3","D4"])
    p.add_argument("--data-root", type=Path, default=ROOT)
    p.add_argument("--output-root", type=Path, default=ROOT/"runs"/"fused")
    p.add_argument("--weights", type=Path)
    p.add_argument("--gff-backend", choices=("bilateral","auto"), default="bilateral")
    p.add_argument("--feature-export", choices=("native", "archive"), default="native")
    p.add_argument("--cpu",action="store_true")
    a=p.parse_args()
    if a.dataset:
        if a.vis or a.ir or a.output:
            p.error("--dataset is exclusive with --vis, --ir and --output")
        pairs=read_json(ROOT/"datasets/manifests/benchmark.json")[a.dataset]
        jobs=[(a.data_root/x["paths"]["vis"],a.data_root/x["paths"]["ir"],a.output_root/x["paths"][a.method]) for x in pairs]
    else:
        if not all((a.vis,a.ir,a.output)):
            p.error("--vis, --ir and --output are required for single-image execution")
        jobs=[(a.vis,a.ir,a.output)]
    for vis,ir,out in jobs:
        out.parent.mkdir(parents=True,exist_ok=True)
        result=fuse(a.method,vis.resolve(),ir.resolve(),weights=a.weights,cpu=a.cpu,gff_backend=a.gff_backend,feature_export=a.feature_export)
        if a.method=="segment_gff":
            from hybrid_fusion.segment_gff import save_gray
            save_gray(str(out),result)
        elif not cv2.imwrite(str(out),result):
            raise OSError(f"Could not write {out}")

if __name__=="__main__":
    main()

