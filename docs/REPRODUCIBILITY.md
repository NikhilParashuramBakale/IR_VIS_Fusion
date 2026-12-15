# Reproducibility

## Image quality

The historical standalone CSVs preserve the original metric strings. Their old path and filename columns were removed for privacy. They are separate from the shared-protocol metrics. The corresponding available research evaluator and legacy scorer accompany the repository. Provenance of the precise historical executable and all launch parameters remains unresolved.

The shared scorer reads registered, equal-size uint8 images with OpenCV grayscale decoding. SSIM averages visible-to-fusion and infrared-to-fusion values. MI uses 256 levels and sums the two source-to-fusion terms in bits. Spatial frequency uses forward 8-bit differences. Average gradient uses those differences on the common valid grid. The IR histogram measures use normalized 256-bin histograms. Dataset means average image pairs within each dataset. Pooled means average all image pairs directly. They do not give a small dataset the same weight as a large one. The supplementary CSV is copied exactly. Archived Chi-square values, where available, belong to the historical protocol. They are not produced by the shared scorer.

Available source implementations can generate new fused images. Exact recovery of historical comparisons may require the original grayscale outputs for methods with uncertain archive provenance. The manifest carries the original paths for placing those outputs. Generated files and data are kept out of Git.

## Downstream detection

Use official COCO detection weights [YOLO11](https://docs.ultralytics.com/models/yolo11) and [YOLO26](https://docs.ultralytics.com/models/yolo26). The exact filenames and SHA-256 values are in configs/yolo11m.json and configs/yolo26x.json. If a current download has a different checksum, obtain the archived checkpoint through the research team under applicable terms. The predictor enforces that identity for inference.

Both detectors use 640-pixel square letterbox, FP16 CUDA, a 0.001 prediction floor and a global cap of 300. YOLO11m uses batch 8 and class-aware NMS at IoU 0.45. YOLO26x uses batch 1 and its end-to-end head without separate NMS. Inputs are read with cv2.IMREAD_COLOR, preserving native VIS color and replicating grayscale fused inputs across channels. Predictions are scored at confidence 0.25 by descending confidence, class-aware, one-to-one matching at IoU 0.50. COCO AP uses IoUs 0.50?0.95 and maxDets 300. Per-class AP is averaged over the evaluated classes with defined values.

Segment + GFF uses the distinct YOLOv8s-seg checkpoint, not either downstream detection checkpoint. The filename, checksum, and experimental mask settings are in configs/segment_gff.json. Obtain it from the official YOLOv8 segmentation release or the authorized research archive. The feature-level Segment and Deep candidates may additionally request torchvision DeepLab/ResNet or other backbones according to their CLI options. Their historical checkpoint identities are unresolved.

See [Verification results](VERIFICATION.md) for the measured checks, including the original CPU Edge + Laplacian settings, the selected fast variants, and the Segment + GFF replay discrepancy. Detector selection for the manuscript occurred after the detector runs. The evidence is exploratory for these fixed subsets.
