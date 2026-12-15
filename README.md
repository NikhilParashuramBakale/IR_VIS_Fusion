# Comparative Analysis of Infrared-Visible Image Fusion Techniques for Enhanced Image Interpretation and Object Detection

This repository contains research code and results for a manuscript prepared for submission; it does not claim that the paper has been published. The comparative study evaluates image fusion for visual interpretation and downstream object detection across four fusion categories:

- **Pixel-level:** Laplacian Pyramid, DWT, DTCWT-style base/detail fusion, and GFF.
- **Feature-level:** Edge, Segment, SIFT, and Deep. The selected SIFT and Deep entry points use the archive-supported fast implementations.
- **Hybrid:** Edge + Laplacian, Segment + GFF, and ATSM-GF with its frozen selected configuration.
- **Decision-level:** the manuscript category is documented, but its implementations are not yet available. See the [decision-level placeholder](decision_level/README.md).

The image-quality benchmark uses LLVIP, SMOD, MFAD, and M3FD. Downstream detection compares native visible, native infrared, and grayscale fused inputs on LLVIP and M3FD using YOLO11m and YOLO26x. Results depend on the dataset, detector, and metric; they should not be read as a universal benefit of fusion.

## Dataset preparation

Download data from the dataset authors and review their terms before use. This repository contains no dataset images or annotations. Arrange the evaluated subset under one local data root using the exact paths and IDs in the [benchmark manifest](datasets/manifests/benchmark.json); the [dataset guide](datasets/README.md) lists official access links, references, required files, and expected annotation formats. Do not redistribute downloaded data unless its terms expressly permit it.

## Installation

Use Python 3.11 and a repository-local environment. For detector inference, install the CUDA 12.1 PyTorch wheels and use a compatible NVIDIA GPU and driver. CPU can run fusion methods and cached scoring. The manuscript environment used PyTorch 2.5.1+cu121, torchvision 0.20.1+cu121, OpenCV 4.13.0, and Ultralytics 8.4.50.

~~~powershell
python -m venv .venv
. .\.venv\Scripts\Activate.ps1
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
python -m pip install --force-reinstall --no-deps opencv-contrib-python==4.13.0.92
python -c "import cv2; assert hasattr(cv2, 'ximgproc'); print(cv2.__version__)"
~~~

Ultralytics also declares the regular OpenCV wheel. Install contrib last so the active `cv2` module exposes the guided filter. For CPU-only work, use the PyTorch CPU wheel index in the first command.

## Model weights

Weights are not included. Segment + GFF requires the YOLOv8s-seg checkpoint identified by filename and SHA-256 in [configs/segment_gff.json](configs/segment_gff.json). Object-detection runs require the YOLO11m and YOLO26x weights identified in [configs/yolo11m.json](configs/yolo11m.json) and [configs/yolo26x.json](configs/yolo26x.json). Obtain these through the official release or the authorized research archive, and keep them outside Git. Feature-level Segment and Deep may require pretrained torchvision weights. See [reproducibility details](docs/REPRODUCIBILITY.md) for model and runtime limitations.

## Run fusion

Run commands from the repository root. `python -m scripts.fuse --help` lists the supported method keys: `laplacian`, `dwt`, `dtcwt`, `gff`; `edge`, `segment`, `sift`, `deep`; and `edge_lap`, `segment_gff`, `atsm_gf`.

~~~powershell
# Pixel-level
python -m scripts.fuse laplacian --vis path/to/visible.png --ir path/to/infrared.png --output runs/laplacian.png

# Feature-level: retain the verified historical-compatible export for Edge and Segment
python -m scripts.fuse edge --vis path/to/visible.png --ir path/to/infrared.png --output runs/edge.png --feature-export archive
python -m scripts.fuse segment --vis path/to/visible.png --ir path/to/infrared.png --output runs/segment.png --feature-export archive
python -m scripts.fuse sift --vis path/to/visible.png --ir path/to/infrared.png --output runs/sift.png
python -m scripts.fuse deep --vis path/to/visible.png --ir path/to/infrared.png --output runs/deep.png

# Hybrid
python -m scripts.fuse edge_lap --vis path/to/visible.png --ir path/to/infrared.png --output runs/edge_lap.png
python -m scripts.fuse segment_gff --vis path/to/visible.png --ir path/to/infrared.png --output runs/segment_gff.png --weights weights/yolov8s-seg.pt
python -m scripts.fuse atsm_gf --vis path/to/visible.png --ir path/to/infrared.png --output runs/atsm_gf.png

# Generate a manifest-defined benchmark subset
python -m scripts.fuse atsm_gf --dataset D1 --data-root path/to/benchmark-root --output-root runs/fused
~~~

For archive-compatible Edge and Segment grayscale output, pass `--feature-export archive`; `native` RGB-to-gray conversion remains the default. GFF uses the original bilateral fallback by default because it reproduced the sampled archive outputs; `--gff-backend auto` selects the original availability-based guided-filter behavior. The Edge + Laplacian runner uses its verified CPU backend and settings. Batch output follows the paths in the manifest; use a separate output tree when comparing regenerated images with archived outputs.

## Image-quality and object-detection evaluation

~~~powershell
python -m evaluation.image_quality --data-root path/to/benchmark-root --output runs/quality
python -m object_detection.predict yolo11m D1 --data-root path/to/benchmark-root --weights weights/yolo11m.pt --output runs/pred/yolo11m-LLVIP
python -m object_detection.predict yolo26x D4 --data-root path/to/benchmark-root --weights weights/yolo26x.pt --output runs/pred/yolo26x-M3FD
python -m evaluation.evaluate_detection D1 --data-root path/to/benchmark-root --predictions runs/pred/yolo11m-LLVIP --output runs/yolo11m-LLVIP.csv
python -m evaluation.summarize results/object_detection/LLVIP_yolo11m_original.csv --columns method precision recall F1 mean_matched_IoU AP50 AP50_95
~~~

Repeat prediction and scoring for each detector, dataset, and input method. The scorer computes operating precision, recall, F1, and mean matched IoU at confidence 0.25 and matching IoU 0.50. AP uses saved predictions generated with the 0.001 inference floor. See `python -m object_detection.visualization --help` for rendering saved detections and `python -m evaluation.plot_results --help` for metric plots.

## Results and reproducibility

Final experimental CSVs are in [image-fusion results](results/image_fusion/) and [object-detection results](results/object_detection/). This includes archived method-level results, the shared-protocol supplementary table, and the per-image metrics. No archived result file is regenerated by the normal runners.

The [verification report](docs/VERIFICATION.md), [method equivalence table](docs/METHOD_EQUIVALENCE.csv), and [detailed audit evidence](docs/source_audit.json) document a completed 60-pair source comparison; all original-to-repository code outputs were pixel-identical under matched settings. Historical archive discrepancies remain for selected methods, notably Segment, Segment + GFF, and CUDA Deep. These are documented reproducibility limitations, not targets for algorithm retuning. See [implementation provenance](docs/IMPLEMENTATION_PROVENANCE.md) and [reproducibility notes](docs/REPRODUCIBILITY.md) before attempting a replay.

Run the offline smoke tests with `python -m unittest discover -s tests`. The targeted source audit can be repeated only with an authorized read-only copy of the original workspace and required local checkpoints; it is not a full-benchmark verification.

## Citation and release status

Cite the manuscript metadata in [CITATION.cff](CITATION.cff). The manuscript is prepared for submission; no publication is claimed. No open-source license is assigned. External release remains subject to author, institutional, software, checkpoint, and dataset permission review; see [publication review](docs/PUBLICATION_REVIEW.md).

## Repository map

The following are the primary implementations used by the normal runners:

- **Pixel-level:** [Laplacian Pyramid](pixel_level/laplacian_pyramid.py), [DWT](pixel_level/dwt_fusion.py), [DTCWT-style](pixel_level/dtcwt_style_fusion.py), and [GFF](pixel_level/gff_fusion.py).
- **Feature-level:** [Edge](feature_level/edge_fusion.py), [Segment](feature_level/segment_fusion.py), [selected fast SIFT](feature_level/sift_fusion_fast.py), and [selected fast Deep](feature_level/deep_feature_fusion_fast.py).
- **Hybrid:** [Edge + Laplacian](hybrid_fusion/edge_laplacian.py), [Segment + GFF](hybrid_fusion/segment_gff.py), and [ATSM-GF](hybrid_fusion/atsm_gf.py).

The [fusion runner](scripts/fuse.py) selects these entry points. Unselected candidates are retained under [legacy](legacy/README.md), outside the primary method directories.

- Supporting runners and evaluation: [scripts](scripts/), [evaluation](evaluation/), and [object detection](object_detection/).
- Frozen settings and benchmark: [configs](configs/) and [dataset manifest](datasets/manifests/benchmark.json).
