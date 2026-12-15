# Repository inventory

The release candidate contains 71 files. This inventory excludes Git metadata, local `.audit` diffs, temporary `runs`, Python caches, downloaded datasets, and model weights. No raw dataset images, annotations, or model weights are included.

~~~text
.
|-- .gitignore
|-- CITATION.cff
|-- README.md
|-- requirements.txt
|-- configs/
|   |-- atsm_gf_development.json
|   |-- atsm_gf_selected.json
|   |-- edge_laplacian.json
|   |-- evaluation.json
|   |-- segment_gff.json
|   |-- yolo11m.json
|   `-- yolo26x.json
|-- datasets/
|   |-- README.md
|   `-- manifests/benchmark.json
|-- decision_level/README.md
|-- docs/
|   |-- IMPLEMENTATION_PROVENANCE.md
|   |-- METHOD_EQUIVALENCE.csv
|   |-- PUBLICATION_REVIEW.md
|   |-- REPOSITORY_INVENTORY.md
|   |-- REPRODUCIBILITY.md
|   |-- VERIFICATION.md
|   |-- source_audit.json
|   |-- source_provenance.json
|   `-- verification_details.json
|-- evaluation/
|   |-- __init__.py
|   |-- common.py
|   |-- detection_metrics.py
|   |-- evaluate_detection.py
|   |-- evaluate_fusion.py
|   |-- image_quality.py
|   |-- legacy_image_quality.py
|   |-- plot_results.py
|   `-- summarize.py
|-- feature_level/
|   |-- __init__.py
|   |-- deep_feature_fusion_fast.py
|   |-- edge_fusion.py
|   |-- segment_fusion.py
|   `-- sift_fusion_fast.py
|-- hybrid_fusion/
|   |-- __init__.py
|   |-- atsm_gf.py
|   |-- edge_laplacian.py
|   `-- segment_gff.py
|-- legacy/
|   |-- README.md
|   |-- evaluation/feature_archive_candidate.py
|   |-- feature_level/
|   |   |-- deep_feature_fusion.py
|   |   |-- deep_feature_fusion_simple.py
|   |   |-- edge_fusion_fast.py
|   |   |-- segment_fusion_fast.py
|   |   `-- sift_fusion.py
|   `-- pixel_level/batch_candidate.py
|-- object_detection/
|   |-- __init__.py
|   |-- predict.py
|   `-- visualization.py
|-- pixel_level/
|   |-- __init__.py
|   |-- _shared.py
|   |-- dtcwt_style_fusion.py
|   |-- dwt_fusion.py
|   |-- gff_fusion.py
|   `-- laplacian_pyramid.py
|-- results/
|   |-- image_fusion/
|   |   |-- archived_feature.csv
|   |   |-- archived_pixel.csv
|   |   |-- development_selection.csv
|   |   |-- fusion_metrics_per_image.csv
|   |   `-- shared-protocol-fusion-quality.csv
|   `-- object_detection/
|       |-- LLVIP_yolo11m_original.csv
|       |-- LLVIP_yolo26x_original.csv
|       |-- M3FD_yolo11m_original.csv
|       `-- M3FD_yolo26x_original.csv
|-- scripts/
|   |-- __init__.py
|   |-- audit_equivalence.py
|   `-- fuse.py
`-- tests/test_smoke.py
~~~

The normal runners use the primary modules under `pixel_level/`, `feature_level/`, and `hybrid_fusion/`. Unselected implementation candidates are retained under `legacy/`; see [its README](../legacy/README.md). Local audit diffs under `.audit/` are not part of the public release file set; the published audit evidence remains in `docs/`.
