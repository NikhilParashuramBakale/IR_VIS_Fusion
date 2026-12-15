# Legacy implementation candidates

These implementations were retained for provenance, comparison, and historical
reference. They are not selected by the normal runners and are not required to
reproduce the repository's primary experiments.

- `feature_level/edge_fusion_fast.py` and `segment_fusion_fast.py`: unselected
  supplied variants.
- `feature_level/sift_fusion.py`: standard SIFT; the selected runner uses
  `feature_level/sift_fusion_fast.py`.
- `feature_level/deep_feature_fusion.py` and `deep_feature_fusion_simple.py`:
  unselected standard and simple variants; the selected runner uses
  `feature_level/deep_feature_fusion_fast.py`.
- `pixel_level/batch_candidate.py`: alternate combined pixel-fusion candidate.
- `evaluation/feature_archive_candidate.py`: alternate research evaluator.

Use the root-level `scripts.fuse` workflow for primary methods. These legacy
files are retained, not endorsed as equivalent or recommended for new runs.
