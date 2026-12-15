# Verification

## Fusion authenticity audit

The audit recorded 60 same-pair comparisons between original source and repository code, with separate comparisons against archived images. All 60 code-to-code outputs were pixel-identical with matching dtypes. The [method-wise table](METHOD_EQUIVALENCE.csv) and [detailed evidence](source_audit.json) include dimensions, dtypes, mean and maximum absolute differences, and counts and percentages of differing pixels. Original files were read only.

- **Laplacian Pyramid, DWT, DTCWT-style, GFF bilateral, and ATSM-GF** reproduced the first archived pair from all four datasets exactly. The contrib GFF branch matched the original code separately but differed from the archive.
- **Standalone Edge** with the explicit archive channel convention reproduced all four sampled images exactly. Original native RGB export matched source but differed from archived grayscale.
- **Standalone Segment** matched its source at the tested DeepLabV3-ResNet101 default. Using the historical-compatible export reduced archive MAE to 0.003091 on LLVIP and 0.000389 on M3FD. The residual difference and full historical batch settings are unresolved.
- **SIFT** fast matched its original source and reproduced three sampled archives exactly. One MFAD pixel differed by one intensity level. Standard SIFT showed substantially larger discrepancies. The runner now calls the original fast process, including its density-weight calculation and grayscale export.
- **Deep** fast with ResNet50 substantially reduced the difference versus the standard and simple candidates. The tested CUDA path had MAE 0.031128 on LLVIP and 0.037348 on M3FD. CPU original-to-repository tests passed, and the CUDA archive checks provide further selection evidence. The exact historical checkpoint/runtime combination is unverified.
- **Edge + Laplacian** reproduced all 14 archive samples using the original CPU CLI settings. This includes night IDs 030003 and 002065. Logged per-row modes agree with the reproduced outputs. The historical metadata's mutable config block is not a reliable substitute for the recorded mode.
- **Segment + GFF** matched the original repository code on all four datasets. Current archive MAEs were D1 0.082066, D2 0.120148, D3 0.036820, D4 0.070548. The December 6 research audit reported exact decoded-pixel matches for these same four IDs. Its replay checkpoint SHA-256 matches the current checkpoint. The original run logs omit library versions and checkpoint digest, and the earlier temporary replay script and outputs were unavailable. Trying rounding instead of the original truncation or the SMOD decoder-grayscale alternative did not restore equality. The current evidence does not establish the cause of the discrepancy with that earlier replay.

## Earlier detector and results verification

Four offline smoke tests passed. YOLO11m and YOLO26x each passed a one-image CUDA inference check. Earlier cached scoring reproduced every reported metric across 52 configurations to CSV rounding precision. The shared-protocol supplementary CSV is byte-identical to the manuscript supplement. Experimental CSVs were retained during this audit. The older [verification snapshot](verification_details.json) documents the previous, pre-correction runner measurements.

Repeat the targeted comparison using the command in the [README](../README.md). The replay uses representative images and does not establish full-benchmark equality.
