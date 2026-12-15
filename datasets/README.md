# Benchmark datasets

Download datasets from their authors or official project pages and review the terms before use. The manifest records local relative paths for the evaluated subset, not the publishers' full directory structures. This repository includes no dataset images or annotations; do not redistribute downloaded assets unless their terms expressly permit it.

- **D1, LLVIP.** Jia et al., [*LLVIP: A Visible-infrared Paired Dataset for Low-light Vision*](https://arxiv.org/abs/2108.10831), ICCV 2021. Obtain data through the [official dataset page](https://bupt-ai-cz.github.io/LLVIP/) or its [official GitHub repository](https://github.com/bupt-ai-cz/LLVIP); access requires following the authors' terms. Use registered RGB/IR pairs. Detection reads PASCAL VOC XML person annotations. LLVIP permits non-commercial use subject to agreement to its license.
- **D2, SMOD.** Chen et al., [*AMFD: Distillation via Adaptive Multimodal Fusion for Multispectral Pedestrian Detection*](https://arxiv.org/abs/2405.12944). SMOD is introduced with this work. Follow the [SJTU dataset release](https://ic2ev.sjtu.edu.cn/info/1223/5975.htm) to the [linked dataset download](https://www.kaggle.com/datasets/zizhaochen6/sjtu-multispectral-object-detection-smod-dataset). The paired data includes pedestrian, rider, car, and bicycle labels with occlusion levels; this repository's image-quality workflow reads image pairs only. Review the current download terms.
- **D3, MFAD.** Hu et al., [*EI2Det: Edge-Guided Illumination-Aware Interactive Learning for Visible-Infrared Object Detection*](https://ieeexplore.ieee.org/document/10877920), IEEE TCSVT 2025. The [official EI2Det project](https://github.com/hukefy/EI2Det) links the MFAD Baidu and Google Drive downloads and describes YOLO-format text labels. This benchmark uses image pairs only. Confirm dataset usage terms with the authors.
- **D4, M3FD.** Liu et al., [*Target-aware Dual Adversarial Learning and a Multi-scenario Multi-Modality Benchmark to Fuse Infrared and Visible for Object Detection*](https://ieeexplore.ieee.org/document/9879642), CVPR 2022. Follow the [official TarDAL project](https://github.com/JinyuanLiu-CV/TarDAL) for M3FD access and use the registered source pairs. Detection uses VOC XML labels for People, Car, and Bus. Review dataset terms separately from software terms.

## Arrange the evaluated subset

Use one local benchmark root and reproduce the manifest's paths exactly. Download the corresponding official files, select only IDs listed in [benchmark.json](manifests/benchmark.json), and preserve leading zeros, timestamps, and modality suffixes. For example, D1 pair `030001` requires:

~~~text
<benchmark-root>/
  To_eval/D1/RGB/030001.jpg
  To_eval/D1/IR/030001.jpg
  To_eval/D1/Annotations/030001.xml
~~~

Annotations are needed for D1 and D4 object-detection evaluation, not image-quality evaluation. D3 and D2 also require no annotations for the image-quality workflow. D2 filenames and D3 label formats may differ from the benchmark runner's needs; use the manifest paths and do not rename a source file until you have verified that the corresponding pair is correct. Keep the downloaded data outside this repository.

The manifest contains 50 LLVIP, 100 SMOD, 48 MFAD, and 51 M3FD pairs. Original subset-sampling criteria were not fully recorded, so these IDs preserve the manuscript benchmark rather than define a new split. The expected detection annotation counts are 145 person boxes on D1 and 101 person, 240 car, and 4 bus boxes on D4 after class mapping.
