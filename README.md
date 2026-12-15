[English](README.md) / [繁體中文](README_ZH.md)

# Industrial Defect Detection on Bottles with Anomalib PatchCore and Lightweight Configurations

This Pattern Recognition final project uses the official PatchCore implementation in [Anomalib 2.2.0](https://github.com/open-edge-platform/anomalib). With a fixed MVTec AD Bottle split, we examine how batch size, feature layers, coreset sampling ratio and backbone affect defect localization and resource use, then compare lightweight configurations.

## Main results

| Configuration | Backbone | Layers | Coreset | Eval batch | Image AUROC | Pixel AUROC | AUPRO@30% | Inference on 83 images (s) | Peak GPU memory during inference (MiB) | Bank (MiB) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E00 | WideResNet50-2 | 2+3 | 10% | 32 | 100% | 98.4132% | 93.9362% | 1.738 | 5902.8 | 125.40 |
| E16 | WideResNet50-2 | 2 | 10% | 4 | 100% | 98.7067% | 95.8840% | 1.037 | 754.6 | 41.80 |
| **E17** | WideResNet50-2 | 2 | 5% | 4 | 100% | 98.7034% | 95.8461% | 0.970 | 399.3 | 20.90 |
| E18 | ResNet18 | 2 | 5% | 4 | 100% | 98.3036% | 95.1444% | 0.879 | 359.1 | 5.22 |

Accuracy metrics are equally weighted means across seeds 0/1/2. Timing and resource measurements use three runs with seed 0. Relative to E00, E17 increased AUPRO by 1.9099 percentage points, reduced peak GPU memory by 93.24% and reduced inference time by 44.17%. We make no claims about generalization to unseen categories.

![Accuracy/efficiency tradeoff](evidence/Anomalib/Experiment_05_Lightweight_PatchCore/accuracy_efficiency_tradeoff.png)

## Experiment index

| Experiment | Factor under study | Results |
|---|---|---|
| Baseline | Default PatchCore | [metrics](evidence/Anomalib/Bottle_PatchCore_Baseline_Verified/metrics.csv) |
| 1 | Batch size | [summary](evidence/Anomalib/Experiment_01_Batch_Size/summary.csv) |
| 2 | Feature layers | [summary](evidence/Anomalib/Experiment_02_Feature_Layers/summary.csv) |
| 3 | Coreset | [summary](evidence/Anomalib/Experiment_03_Coreset_Ratio/summary.csv) |
| 4 | Backbone | [summary](evidence/Anomalib/Experiment_04_Backbone/summary.csv) |
| 5 | Lightweight | [summary](evidence/Anomalib/Experiment_05_Lightweight_PatchCore/summary.csv) |

The historical records include 92 valid measurements (Exp1:24, Exp2:27, Exp3:12, Exp4:9, Exp5:20). Capacity checks skipped three additional runs in Exp2. Diagnostic replays are listed separately and excluded from the formal trial count. Historical evidence is kept separate from new runs. The package excludes checkpoints, raw_maps.npz and package snapshots.

## Getting started

This repository includes the complete Bottle category of the MVTec AD dataset, located in `datasets/bottle/`. It contains training images, test images, and ground truth masks for anomalous regions. Users can reproduce the experiments after downloading or cloning this repository without downloading the Bottle dataset separately.

- [Environment setup and complete reproduction commands](docs/REPRODUCE.md)
- [Source code and parameter settings](docs/CODE_GUIDE.md)
- [Final research report](docs/REPORT.md)
- [Sources and licensing](NOTICE.md)

## Limitations

We used 209 normal training images and a fixed set of 83 test images. Labels and masks were used only for evaluation. Exploring candidate configurations on the same test set introduced test-set bias into model selection. Three seeds cannot replace independent testing.

## Offline verification and publication on GitHub

Run the following command to verify the packaged data without a GPU.

```bash
python scripts/verify_evidence.py
```

The report is also available in [HTML](index.html). This edition was prepared for publication on GitHub and has yet to be pushed to any remote. Create an empty repository, review NOTICE and your personal visibility settings, then commit the contents of the project root. See the [publishing guide in Traditional Chinese](docs/PUBLISH.md) for complete upload commands.

