[English](NOTICE.md) / [繁體中文](NOTICE_ZH.md)

# Attribution and usage

This study uses the official Anomalib 2.2.0 release (https://github.com/open-edge-platform/anomalib) and timm 1.0.31. No third-party package source code or weights are redistributed. The authors retain the rights to their original experiment scripts. This edition assigns no open-source software license.

MVTec Software GmbH provides MVTec AD at https://www.mvtec.com/company/research/datasets/mvtec-ad under CC BY-NC-SA 4.0 (see datasets/bottle/license.txt). The evidence directory contains heatmaps and overlays generated from the original Bottle images and masks. The images and adaptations remain subject to the original CC BY-NC-SA 4.0 terms, which require noncommercial use, attribution and sharing under the same license. Model weights are excluded.

This repository includes the complete Bottle category of the MVTec AD dataset, located in `datasets/bottle/`. It contains training images, test images, and ground truth masks for anomalous regions. Users can reproduce the experiments after downloading or cloning this repository without downloading the Bottle dataset separately.

The PatchCore method is described in K. Roth et al., Towards Total Recall in Industrial Anomaly Detection, CVPR 2022, https://arxiv.org/abs/2106.08265 .
