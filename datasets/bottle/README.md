[English](README.md) / [繁體中文](README_ZH.md)

# MVTec AD Bottle

This repository includes the complete Bottle category of the MVTec AD dataset, located in `datasets/bottle/`. It contains training images, test images, and ground truth masks for anomalous regions. Users can reproduce the experiments after downloading or cloning this repository without downloading the Bottle dataset separately.

The data come from the [official MVTec AD website](https://www.mvtec.com/company/research/datasets/mvtec-ad). The original directory structure includes train/good, test/{good,broken_large,broken_small,contamination} and ground_truth/{broken_large,broken_small,contamination}.

The training set contains 209 normal images. The 83 test images comprise 20 normal images, 20 with large breaks, 22 with small breaks and 21 with contamination. See license.txt and readme.txt for the data source and license.
