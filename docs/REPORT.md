[English](REPORT.md) / [繁體中文](REPORT_ZH.md)

# Industrial Defect Detection and Lightweight Configurations with Anomalib PatchCore
Pattern Recognition Final Project | MVTec AD Bottle | December 2026

## Abstract
Using the official PatchCore implementation in Anomalib 2.2.0 and a fixed MVTec AD Bottle split, we examined how batch size, feature layers, coreset sampling ratio and backbone affect anomaly detection accuracy, localization quality and hardware requirements. We combined the single-factor findings into three lightweight candidates. Only the 209 normal images contributed to the memory bank. The 83 test images served exclusively for evaluation. Across five experiments, we retained 92 valid formal measurements, supplemented by diagnostic sampling and stage-wise timing.
Every valid configuration achieved 100% Image AUROC, yet localization performance and cost varied. The lightweight E17 configuration (WideResNet50-2, layer2, 5% coreset, training/evaluation batch sizes of 32/4) achieved a three-seed mean AUPRO of 95.8461%, an increase of 1.9099 percentage points over the E00 baseline of 93.9362%. With seed 0, peak GPU memory during inference fell from 5,902.8 to 399.3 MiB and inference time fell from 1.738 to 0.970 seconds. E17 offers an attractive trade-off on this split under the specified resource metrics. Because candidate selection drew on the same test set, these results provide no independent evidence of generalization.

## 1. Motivation and approach
In industrial inspection, defective samples are typically scarcer than normal samples, and defect types may be unknown in advance. PatchCore [1] builds a memory bank of local features from normal images. At test time, it measures distances between local features and representative normal vectors. Unlike direct binary classifier training, this implementation freezes the pretrained CNN weights and builds the bank without an optimizer or backpropagation. Which settings reduce resource costs while maintaining or improving image recognition and pixel-level localization?
We used the official Anomalib release [2] and added a fixed data manifest, an experiment CLI, preflight checks, batch testing, stage-wise diagnostics and plotting scripts. We left the Anomalib core model unchanged and kept the baseline distinct from the original authors’ PatchCore implementation and SimpleNet. We varied four parameters individually under controlled conditions, then evaluated candidate combinations for accuracy and efficiency.

## 2. Data and evaluation methods
This repository includes the complete Bottle category of the MVTec AD dataset, located in `datasets/bottle/`. It contains training images, test images, and ground truth masks for anomalous regions. Users can reproduce the experiments after downloading or cloning this repository without downloading the Bottle dataset separately.

We used MVTec AD Bottle [3] with disjoint training and test paths and a fixed filename order. All formal configurations used the same manifest.

| Split | Normal | Large break | Small break | Contamination | Total |
|---|---:|---:|---:|---:|---:|
| Training train/good | 209 | 0 | 0 | 0 | 209 |
| Testing test | 20 | 20 | 22 | 21 | 83 |

We resized inputs to 256×256 and applied ImageNet normalization. Bank construction read only normal images. Test labels and masks entered metric computation only after inference, with all-zero masks for normal images. We disabled Anomalib post-processing and Lightning validation to prevent threshold calibration on test labels.
Image AUROC measures how scores rank normal and anomalous images. Pixel AUROC measures the ranking of positive and negative pixels. AUPRO@30% is the normalized area under the curve of mean coverage across connected defect regions over the false positive rate (FPR) interval from 0 to 0.30. These metrics assess ranking and regional localization. An Image AUROC of 100% does not guarantee 100% accuracy at a fixed threshold, exact masks or equivalent performance on other datasets.
The environment comprised WSL2, Python 3.12.16, PyTorch 2.11.0+cu128, TorchVision 0.26.0+cu128, CUDA 12.8, Anomalib 2.2.0 and timm 1.0.31. Each run used a fresh process, fixed order and 4 workers. We synchronized CUDA before and after timing and reset max_memory_allocated for each stage, with no additional warm-up. Bank construction and inference times include image loading, preprocessing, data transfer and model computation. Inference also includes transferring results back to the CPU. Both stages exclude weight downloads, file writes and metric computation. We report timing as the mean and sample standard deviation across three runs and summarize accuracy across seeds separately. Peak GPU memory measures bytes allocated by PyTorch, which excludes other GPU memory use.

## 3. PatchCore architecture, mathematical formulation and code changes
The feature extractor retrieves selected layers from the pretrained backbone, applies 3×3 average pooling (stride 1, padding 1), aligns the remaining layers to the first selected layer by bilinear interpolation and concatenates them along the channel dimension. With P=H×W patches per image and D-dimensional embeddings, 209 normal images yield N=209P vectors. A sampling ratio r selects M=floor(rN) representative vectors. KCenterGreedy first applies sparse random projection to reduce the computational cost of selection, projecting to 303 dimensions for the baseline data. It then selects representatives through greedy distance updates and stores the original D-dimensional vectors.
At test time, each patch queries the memory bank using Euclidean distance. The nearest-neighbor distance gives the patch anomaly score. The image score reweights the maximum patch score using support points from a neighborhood of 9. The heatmap is upsampled to the image dimensions and smoothed with a Gaussian filter. A float32 bank theoretically requires 4MD bytes and a single distance matrix requires 4BPM bytes, where B denotes the inference batch size. Matrix multiplication work scales with B×P×M×D. Actual peak memory also includes features and temporary storage.
For baseline E00, layer2 has shape 512×32×32 and layer3 has shape 1,024×16×16. Alignment and concatenation yield 1,536×32×32, with P=1,024, D=1,536, N=214,016 and M=21,401. The bank occupies 125.40 MiB. At B=32, the distance matrix has shape 32,768×21,401 and occupies approximately 2.612 GiB. Measured peak GPU memory was 5,902.8 MiB.
| Setting | Experiment CLI | Upstream implementation and effect |
|---|---|---|
| Batch | --train-batch-size, --eval-batch-size | DataLoader and nearest_neighbors change B |
| Layers | --layers layer2 layer3 | generate_embedding and reshape_embedding change P and D |
| Coreset | --coreset-sampling-ratio 0.1 | subsample_embedding and KCenterGreedy change M |
| Backbone | --backbone wide_resnet50_2 | TimmFeatureExtractor changes the features and D |

In scripts/anomalib_patchcore_experiment.py, L44–58 define the CLI, L77–78 create the DataLoader and L89–94 call Patchcore and disable post-processing. In Anomalib’s torch_model.py, L160–174 extract, pool and collect features, L195–248 align, concatenate and flatten them, L251–281 combine and subsample embeddings, L284–346 compute Euclidean distances and nearest neighbors, and L348–405 compute image scores. In k_center_greedy.py, L47–50 and L104–131 cover the sampling ratio and greedy loop. In anomaly_map.py, L53–83 reconstruct the heatmap. Line numbers refer to the packaged 2.2.0 snapshot. See scripts/ and docs/CODE_GUIDE.md in the GitHub edition for the full implementation and guide.

## 4. Baseline and controlled experiments
### 4.1 Baseline model
The first full validation of E00 used WideResNet50-2, layer2/layer3, a 10% coreset, 9 neighbors, training/evaluation batch sizes of 32/32 and seed 0. Image AUROC reached 100.0000%, Pixel AUROC 98.4063% and AUPRO 93.9724%. Bank construction took 27.00 seconds and inference on 83 images took 2.37 seconds. Peak GPU memory for construction/inference was 2,605.0/5,902.8 MiB. Subsequent comparisons within each experiment use matched three-run means from fresh processes and exclude the initial single-run timing. Existing records show that the E00 rerun reproduced the per-image scores and original heatmaps.
### 4.2 Experiment 1 — Batch Size
We fixed the E00 checkpoint for inference to eliminate variation between memory banks. The 24 formal measurements covered training batch sizes of 4/8/16/32 and checkpoint-only inference batch sizes of 4/8/16/32.

| Eval batch | Inference on 83 images (s) | Peak GPU memory (MiB) | Throughput (images/s) |
|---:|---:|---:|---:|
| 4 | 1.627 ± 0.004 | 940.0 | 51.02 |
| 8 | 1.798 ± 0.075 | 1,649.8 | 46.22 |
| 16 | 1.870 ± 0.051 | 3,067.3 | 44.40 |
| 32 | 2.013 ± 0.007 | 5,903.4 | 41.23 |

Inference at batch size 4 used approximately 84.1% less peak GPU memory than batch size 32 and achieved higher throughput on this machine. Distance matrix size scales linearly with B. For a fixed test set, the total query count remains constant. Kernel efficiency, batch launch overhead and data transfers still affect speed, so smaller batches may perform differently on other hardware.
Peak GPU memory for bank construction remained at 2,605.0 MiB across training batch sizes from 4 to 32 because all normal features are still stacked and sampled together. Mean absolute feature differences of approximately 0.00024–0.00025 changed some coreset selections, although fingerprints were reproducible across three runs within each setting. With a fixed bank, the maximum per-image score difference was below 0.005 and rankings remained unchanged. PatchCore leaves CNN weights fixed, so the usual SGD interpretation linking batch size to learning rate does not apply.
### 4.3 Experiment 2 — Feature Layers
The preflight estimate for E09 at batch size 32 exceeded GPU capacity. For a fair comparison, we used batch size 2 across all five configurations. The table summarizes three measurements per configuration. All achieved 100% Image AUROC.

| Configuration and layers | P | D | Pixel AUROC | AUPRO | Bank construction (s) | Bank (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| E00 2+3 | 1,024 | 1,536 | 98.4061% | 93.9780% | 25.10 | 125.40 |
| E07 2 | 1,024 | 512 | 98.7107% | 95.9451% | 25.25 | 41.80 |
| E08 3 | 256 | 1,024 | 97.7041% | 89.8375% | 3.28 | 20.90 |
| E09 1+2 | 4,096 | 768 | 98.7291% | 96.3522% | 399.87 | 250.80 |
| E10 3+4 | 256 | 3,072 | 97.5786% | 88.4593% | 3.40 | 62.70 |

Shallower layers have denser spatial grids that may retain more local information about small breaks. Deeper layers have coarser grids, different semantics and different receptive fields, potentially reducing localization precision. The experiment cannot isolate these effects. E09 achieved the highest AUPRO but took approximately 15.8 times as long as E07 to build the bank. At batch size 32, a single distance matrix would require an estimated 41.80 GiB. The resource check skipped this run before execution, so no actual CUDA out-of-memory error occurred. E07 retained 1,024 patches while reducing D to one third of the baseline value. It balanced localization and resource use and exceeded E09 in contamination AUPRO.
### 4.4 Experiment 3 — Coreset Sampling Ratio
With batch size 32, layer2/layer3 and WideResNet50-2 fixed, we compared ratios of 1%, 5%, 10% and 20%, with three runs per ratio.

| Ratio | Pixel AUROC | AUPRO | Bank construction (s) | Peak inference memory (MiB) | Mean L2 distance for normal coverage |
|---:|---:|---:|---:|---:|---:|
| 1% | 98.3704% | 93.3465% | 4.142 | 972.8 | 18.9814 |
| 5% | 98.3996% | 93.8719% | 13.044 | 3,164.0 | 14.6176 |
| 10% | 98.4063% | 93.9724% | 24.564 | 5,902.8 | 12.2790 |
| 20% | 98.4167% | 93.9306% | 46.792 | 11,377.0 | 9.4307 |

The four banks contained 2,140, 10,700, 21,401 and 42,803 vectors, respectively. Each smaller bank formed an ordered prefix of the larger banks. For 4,096 fixed normal training queries, both the mean and P95 of nearest-neighbor distances decreased, supporting improved coverage. Test localization did not improve monotonically with the ratio. A larger set of normal vectors may lower scores for both normal and anomalous patches. AUROC and AUPRO reflect ranking and regional coverage, which normal distances alone cannot capture. Increasing the ratio from 10% to 20% reduced AUPRO by 0.0418 percentage points and nearly doubled peak inference memory. We therefore selected 5% for subsequent lightweight candidates.
### 4.5 Experiment 4 — Backbone
We fixed layer2/layer3, batch size 32 and a 10% coreset and recorded three formal measurements per backbone. All three produced 1,024 patches per image and 21,401 bank vectors. Differences in D affected dot-product computation and bank size.

| Backbone | D | CNN extractor parameters (M) | AUPRO | Bank (MiB) | Inference (s) |
|---|---:|---:|---:|---:|---:|
| WideResNet50-2 | 1,536 | 24.86 | 93.9724% | 125.40 | 1.661 |
| ResNet18 | 384 | 2.78 | 92.4262% | 31.35 | 1.528 |
| ResNet50 | 1,536 | 8.54 | 93.4934% | 125.40 | 1.715 |

WideResNet50-2 achieved the best overall localization. ResNet18 used fewer extractor parameters, reduced bank size to one quarter of the baseline and achieved the shortest mean inference time in formal runs. All three distance matrices occupied 2.612 GiB. Changing D alone therefore need not reduce peak inference GPU memory proportionally. Stage-wise diagnostics estimated coreset selection at approximately 22.6–22.7 seconds for all three backbones, limiting the impact of reduced CNN computation on total construction time. The timm pretraining recipes also varied, so network width or depth alone cannot explain the results.

## 5. Experiment 5 — Comparison of lightweight configurations
All four configurations used a training batch size of 32, 256×256 inputs and 9 neighbors. Each run rebuilt the bank. Three runs with seed 0 and one each with seeds 1 and 2 per configuration yielded 20 formal measurements. Cross-seed accuracy gives equal weight to the first run with seed 0 and the single runs with seeds 1 and 2. Timing and hardware costs use the mean of three runs with seed 0.

| Configuration | Backbone | Layers | Coreset | Eval batch |
|---|---|---|---:|---:|
| E00 | WideResNet50-2 | 2+3 | 10% | 32 |
| E16 | WideResNet50-2 | 2 | 10% | 4 |
| E17 | WideResNet50-2 | 2 | 5% | 4 |
| E18 | ResNet18 | 2 | 5% | 4 |

| Configuration | Pixel AUROC mean ± SD (%) | AUPRO mean ± SD (%) | Bank construction (s) | Inference (s) | Peak GPU memory (MiB) |
|---|---:|---:|---:|---:|---:|
| E00 | 98.4132 ± 0.0067 | 93.9362 ± 0.0333 | 24.229 | 1.738 | 5902.8 |
| E16 | 98.7067 ± 0.0051 | 95.8840 ± 0.0586 | 24.155 | 1.037 | 754.6 |
| E17 | 98.7034 ± 0.0103 | 95.8461 ± 0.0337 | 13.131 | 0.970 | 399.3 |
| E18 | 98.3036 ± 0.0088 | 95.1444 ± 0.0778 | 12.997 | 0.879 | 359.1 |

Every configuration achieved 100% Image AUROC across all three seeds. Relative to E00, E17 reduced bank construction time by 45.81%, inference time by 44.17% and peak inference GPU memory by 93.24%. Bank size fell from 125.40 to 20.90 MiB (−83.33%) and checkpoint size from 220.50 to 36.75 MiB. E17 differs from E16 only in sampling ratio. Its mean AUPRO was 0.0379 percentage points lower, while bank size halved, construction time fell by 45.64% and peak inference GPU memory fell by 47.09%. These differences describe only the three seeds and cannot establish statistical equivalence. E18 achieved the fastest execution and smallest storage footprint, but its Pixel AUROC was approximately 0.11 percentage points below E00 and contamination localization deteriorated.
The Pareto analysis maximized three-seed mean AUPRO and minimized mean inference time, peak inference GPU memory and bank size for seed 0. E16–E18 outperformed E00 on every specified dimension, and none dominated another. We recommend E17 when both accuracy and resource use matter.

| AUPRO by defect type (%) | E00 | E16 | E17 | E18 |
|---|---:|---:|---:|---:|
| Large break | 96.9179 | 97.7888 | 97.7414 | 97.4257 |
| Small break | 97.3012 | 98.2992 | 98.2653 | 98.1053 |
| Contamination | 95.9881 | 96.6967 | 96.7394 | 95.2124 |

Each defect subset included the same 20 normal images and all anomalous images of that type. E17 exceeded E00 in AUPRO for all three types. E18 improved break localization, but its contamination AUPRO fell by 0.7757 percentage points and the mean gap between the lowest contamination score and highest normal score narrowed to just 0.243 raw score units. Score scales vary across configurations. We therefore interpret within-configuration separation alongside localization metrics and avoid direct comparisons of absolute gaps across models.

## 6. Limitations, reproducibility and conclusions
This study uses empirical evidence to relate resource use to model settings. It proposes no new model. Test labels and masks played no role in bank construction or threshold calibration. However, exploring the same Bottle test set to select candidate parameters introduced test-set bias into model selection. Three seeds characterize sampling stability on a single split and cannot replace independent validation. Our conclusions apply only to Bottle and the recorded procedure. Other defect types, dataset sizes, GPUs and pretrained weights require further evaluation.
The GitHub edition preserves reproduction scripts, versions, historical CSV files, per-run predictions, configurations, logs and figures. It excludes weights and large raw maps. Follow docs/REPRODUCE.md to rebuild the baseline before running each experiment. Packaging checks covered only package integrity and numerical consistency. We did not rerun the CUDA model. Independent recomputation of Pixel AUROC and AUPRO requires the complete original heatmaps.
On this split, reducing the evaluation batch size lowered peak distance matrix memory. Using layer2 improved localization and reduced D. Increasing the coreset improved normal coverage, although localization did not necessarily improve monotonically. Backbone architecture and pretrained weights also influenced feature representations and resource use. E17 maintained mean AUPRO close to E16 with a smaller bank and lower peak inference GPU memory, making it a promising starting point for validation on independent data.

## References
[1] K. Roth et al., “Towards Total Recall in Industrial Anomaly Detection,” CVPR, 2022. https://arxiv.org/abs/2106.08265
[2] Anomalib v2.2.0, PatchCore Model documentation and source. https://github.com/open-edge-platform/anomalib ; https://anomalib.readthedocs.io/en/v2.2.0/markdown/guides/reference/models/image/patchcore.html
[3] P. Bergmann et al., “MVTec AD: A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection,” CVPR, 2019. https://www.mvtec.com/company/research/datasets/mvtec-ad
[4] Historical project records in evidence/Anomalib/, including summary.csv, trials.csv, diagnostics, weight provenance and program settings for Bottle_PatchCore_Baseline_Verified and Experiment_01–05.
