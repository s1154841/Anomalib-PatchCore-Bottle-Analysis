[English](REPRODUCE.md) / [繁體中文](REPRODUCE_ZH.md)

# Reproduction Procedure (WSL2 / Linux + CUDA)

The original measurements used Python 3.12.16, PyTorch 2.11.0+cu128, TorchVision 0.26.0+cu128, Anomalib 2.2.0 and timm 1.0.31. The complete list of original package versions is in environment/pip-freeze-original.txt. Install GPU drivers, Python 3.12, bash and ripgrep (rg) first.

Run these commands from the project root.

```bash
python -m venv .venvs/anomalib-patchcore
source .venvs/anomalib-patchcore/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r environment/requirements-anomalib-patchcore.txt
python -c 'import torch, anomalib, timm; print(torch.__version__, torch.cuda.is_available())'
```

## Dataset and pretrained weights

This repository includes the complete Bottle category of the MVTec AD dataset, located in `datasets/bottle/`. It contains training images, test images, and ground truth masks for anomalous regions. Users can reproduce the experiments after downloading or cloning this repository without downloading the Bottle dataset separately.

The dataset contains the following files.

- **Training images** — 209 normal images.
- **Test images** — 83 images (20 normal and 63 anomalous).
- **Ground-truth masks** — 63 masks of anomalous regions.
- **Total** — 355 PNG images plus the original license documentation.

[Dataset source](https://www.mvtec.com/company/research/datasets/mvtec-ad)

See `datasets/bottle/license.txt`, `datasets/bottle/readme.txt` and `datasets/bottle/README.md` for licensing and usage instructions.

The first run requires internet access to download the pretrained timm weights. See `evidence/Anomalib/Experiment_04_Backbone/weights.json` for weight names, revisions and SHA-256 hashes. After downloading the weights, you can set `HF_HUB_OFFLINE=1`.

Check that the versions and weights match the historical records. Differences in hardware, packages and kernels may cause numerical variation. Exact numerical reproduction is not guaranteed.


## 1. Rebuild the reference baseline first

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -u scripts/anomalib_patchcore_baseline.py --output results/Anomalib/Bottle_PatchCore_Baseline_Verified
cmp results/Anomalib/Bottle_PatchCore_Baseline_Verified/manifest.csv evidence/Anomalib/Bottle_PatchCore_Baseline_Verified/manifest.csv
```

This generates patchcore.pt, raw_maps.npz and manifest.csv for subsequent scripts. Historical evidence alone cannot replace this step because the large files are omitted. The CLI rejects data paths that differ from the manifest.

## 2. Run E17 once for minimal verification

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -u scripts/anomalib_patchcore_experiment.py \
  --experiment-id E17 --backbone wide_resnet50_2 --layers layer2 \
  --coreset-sampling-ratio 0.05 --train-batch-size 32 --eval-batch-size 4 \
  --seed 0 --output-dir results/Anomalib/E17_Single_Rerun
```

## 3. Rerun the five controlled experiments in sequence

```bash
bash scripts/run_anomalib_batch_size.sh results/Anomalib/Experiment_01_Rerun
bash scripts/run_anomalib_feature_layers.sh results/Anomalib/Experiment_02_Rerun
bash scripts/run_anomalib_coreset_ratio.sh results/Anomalib/Experiment_03_Rerun
bash scripts/run_anomalib_backbone.sh results/Anomalib/Experiment_04_Rerun
bash scripts/run_anomalib_lightweight.sh results/Anomalib/Experiment_05_Rerun
```

Use a new output directory that does not yet exist for each run. The scripts perform preflight checks, then generate experiment results, per-run logs and comparison plots. Exp1 uses a fixed checkpoint for the checkpoint-only comparison. In Exp2, the capacity check skipped E09 at batch size 32. The common comparison used batch size 2. High ratios in Exp3 require sufficient GPU memory. If environmental differences cause a baseline consistency check to fail, verify versions and weights first. Never edit historical results to pass the check.

