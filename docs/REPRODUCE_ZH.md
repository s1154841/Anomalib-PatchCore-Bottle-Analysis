[English](REPRODUCE.md) / [繁體中文](REPRODUCE_ZH.md)

# 重現流程（WSL2 / Linux + CUDA）

原實測：Python 3.12.16、PyTorch 2.11.0+cu128、TorchVision 0.26.0+cu128、Anomalib 2.2.0、timm 1.0.31。原環境全套件版本保留於 environment/pip-freeze-original.txt。請先備妥 GPU 驅動、Python 3.12、bash、ripgrep（rg）。

從專案根目錄：

```bash
python -m venv .venvs/anomalib-patchcore
source .venvs/anomalib-patchcore/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r environment/requirements-anomalib-patchcore.txt
python -c 'import torch, anomalib, timm; print(torch.__version__, torch.cuda.is_available())'
```

## 資料集與預訓練權重

本專案已包含完整的 MVTec AD Bottle 類別資料集，位於 `datasets/bottle/`，包含訓練影像、測試影像及異常區域的 Ground Truth Masks。使用者下載或 Clone 本專案後，無須另外下載 Bottle 資料集即可進行實驗。

資料集包含：

- Training Images：209 張正常影像。
- Testing Images：83 張影像（20 張正常、63 張異常）。
- Ground Truth Masks：63 張異常區域遮罩。
- 合計：355 張 PNG 影像及原始授權文件。

資料集來源：https://www.mvtec.com/company/research/datasets/mvtec-ad

資料集授權與使用說明見 `datasets/bottle/license.txt`、`datasets/bottle/readme.txt` 及 `datasets/bottle/README_ZH.md`。

第一次執行需連網取得 timm 預訓練權重（weight 名稱、revision 與 SHA-256 見 `evidence/Anomalib/Experiment_04_Backbone/weights.json`）；完成權重下載後可設 `HF_HUB_OFFLINE=1`。

確認所用版本及權重與歷史記錄一致。不同硬體、套件與核心可能造成數值差異，不保證逐值重現。


## 1. 先重建參考 baseline

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -u scripts/anomalib_patchcore_baseline.py --output results/Anomalib/Bottle_PatchCore_Baseline_Verified
cmp results/Anomalib/Bottle_PatchCore_Baseline_Verified/manifest.csv evidence/Anomalib/Bottle_PatchCore_Baseline_Verified/manifest.csv
```

這會產生後續腳本需要的 patchcore.pt、raw_maps.npz 與 manifest.csv。勿直接以歷史 evidence 替代，因為大型檔案未附。資料路徑與清單不同會被 CLI 拒絕。

## 2. 單次 E17（最小驗證流程）

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -u scripts/anomalib_patchcore_experiment.py \
  --experiment-id E17 --backbone wide_resnet50_2 --layers layer2 \
  --coreset-sampling-ratio 0.05 --train-batch-size 32 --eval-batch-size 4 \
  --seed 0 --output-dir results/Anomalib/E17_Single_Rerun
```

## 3. 依序重跑五項控制變因

```bash
bash scripts/run_anomalib_batch_size.sh results/Anomalib/Experiment_01_Rerun
bash scripts/run_anomalib_feature_layers.sh results/Anomalib/Experiment_02_Rerun
bash scripts/run_anomalib_coreset_ratio.sh results/Anomalib/Experiment_03_Rerun
bash scripts/run_anomalib_backbone.sh results/Anomalib/Experiment_04_Rerun
bash scripts/run_anomalib_lightweight.sh results/Anomalib/Experiment_05_Rerun
```

每次給尚未存在的輸出目錄。腳本先預檢並產生實驗結果、逐輪紀錄及比較圖。Exp1 固定 checkpoint-only 對照；Exp2 E09 batch32 曾因容量預檢跳過，其餘共同 batch2 執行；Exp3 高 ratio 要足夠顯存。若重跑環境差異造成基準一致性檢查失敗，先確認版本和權重，不要修改歷史結果來通過檢查。
