[English](README.md) / [繁體中文](README_ZH.md)

# Anomalib PatchCore：Bottle 工業瑕疵偵測與輕量化

圖形識別期末專題。基於 [Anomalib 2.2.0](https://github.com/open-edge-platform/anomalib) 官方 PatchCore，固定 MVTec AD Bottle 資料切分，研究 Batch Size、Feature Layers、Coreset Sampling Ratio 與 Backbone 對瑕疵定位及資源使用的影響，再比較輕量配置。

## 主要結果

| 組別 | Backbone | Layers | Coreset | Eval batch | Image AUROC | Pixel AUROC | AUPRO@30% | 推論 83 張 (s) | 推論峰值 (MiB) | Bank (MiB) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E00 | WideResNet50-2 | 2+3 | 10% | 32 | 100% | 98.4132% | 93.9362% | 1.738 | 5902.8 | 125.40 |
| E16 | WideResNet50-2 | 2 | 10% | 4 | 100% | 98.7067% | 95.8840% | 1.037 | 754.6 | 41.80 |
| **E17** | WideResNet50-2 | 2 | 5% | 4 | 100% | 98.7034% | 95.8461% | 0.970 | 399.3 | 20.90 |
| E18 | ResNet18 | 2 | 5% | 4 | 100% | 98.3036% | 95.1444% | 0.879 | 359.1 | 5.22 |

精度為 seed 0/1/2 等權平均；時間與資源採 seed 0 三輪。E17 相對 E00 提升 1.9099 個百分點 AUPRO，GPU 峰值降低 93.24%，推論時間降低 44.17%。不宣稱對未見類別泛化。

![Accuracy/efficiency tradeoff](evidence/Anomalib/Experiment_05_Lightweight_PatchCore/accuracy_efficiency_tradeoff.png)

## 實驗索引

| 實驗 | 控制變因 | 結果 |
|---|---|---|
| Baseline | 預設 PatchCore | [metrics](evidence/Anomalib/Bottle_PatchCore_Baseline_Verified/metrics.csv) |
| 1 | Batch size | [summary](evidence/Anomalib/Experiment_01_Batch_Size/summary.csv) |
| 2 | Feature layers | [summary](evidence/Anomalib/Experiment_02_Feature_Layers/summary.csv) |
| 3 | Coreset | [summary](evidence/Anomalib/Experiment_03_Coreset_Ratio/summary.csv) |
| 4 | Backbone | [summary](evidence/Anomalib/Experiment_04_Backbone/summary.csv) |
| 5 | Lightweight | [summary](evidence/Anomalib/Experiment_05_Lightweight_PatchCore/summary.csv) |

92 筆歷史有效量測（Exp1:24、Exp2:27、Exp3:12、Exp4:9、Exp5:20）另有 Exp2 三筆容量預檢跳過。診斷重放另列，並非正式新增 trials。歷史證據與新重跑結果隔離；不包含 checkpoint、raw_maps.npz 和套件快照。

## 開始使用

本專案已包含完整的 MVTec AD Bottle 類別資料集，位於 `datasets/bottle/`，包含訓練影像、測試影像及異常區域的 Ground Truth Masks。使用者下載或 Clone 本專案後，無須另外下載 Bottle 資料集即可進行實驗。

- [環境與完整重現指令](docs/REPRODUCE_ZH.md)
- [原始碼對照及參數修改](docs/CODE_GUIDE_ZH.md)
- [期末研究報告](docs/REPORT_ZH.md)
- [來源與授權](NOTICE_ZH.md)

## 限制

209 張正常訓練圖與固定 83 張測試圖；標籤與遮罩只參與評估，但候選配置由同一測試集探索而來，因此存在測試集導向模型選擇。三個 seed 不能代替獨立測試。

## 離線核對與 GitHub 發布

不須 GPU 即可驗證封裝資料：

```bash
python scripts/verify_evidence.py
```
## 🌐 專題展示網站

完整專題報告包含研究方法、實驗結果、視覺化圖表與分析討論。

- [繁體中文版](https://s1154841.github.io/Anomalib-PatchCore-Bottle-Analysis/index_zh.html)
- [English Version](https://s1154841.github.io/Anomalib-PatchCore-Bottle-Analysis/)
