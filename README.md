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

92 筆歷史有效量測（Exp1:24、Exp2:27、Exp3:12、Exp4:9、Exp5:20）另有 Exp2 三筆容量預檢跳過。診斷重放另列，並非正式新增 trials。歷史證據與新重跑結果隔離；不包含 checkpoint、raw_maps.npz、完整資料集和套件快照。

## 開始使用

- [環境與完整重現指令](docs/REPRODUCE.md)
- [原始碼對照及參數修改](docs/CODE_GUIDE.md)
- [期末研究報告](docs/REPORT.md)
- [來源與授權](NOTICE.md)

## 限制

209 張正常訓練圖與固定 83 張測試圖；標籤與遮罩只參與評估，但候選配置由同一測試集探索而來，因此存在測試集導向模型選擇。三個 seed 不能代替獨立測試。

## 離線核對與 GitHub 發布

不須 GPU 即可驗證封裝資料：

```bash
python scripts/verify_evidence.py
```

報告亦提供 [HTML](index.html)、[PDF](docs/REPORT.pdf) 與 [PPTX](presentation/Anomalib_PatchCore_Presentation.pptx)。本專案為待發布的 GitHub 整理版，未推送至任何遠端。建立自己的空白 repository 後，將根目錄內容提交（先確認 NOTICE 與個人公開設定）。完整上傳指令見 [發布說明](docs/PUBLISH.md)。

## 期末繳交檔案（依老師七項要求）

| 要求 | 檔案或目錄 |
|---|---|
| 1. Final Project Report | [網頁報告（老師提供之模板）](index.html)、[PDF](docs/REPORT.pdf)、[Word](docs/REPORT.docx) |
| 2. Reference Papers | [論文索引及官方 PDF](references/README.md)、已附 SimpleNet 論文 |
| 3. Presentation Slides | [期末 PPTX](presentation/Anomalib_PatchCore_Presentation.pptx) |
| 4. Source Code | [scripts/](scripts/)、[程式索引](docs/CODE_GUIDE.md) |
| 5. Experimental Results | [evidence/Anomalib/](evidence/Anomalib/)：92 筆正式實驗量測及圖表 |
| 6. README.md | 本檔案；[詳細重現方式](docs/REPRODUCE.md) |
| 7. Supporting Files | [環境](environment/)、[資料集說明](datasets/bottle/)、[授權](NOTICE.md)、[繳交檢查清單](docs/SUBMISSION_CHECKLIST.md) |

正式提交前須填入個人姓名與學號，確認論文 PDF、repository 可見權限與所有連結。老師的 HTML 報告模板已依本題目修改，開啟 index.html 即可瀏覽。若啟用 GitHub Pages，可另外提供網頁報告網址；期末繳交指定的是 repository 網址。
