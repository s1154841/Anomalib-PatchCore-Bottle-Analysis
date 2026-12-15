[English](REPORT.md) / [繁體中文](REPORT_ZH.md)

# Anomalib PatchCore 工業瑕疵偵測與輕量化分析
圖形識別期末專題｜MVTec AD Bottle｜2026 年 12 月

## 摘要
本研究使用官方 Anomalib 2.2.0 的 PatchCore，針對固定 MVTec AD Bottle 資料切分，分析 Batch Size、Feature Layers、Coreset Sampling Ratio 與 Backbone 對異常偵測精度、定位品質及硬體資源的影響，再將單因素結果組合成三種輕量候選。記憶庫完全由 209 張正常圖建立，83 張測試圖只用於評估。五項實驗共保留 92 筆正式有效量測，另有診斷取樣與分階段計時。
所有有效組別的 Image AUROC 均達 100%，但定位表現及成本仍有差異。輕量配置 E17（WideResNet50-2、layer2、5% coreset、train/eval batch 32/4）之三 seed 平均 AUPRO 為 95.8461%，相較基準 E00 的 93.9362% 提升 1.9099 個百分點；seed 0 推論 GPU 峰值從 5,902.8 降至 399.3 MiB，推論時間從 1.738 降至 0.970 秒。在本資料切分及指定資源指標下，E17 是具有吸引力的折衷配置。候選選擇曾利用同一測試集，因此不將結果解讀為獨立泛化證據。

## 1. 研究動機與方法
工業檢測中，缺陷樣本通常比正常樣本少，且缺陷型態不一定事先已知。PatchCore [1] 以正常影像的局部特徵建立 Memory Bank（記憶庫），測試時比較局部特徵與正常代表向量間的距離。與直接訓練二元分類器不同，本實作的預訓練 CNN 權重固定，建庫無 optimizer 或反向傳播。研究問題為：哪些設定能降低資源成本，並維持或改善影像辨識與像素定位？
本研究使用 Anomalib 官方發行版 [2]，新增固定資料清單、實驗 CLI、預檢、批次測試、分階段診斷與結果繪圖腳本；未修改 Anomalib 的核心模型程式，也未將原作者 PatchCore 或 SimpleNet 的不同實作混為此次基準。使用控制變因方式先測四項參數，再以候選組合驗證精度與效率。

## 2. 資料與評估方法
本專案已包含完整的 MVTec AD Bottle 類別資料集，位於 `datasets/bottle/`，包含訓練影像、測試影像及異常區域的 Ground Truth Masks。使用者下載或 Clone 本專案後，無須另外下載 Bottle 資料集即可進行實驗。

資料採 MVTec AD Bottle [3]，訓練與測試路徑互斥，檔名排序固定，所有正式設定使用同一清單。

| 切分 | 正常 | 大破損 | 小破損 | 污染 | 總數 |
|---|---:|---:|---:|---:|---:|
| 訓練 train/good | 209 | 0 | 0 | 0 | 209 |
| 測試 test | 20 | 20 | 22 | 21 | 83 |

輸入 Resize 至 256×256，採 ImageNet 正規化。建庫時僅讀取正常影像；測試標籤和遮罩在推論後才用於計算指標，正常影像採全零遮罩。停用 Anomalib 的後處理和 Lightning 驗證路徑，避免以測試標籤校準閾值。
Image AUROC 衡量正常與異常影像分數排序；Pixel AUROC 衡量像素級正負樣本排序；AUPRO@30% 衡量連通缺陷區域的平均覆蓋率在 FPR 0 至 0.30 的曲線面積（正規化後）。這些是排序及區域定位指標，100% Image AUROC 並不代表固定閾值分類、精確遮罩或不同資料集也能達到 100%。
環境為 WSL2、Python 3.12.16、PyTorch 2.11.0+cu128、TorchVision 0.26.0+cu128、CUDA 12.8、Anomalib 2.2.0、timm 1.0.31。各輪新程序、固定順序、4 workers、計時前後 CUDA 同步，依階段重設 max_memory_allocated；沒有額外暖機。建庫及推論時間包括讀圖、前處理、資料搬移、模型運算，推論含將結果傳回 CPU；權重下載、寫檔、指標計算不納入兩階段時間。時間以三輪平均與樣本標準差表示；跨 seed 精度另行統計。GPU 峰值是 PyTorch 已配置 bytes，不等於顯示卡總使用量。

## 3. PatchCore 架構、數學與程式修改
特徵擷取器從預訓練 backbone 取得選定特徵層，經 3×3 平均池化（stride 1、padding 1），以第一層尺寸對齊其餘層（bilinear 插值），沿 channel 串接。假設每張影像有 P=H×W 個 patch、D 維嵌入，209 張正常影像共有 N=209P 個向量；取樣比例 r 會選出 M=floor(rN) 個代表向量。KCenterGreedy 先以 sparse random projection 降低選點計算成本，基準資料中投影為 303 維，再以貪婪距離更新選擇代表點，最後儲存原始 D 維向量。
測試階段，每個 patch 與 Memory Bank 做歐氏距離查詢，取最近點距離作為 patch 異常分數。影像分數使用最大 patch 分數，依 9 鄰域支持點重加權；熱圖上採樣至影像尺寸並以高斯平滑。float32 Bank 理論容量為 4MD bytes；單一距離矩陣為 4BPM bytes，其中 B 是推論 batch。矩陣乘法工作量與 B×P×M×D 成正比；實際峰值還包括特徵與暫存。
Baseline E00 的 layer2 為 512×32×32、layer3 為 1,024×16×16，對齊後為 1,536×32×32，P=1,024、D=1,536、N=214,016、M=21,401。Bank 125.40 MiB；B=32 距離矩陣為 32,768×21,401，約 2.612 GiB。GPU 峰值實測 5,902.8 MiB。
| 修改項目 | 實驗腳本 CLI | 上游實作與影響 |
|---|---|---|
| Batch | --train-batch-size、--eval-batch-size | DataLoader；nearest_neighbors，改變 B |
| Layers | --layers layer2 layer3 | generate_embedding、reshape_embedding，改變 P、D |
| Coreset | --coreset-sampling-ratio 0.1 | subsample_embedding、KCenterGreedy，改變 M |
| Backbone | --backbone wide_resnet50_2 | TimmFeatureExtractor，改變特徵及 D |

本地 scripts/anomalib_patchcore_experiment.py L44–58 定義 CLI，L77–78 建立 DataLoader，L89–94 呼叫 Patchcore 並停用後處理。Anomalib torch_model.py L160–174 擷取、池化並收集特徵；L195–248 對齊、串接與展平；L251–281 合併及取樣；L284–346 計算歐氏距離與最近鄰；L348–405 計算影像分數。k_center_greedy.py L47–50、L104–131 為取樣比例及貪婪迴圈；anomaly_map.py L53–83 為熱圖重建。行號以封裝的 2.2.0 快照為準。完整程式可見 GitHub 整理版的 scripts/ 與 docs/CODE_GUIDE_ZH.md。

## 4. Baseline 與控制變因結果
### 4.1 基準模型
E00 初次完整驗證採 WideResNet50-2、layer2/layer3、10% coreset、9 鄰域、train/eval batch 32/32、seed 0。Image AUROC 100.0000%、Pixel AUROC 98.4063%、AUPRO 93.9724%；建庫 27.00 秒、83 張推論 2.37 秒，GPU 峰值建庫/推論 2,605.0/5,902.8 MiB。後續新程序三輪平均代表各實驗的同輪次比較，不混用首次基準單輪時間。既有紀錄顯示 E00 重跑逐張分數與原始熱圖一致。
### 4.2 Experiment 1：Batch Size
固定 E00 checkpoint 推論，避免不同記憶庫干擾。24 筆正式量測包含訓練 batch 4/8/16/32 與 checkpoint-only 推論 batch 4/8/16/32。

| Eval batch | 推論 83 張（秒） | GPU 峰值（MiB） | 吞吐量（張/秒） |
|---:|---:|---:|---:|
| 4 | 1.627 ± 0.004 | 940.0 | 51.02 |
| 8 | 1.798 ± 0.075 | 1,649.8 | 46.22 |
| 16 | 1.870 ± 0.051 | 3,067.3 | 44.40 |
| 32 | 2.013 ± 0.007 | 5,903.4 | 41.23 |

推論 batch 4 比 batch 32 的 GPU 峰值少約 84.1%，且本機吞吐量較高。距離矩陣規模與 B 成正比；固定測試圖時總查詢數不變，實際速度仍取決於核心效率、批次啟動與資料搬移，不能推廣為所有硬體的小 batch 一定最快。
訓練 batch 4 至 32 的建庫 GPU 峰值皆為 2,605.0 MiB，原因是所有正常特徵仍會集中堆疊及取樣。特徵平均絕對差約 0.00024–0.00025，造成部分 coreset 選點不同，但三次輪內指紋可重現；固定 Bank 的最大逐圖分數差低於 0.005，排序仍維持。PatchCore 不更新 CNN 權重，因此不存在一般 SGD 批次大小的學習率解釋。
### 4.3 Experiment 2：Feature Layers
考量 E09 的 batch 32 預檢超過 GPU 容量，以五組共同 batch 2 做公平比較。下表為各組三次量測，所有 Image AUROC 均為 100%。

| 組別、Layers | P | D | Pixel AUROC | AUPRO | 建庫(s) | Bank(MiB) |
|---|---:|---:|---:|---:|---:|---:|
| E00 2+3 | 1,024 | 1,536 | 98.4061% | 93.9780% | 25.10 | 125.40 |
| E07 2 | 1,024 | 512 | 98.7107% | 95.9451% | 25.25 | 41.80 |
| E08 3 | 256 | 1,024 | 97.7041% | 89.8375% | 3.28 | 20.90 |
| E09 1+2 | 4,096 | 768 | 98.7291% | 96.3522% | 399.87 | 250.80 |
| E10 3+4 | 256 | 3,072 | 97.5786% | 88.4593% | 3.40 | 62.70 |

較淺層具有較密的空間格點，較可能保留小破損的局部資訊；深層格點較疏、語意與感受野不同，因此可能使定位較粗。實驗不能將各影響獨立拆開。E09 AUPRO 最高，但建庫為 E07 的約 15.8 倍；batch 32 的單一距離矩陣估算 41.80 GiB，屬資源預檢跳過而非實際 CUDA OOM。E07 維持 1,024 patches，D 降至三分之一，兼顧定位及資源，且污染類 AUPRO 高於 E09。
### 4.4 Experiment 3：Coreset Sampling Ratio
固定 batch 32、layer2/layer3、WideResNet50-2 並比較 1%、5%、10%、20%，每組三次。

| Ratio | Pixel AUROC | AUPRO | 建庫(s) | 推論峰值(MiB) | 正常涵蓋平均L2 |
|---:|---:|---:|---:|---:|---:|
| 1% | 98.3704% | 93.3465% | 4.142 | 972.8 | 18.9814 |
| 5% | 98.3996% | 93.8719% | 13.044 | 3,164.0 | 14.6176 |
| 10% | 98.4063% | 93.9724% | 24.564 | 5,902.8 | 12.2790 |
| 20% | 98.4167% | 93.9306% | 46.792 | 11,377.0 | 9.4307 |

四比例的 Bank 向量數依序為 2,140、10,700、21,401、42,803，較小 Bank 為較大 Bank 的有序前綴。固定 4,096 個正常訓練 query 的最近距離平均與 P95 均下降，支持涵蓋率改善；但測試定位並未隨比例單調上升。較大的正常集合同時可能降低正常和異常 patch 的分數，AUROC/AUPRO 考量的是排序及區域覆蓋，並非正常距離單一指標。10% 到 20% 的 AUPRO 下降 0.0418 個百分點，推論峰值近倍增，故以 5% 作為後續輕量化候選。
### 4.5 Experiment 4：Backbone
固定 layer2/layer3、batch32、10% coreset；各三次正式量測。三者皆為 1,024 patches/圖，Bank 向量數 21,401，不同 D 影響內積計算與 Bank 容量。

| Backbone | D | CNN擷取參數(M) | AUPRO | Bank(MiB) | 推論(s) |
|---|---:|---:|---:|---:|---:|
| WideResNet50-2 | 1,536 | 24.86 | 93.9724% | 125.40 | 1.661 |
| ResNet18 | 384 | 2.78 | 92.4262% | 31.35 | 1.528 |
| ResNet50 | 1,536 | 8.54 | 93.4934% | 125.40 | 1.715 |

WideResNet50-2 的整體定位最佳，ResNet18 擷取器參數較少、Bank 容量降至四分之一，正式推論平均最快。三者距離矩陣同為 2.612 GiB，僅 D 不同，不能預期推論 GPU 峰值等比例下降。分階段診斷的 Coreset 時間皆約 22.6–22.7 秒，因此 CNN 計算量降低仍無法大幅縮短完整建庫。不同 timm 預訓練權重配方也是同時變動因素，不將結果完全歸因於網路寬度或深度。

## 5. Experiment 5：輕量化配置比較
四組均固定 train batch32、256×256、9 鄰域，每次重建 Bank。seed0 各三輪、seed1與2各一輪，共20次正式量測。跨 seed 精度取 seed0 第一輪與 seed1、2 各一輪等權平均；時間和硬體成本使用 seed0 三次平均。

| 組別 | Backbone | Layers | Coreset | Eval batch |
|---|---|---|---:|---:|
| E00 | WideResNet50-2 | 2+3 | 10% | 32 |
| E16 | WideResNet50-2 | 2 | 10% | 4 |
| E17 | WideResNet50-2 | 2 | 5% | 4 |
| E18 | ResNet18 | 2 | 5% | 4 |

| 組別 | Pixel AUROC 平均±SD(%) | AUPRO 平均±SD(%) | 建庫(s) | 推論(s) | GPU峰值(MiB) |
|---|---:|---:|---:|---:|---:|
| E00 | 98.4132 ± 0.0067 | 93.9362 ± 0.0333 | 24.229 | 1.738 | 5902.8 |
| E16 | 98.7067 ± 0.0051 | 95.8840 ± 0.0586 | 24.155 | 1.037 | 754.6 |
| E17 | 98.7034 ± 0.0103 | 95.8461 ± 0.0337 | 13.131 | 0.970 | 399.3 |
| E18 | 98.3036 ± 0.0088 | 95.1444 ± 0.0778 | 12.997 | 0.879 | 359.1 |

所有組別在三個 seed 的 Image AUROC 均為100%。E17 相對 E00，建庫減少45.81%、推論減少44.17%、推論 GPU 峰值減少93.24%、Bank 從125.40降至20.90 MiB（−83.33%），Checkpoint 從220.50降至36.75 MiB。E17 相對 E16 只改變 ratio，平均 AUPRO 低0.0379個百分點，Bank 減半、建庫時間減45.64%、推論 GPU 峰值減47.09%。差距僅描述這三個 seed，不能宣稱統計等效。E18 速度及容量最優，但 Pixel AUROC 比 E00 低約0.11個百分點，且污染定位退步。
Pareto 判定最大化三 seed 平均 AUPRO，最小化 seed0 平均推論時間、推論 GPU 峰值、Bank 容量。E16–E18 在各指定維度都優於 E00 且彼此不支配。在精度與資源都重要的情境，E17 為本次建議配置。

| 分瑕疵 AUPRO(%) | E00 | E16 | E17 | E18 |
|---|---:|---:|---:|---:|
| 大破損 | 96.9179 | 97.7888 | 97.7414 | 97.4257 |
| 小破損 | 97.3012 | 98.2992 | 98.2653 | 98.1053 |
| 污染 | 95.9881 | 96.6967 | 96.7394 | 95.2124 |

分瑕疵子集採相同 20 張正常圖與該類所有異常圖。E17 三類 AUPRO 皆高於 E00；E18 破損定位有所改善，但污染 AUPRO 低0.7757個百分點，污染最低異常分數與正常最高分平均間距只剩0.243原始分數單位。各組分數尺度不同，不直接跨模型比較絕對間距；以同組分離程度與定位指標共同判讀。

## 6. 研究限制、重現性與結論
本研究以實測證據說明資源消耗與模型設定的關係，而非提出新模型。雖然測試標籤與遮罩未參與建庫或閾值校準，候選參數來自對同一 Bottle 測試集的探索，存在測試集導向的模型選擇問題。三 seed 描述相同切分下的取樣穩健性，無法代替獨立驗證。本結論限於 Bottle、所記錄流程；不同缺陷、資料規模、GPU 與預訓練權重的效果有待驗證。
重現的程式、版本、歷史 CSV、逐輪 predictions、設定、日誌、圖表保留在 GitHub 整理版；權重與大型 raw map 不附，依 docs/REPRODUCE_ZH.md 重建 baseline 後執行各實驗。整理階段只核對封裝及數值一致性，未重新執行 CUDA 模型；Pixel AUROC/AUPRO 無法在缺少原始全量熱圖時獨立重算。
結論：在本資料切分，減小 eval batch 能降低距離矩陣峰值；layer2 可改善定位並降低 D；增加 coreset 能改善正常涵蓋，但定位不一定單調增加；backbone 的架構與預訓練權重亦影響特徵表示及資源。E17 以較小 Bank 與推論 GPU 峰值，保留 E16 接近的平均 AUPRO，更適合作為後續獨立資料驗證的起點。

## 參考文獻
[1] K. Roth et al., “Towards Total Recall in Industrial Anomaly Detection,” CVPR, 2022. https://arxiv.org/abs/2106.08265
[2] Anomalib v2.2.0, PatchCore Model documentation and source. https://github.com/open-edge-platform/anomalib ; https://anomalib.readthedocs.io/en/v2.2.0/markdown/guides/reference/models/image/patchcore.html
[3] P. Bergmann et al., “MVTec AD: A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection,” CVPR, 2019. https://www.mvtec.com/company/research/datasets/mvtec-ad
[4] 本專題歷史實驗紀錄，evidence/Anomalib/ 下 Bottle_PatchCore_Baseline_Verified 與 Experiment_01–05 的 summary.csv、trials.csv、診斷資料、權重來源及程式設定。
