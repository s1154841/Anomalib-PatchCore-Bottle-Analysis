[English](CODE_GUIDE.md) / [繁體中文](CODE_GUIDE_ZH.md)

# 參數修改與程式追蹤

本專案已包含完整的 MVTec AD Bottle 類別資料集，位於 `datasets/bottle/`，包含訓練影像、測試影像及異常區域的 Ground Truth Masks。使用者下載或 Clone 本專案後，無須另外下載 Bottle 資料集即可進行實驗。

| 研究變因 | 本地參數 | 對應 Anomalib 原始碼 |
|---|---|---|
| Train/Eval batch | scripts/anomalib_patchcore_experiment.py L44–58、L77–78 | TimmFeatureExtractor.forward；PatchcoreModel.nearest_neighbors |
| Feature layers | 同檔 L89–94 的 layers | torch_model.py L195–248 generate_embedding / reshape_embedding |
| Coreset ratio | 同檔 coreset_sampling_ratio | torch_model.py L251–281；k_center_greedy.py L47–50、L104–131 |
| Backbone | 同檔 backbone | timm feature extractor 與模型 stage 輸出 |

本專題新增資料流、實驗 CLI、參數掃描與結果分析，並呼叫官方模型；未修改第三方核心套件。

- 訓練：只讀正常影像，固定 CNN eval/no_grad；embedding_store 收集特徵，vstack 後 Coreset。
- 推論：歐氏距離最小值為 patch score，最大 patch score 經 9 鄰域重加權；熱圖插值再高斯平滑。
- 評估：推論後才讀取標籤與真值遮罩，停用後處理/Lightning 評估路徑。
- 資源：P=H×W，D=所選 layers channels 總和，M=floor(209×P×ratio)，float32 bank bytes=4MD，距離矩陣 bytes=4BPM。

上游文件：https://anomalib.readthedocs.io/en/v2.2.0/markdown/guides/reference/models/image/patchcore.html

整理版與原始實驗程式唯一運作調整：五個 Bash runner 的 HF_HUB_OFFLINE 預設改為 0，允許首次下載，使用者可設 1 離線；實驗 Python 程式不變。歷史輸出改放 evidence/，新結果放 results/。
