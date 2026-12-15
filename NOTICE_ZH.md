[English](NOTICE.md) / [繁體中文](NOTICE_ZH.md)

# Attribution and usage

研究使用官方 Anomalib 2.2.0（https://github.com/open-edge-platform/anomalib）及 timm 1.0.31。未重新分發第三方套件原始碼或權重。原始自建實驗腳本的權利由其作者保留；本整理版不擅自指定軟體開源授權。

MVTec AD 來源：MVTec Software GmbH，https://www.mvtec.com/company/research/datasets/mvtec-ad 。MVTec AD 資料依 CC BY-NC-SA 4.0 授權（詳見 datasets/bottle/license.txt）。evidence 中含以原始 Bottle 影像與遮罩生成之熱圖／圖像疊圖，圖像素材及其改作依原 CC BY-NC-SA 4.0 條件提供，僅供非商業用途、需保留 attribution 與相同授權。本專案未附模型權重。

本專案已包含完整的 MVTec AD Bottle 類別資料集，位於 `datasets/bottle/`，包含訓練影像、測試影像及異常區域的 Ground Truth Masks。使用者下載或 Clone 本專案後，無須另外下載 Bottle 資料集即可進行實驗。

PatchCore 方法：K. Roth et al., Towards Total Recall in Industrial Anomaly Detection, CVPR 2022, https://arxiv.org/abs/2106.08265 。
