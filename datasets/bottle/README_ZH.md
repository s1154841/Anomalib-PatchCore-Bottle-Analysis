[English](README.md) / [繁體中文](README_ZH.md)

# MVTec AD Bottle

本專案已包含完整的 MVTec AD Bottle 類別資料集，位於 `datasets/bottle/`，包含訓練影像、測試影像及異常區域的 Ground Truth Masks。使用者下載或 Clone 本專案後，無須另外下載 Bottle 資料集即可進行實驗。

資料來自 [MVTec AD 官方網站](https://www.mvtec.com/company/research/datasets/mvtec-ad)，保留原始目錄結構  train/good、test/{good,broken_large,broken_small,contamination}、ground_truth/{broken_large,broken_small,contamination}。

正常訓練 209 張，測試 83 張（20 正常、20 大破損、22 小破損、21 污染）。資料來源及授權見 license.txt、readme.txt。
