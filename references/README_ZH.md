[English](README.md) / [繁體中文](README_ZH.md)

# 參考論文 / Reference Papers

核心論文（官方可讀 PDF；若老師要求 repository 內含 PDF 實體檔，請先確認授權再使用下方下載腳本）：

1. Karsten Roth, Latha Pemula, Joaquin Zepeda, Bernhard Schölkopf, Thomas Brox, Peter Gehler. **Towards Total Recall in Industrial Anomaly Detection.** CVPR 2022. [CVF PDF](https://openaccess.thecvf.com/content/CVPR2022/papers/Roth_Towards_Total_Recall_in_Industrial_Anomaly_Detection_CVPR_2022_paper.pdf) · [arXiv](https://arxiv.org/abs/2106.08265). PatchCore 的記憶庫、Coreset 與異常分數方法。
2. Paul Bergmann, Michael Fauser, David Sattlegger, Carsten Steger. **MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection.** CVPR 2019. [CVF PDF](https://openaccess.thecvf.com/content_CVPR_2019/papers/Bergmann_MVTec_AD_--_A_Comprehensive_Real-World_Dataset_for_Unsupervised_Anomaly_CVPR_2019_paper.pdf). 資料集及異常定位評估背景。
3. Zhikang Liu, Yiming Zhou, Yuansheng Xu, Zilei Wang. **SimpleNet: A Simple Network for Image Anomaly Detection and Localization.** CVPR 2023. [提供的參考論文 PDF](SimpleNet_CVPR2023.pdf)。延伸閱讀；非本報告五項 PatchCore 實驗的模型。

軟體及資料：
- [Anomalib 官方 GitHub](https://github.com/open-edge-platform/anomalib)
- [Anomalib 2.2.0 PatchCore API](https://anomalib.readthedocs.io/en/v2.2.0/markdown/guides/reference/models/image/patchcore.html)
- [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad)

在 repo 根目錄執行 `bash references/download_reference_papers.sh` 可取得兩篇核心論文 PDF。製作整理包時外部 PDF 下載連線逾時，因此先保存官方 PDF 連結；未將空白或偽造 PDF 放入 repository。下載後確認 PDF 檔案正常開啟及授權，再提交。
