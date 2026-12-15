[English](README.md) / [繁體中文](README_ZH.md)

# Reference Papers

The core papers are available as official PDFs. If the instructor requires PDF files in the repository, check the licenses before using the download script below.

1. Karsten Roth, Latha Pemula, Joaquin Zepeda, Bernhard Schölkopf, Thomas Brox, Peter Gehler. **Towards Total Recall in Industrial Anomaly Detection.** CVPR 2022. [CVF PDF](https://openaccess.thecvf.com/content/CVPR2022/papers/Roth_Towards_Total_Recall_in_Industrial_Anomaly_Detection_CVPR_2022_paper.pdf) · [arXiv](https://arxiv.org/abs/2106.08265). Describes the PatchCore memory bank, coreset and anomaly scoring method.
2. Paul Bergmann, Michael Fauser, David Sattlegger, Carsten Steger. **MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection.** CVPR 2019. [CVF PDF](https://openaccess.thecvf.com/content_CVPR_2019/papers/Bergmann_MVTec_AD_--_A_Comprehensive_Real-World_Dataset_for_Unsupervised_Anomaly_CVPR_2019_paper.pdf). Provides background on the dataset and anomaly localization evaluation.
3. Zhikang Liu, Yiming Zhou, Yuansheng Xu, Zilei Wang. **SimpleNet: A Simple Network for Image Anomaly Detection and Localization.** CVPR 2023. [Provided reference PDF](SimpleNet_CVPR2023.pdf). Further reading only. The five PatchCore experiments in this report did not use SimpleNet.

Software and data
- [Official Anomalib GitHub repository](https://github.com/open-edge-platform/anomalib)
- [Anomalib 2.2.0 PatchCore API](https://anomalib.readthedocs.io/en/v2.2.0/markdown/guides/reference/models/image/patchcore.html)
- [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad)

Run `bash references/download_reference_papers.sh` from the repository root to obtain the two core papers as PDFs. External PDF downloads timed out during packaging, so the official links were retained. No blank or fabricated PDFs were added to the repository. After downloading, check that the PDFs open correctly and review their licenses before committing them.
