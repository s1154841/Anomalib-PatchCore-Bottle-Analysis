# GitHub 正式發布

先建立自己的空白 GitHub repository，例如 anomalib-patchcore-bottle；不要初始化 README 以免與本地提交衝突。解壓縮後在含 README.md 的目錄執行：

```bash
git init -b main
git add .
git status
git commit -m "Add Anomalib PatchCore Bottle experiments and report"
git remote add origin https://github.com/YOUR_USERNAME/anomalib-patchcore-bottle.git
git push -u origin main
```

請替換 YOUR_USERNAME、確認 repository 權限、授權與可公開範圍，依 GitHub 登入方式認證，不要在指令或 README 內填入 token。若上游遠端已非空白，先檢查遠端內容，不要 force push。本包已包含 PPTX 與 HTML 報告。發布前請填寫個人資料、依需要下載核心論文及錄製 Demo 影片，確認老師具有讀取權限。本整理版未代替使用者推送或變更既有遠端。未對自建腳本自行指定開源授權，若需指定請先確認權利。
