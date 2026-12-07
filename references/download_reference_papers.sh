#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
download() {
  local url="$1" name="$2"
  if [[ -e "$name" ]]; then echo "Already exists: $name"; return; fi
  local tmp
  tmp=$(mktemp)
  if curl --fail --location --retry 2 --max-time 120 --output "$tmp" "$url" && [[ "$(head -c 5 "$tmp")" == '%PDF-' ]]; then
    mv "$tmp" "$name"
  else
    rm -f "$tmp"
    echo "Failed to download valid PDF: $name" >&2
    return 1
  fi
}
download 'https://openaccess.thecvf.com/content/CVPR2022/papers/Roth_Towards_Total_Recall_in_Industrial_Anomaly_Detection_CVPR_2022_paper.pdf' 'PatchCore_CVPR2022.pdf'
download 'https://openaccess.thecvf.com/content_CVPR_2019/papers/Bergmann_MVTec_AD_--_A_Comprehensive_Real-World_Dataset_for_Unsupervised_Anomaly_CVPR_2019_paper.pdf' 'MVTec_AD_CVPR2019.pdf'
