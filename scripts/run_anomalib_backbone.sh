#!/usr/bin/env bash
set -euo pipefail
root=${1:-results/Anomalib/Experiment_04_Backbone}
mkdir "$root"
exec > >(tee "$root/run.log") 2>&1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 MPLCONFIGDIR=/tmp/iad-mpl PYTHONDONTWRITEBYTECODE=1
py=.venvs/anomalib-patchcore/bin/python
"$py" -u scripts/anomalib_backbone_preflight.py "$root"
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-0}
for entry in 'E14 resnet18' 'E15 resnet50' 'E00 wide_resnet50_2'; do
  read -r id backbone <<< "$entry"
  group="$root/batch_32/$id"
  mkdir -p "$group"
  for trial in 1 2 3; do
    echo "$id trial $trial"
    if ! "$py" -u scripts/anomalib_patchcore_experiment.py --experiment-id "$id" --backbone "$backbone" \
          --layers layer2 layer3 --train-batch-size 32 --eval-batch-size 32 --image-size 256 256 \
          --num-neighbors 9 --seed 0 --coreset-sampling-ratio 0.1 \
          --output-dir "$group/trial_$trial" > "$group/trial_$trial.console.log" 2>&1; then
      echo "Failed: $id trial $trial"
      if rg -qi 'outofmemoryerror|CUDA out of memory' "$group/trial_$trial.console.log"; then break; fi
    fi
  done
done
"$py" -u scripts/diagnose_anomalib_backbone.py "$root"
"$py" -u scripts/summarize_anomalib_backbone.py "$root"
