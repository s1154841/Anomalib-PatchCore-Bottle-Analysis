#!/usr/bin/env bash
set -euo pipefail
root=${1:-results/Anomalib/Experiment_02_Feature_Layers}
mkdir "$root"
exec > >(tee "$root/run.log") 2>&1
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-0} OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 MPLCONFIGDIR=/tmp/iad-mpl PYTHONDONTWRITEBYTECODE=1
py=.venvs/anomalib-patchcore/bin/python
"$py" -u scripts/anomalib_feature_preflight.py "$root"
for batch in 32 2; do
  for entry in 'E07 layer2' 'E08 layer3' 'E10 layer3 layer4' 'E00 layer2 layer3' 'E09 layer1 layer2'; do
    read -ra fields <<< "$entry"
    id=${fields[0]}
    if [[ "$batch" == 32 && "$id" == E09 ]]; then
      echo 'Batch 32 E09 skipped: preflight proves one distance matrix exceeds GPU capacity.'
      continue
    fi
    group="$root/batch_$batch/$id"
    mkdir -p "$group"
    for trial in 1 2 3; do
      echo "Batch $batch $id trial $trial"
      if ! "$py" -u scripts/anomalib_patchcore_experiment.py --experiment-id "$id" \
        --train-batch-size "$batch" --eval-batch-size "$batch" --layers "${fields[@]:1}" \
        --output-dir "$group/trial_$trial" > "$group/trial_$trial.console.log" 2>&1; then
        echo "Failed: batch $batch $id trial $trial"
        if rg -qi 'outofmemoryerror|CUDA out of memory' "$group/trial_$trial.console.log"; then
          echo "OOM: batch $batch $id; remaining trials skipped"
          break
        fi
      fi
    done
  done
done
echo "GPU sweep complete"
"$py" -u scripts/summarize_anomalib_feature_layers.py "$root"
