#!/usr/bin/env bash
set -euo pipefail
root=${1:-results/Anomalib/Experiment_05_Lightweight_PatchCore}
mkdir "$root"
exec > >(tee "$root/run.log") 2>&1
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-0} OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 MPLCONFIGDIR=/tmp/iad-mpl PYTHONDONTWRITEBYTECODE=1
py=.venvs/anomalib-patchcore/bin/python
"$py" -u scripts/anomalib_lightweight_preflight.py "$root"
for seed in 0 1 2; do
  for entry in 'E00 wide_resnet50_2 0.10 32 layer2 layer3' 'E16 wide_resnet50_2 0.10 4 layer2' 'E17 wide_resnet50_2 0.05 4 layer2' 'E18 resnet18 0.05 4 layer2'; do
    read -ra fields <<< "$entry"
    id=${fields[0]}
    group="$root/seed_$seed/$id"
    mkdir -p "$group"
    repeats=1
    if [[ "$seed" == 0 ]]; then repeats=3; fi
    for trial in $(seq "$repeats"); do
      echo "Seed $seed $id trial $trial"
      if ! "$py" -u scripts/anomalib_patchcore_experiment.py --experiment-id "$id" \
          --backbone "${fields[1]}" --coreset-sampling-ratio "${fields[2]}" \
          --train-batch-size 32 --eval-batch-size "${fields[3]}" --layers "${fields[@]:4}" \
          --image-size 256 256 --num-neighbors 9 --seed "$seed" \
          --output-dir "$group/trial_$trial" > "$group/trial_$trial.console.log" 2>&1; then
        echo "Failed: seed $seed $id trial $trial"
        if rg -qi 'outofmemoryerror|CUDA out of memory' "$group/trial_$trial.console.log"; then break; fi
      fi
    done
  done
done
"$py" -u scripts/summarize_anomalib_lightweight.py "$root"
