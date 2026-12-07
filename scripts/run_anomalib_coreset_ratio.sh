#!/usr/bin/env bash
set -euo pipefail
root=${1:-results/Anomalib/Experiment_03_Coreset_Ratio}
mkdir "$root"
exec > >(tee "$root/run.log") 2>&1
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-0} OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 MPLCONFIGDIR=/tmp/iad-mpl PYTHONDONTWRITEBYTECODE=1
py=.venvs/anomalib-patchcore/bin/python
"$py" -u scripts/anomalib_coreset_preflight.py "$root"
needs_supplement=0
for batch in 32 16; do
  if [[ "$batch" == 16 && "$needs_supplement" == 0 ]]; then break; fi
  for entry in 'E13 0.20' 'E11 0.01' 'E12 0.05' 'E00 0.10'; do
    read -r id ratio <<< "$entry"
    if ! "$py" - "$root/resource_estimation.csv" "$batch" "$id" <<'PY'
import csv, sys
with open(sys.argv[1], newline="") as file:
    row = next(r for r in csv.DictReader(file)
               if (r["batch"], r["experiment_id"]) == tuple(sys.argv[2:]))
raise SystemExit(0 if row["status"] == "eligible" else 1)
PY
    then
      echo "Capacity skip: batch $batch $id"
      needs_supplement=1
      continue
    fi
    group="$root/batch_$batch/$id"
    mkdir -p "$group"
    for trial in 1 2 3; do
      echo "Batch $batch $id trial $trial"
      if ! "$py" -u scripts/anomalib_patchcore_experiment.py --experiment-id "$id" \
        --train-batch-size "$batch" --eval-batch-size "$batch" --coreset-sampling-ratio "$ratio" \
        --output-dir "$group/trial_$trial" > "$group/trial_$trial.console.log" 2>&1; then
        echo "Failed: batch $batch $id trial $trial"
        if rg -qi 'outofmemoryerror|CUDA out of memory' "$group/trial_$trial.console.log"; then
          echo "OOM: batch $batch $id; remaining trials skipped"
          needs_supplement=1
          break
        fi
      fi
    done
  done
done
"$py" -u scripts/diagnose_anomalib_coreset_ratio.py "$root"
"$py" -u scripts/summarize_anomalib_coreset_ratio.py "$root"
