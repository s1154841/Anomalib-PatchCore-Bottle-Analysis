#!/usr/bin/env bash
set -euo pipefail
root=${1:-results/Anomalib/Experiment_01_Batch_Size}
ref=results/Anomalib/Bottle_PatchCore_Baseline_Verified
mkdir "$root"
exec > >(tee "$root/run.log") 2>&1
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-0} OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 MPLCONFIGDIR=/tmp/iad-mpl PYTHONDONTWRITEBYTECODE=1
py=.venvs/anomalib-patchcore/bin/python
for entry in 'E00 32 32' 'E01 4 32' 'E02 8 32' 'E03 16 32' 'E04 32 4' 'E05 32 8' 'E06 32 16'; do
  read -r id train test <<< "$entry"
  mkdir "$root/$id"
  extra=()
  case "$id" in E04|E05|E06) extra=(--checkpoint "$ref/patchcore.pt");; esac
  for trial in 1 2 3; do
    dest="$root/$id/trial_$trial"
    echo "$id trial $trial"
    if "$py" -u scripts/anomalib_patchcore_experiment.py --experiment-id "$id" --train-batch-size "$train" --eval-batch-size "$test" --output-dir "$dest" "${extra[@]}" > "$root/$id/trial_$trial.console.log" 2>&1; then
      if [[ "$id" == E00 && "$trial" == 1 ]]; then
        "$py" - "$ref" "$dest" <<'PY'
import csv, json, sys
from pathlib import Path
import numpy as np
ref, new = map(Path, sys.argv[1:])
def values(path, name):
    return list(csv.DictReader((path / name).open()))
assert (ref/'manifest.csv').read_bytes() == (new/'manifest.csv').read_bytes()
def score(path):
    return [float(r['anomaly_score']) for r in values(path,'predictions.csv')]
np.testing.assert_allclose(score(ref), score(new), atol=1e-5, rtol=1e-5)
with np.load(ref/'raw_maps.npz') as a, np.load(new/'raw_maps.npz') as b:
    np.testing.assert_array_equal(a['gt_masks'], b['gt_masks'])
    np.testing.assert_allclose(a['anomaly_maps'], b['anomaly_maps'], atol=1e-5, rtol=1e-5)
    max_map_delta = float(np.max(np.abs(a['anomaly_maps']-b['anomaly_maps'])))
keys=('image_auroc','pixel_auroc','aupro_30')
np.testing.assert_allclose([float(values(ref,'metrics.csv')[0][k]) for k in keys],
                           [float(values(new,'metrics.csv')[0][k]) for k in keys],atol=1e-6,rtol=0)
(new/'baseline_check.json').write_text(json.dumps({'passed': True,'max_map_delta':max_map_delta,
    'max_score_delta':float(np.max(np.abs(np.array(score(ref))-score(new))))},indent=2)+'\n')
PY
      fi
    else
      echo "Failed: $id trial $trial"
      if [[ "$id" == E00 && "$trial" == 1 ]]; then exit 1; fi
    fi
  done
done

# Measure the E00 evaluation control with the same checkpoint-only path as E04–E06.
for trial in 1 2 3; do
  echo "E00 checkpoint-only trial $trial"
  "$py" -u scripts/anomalib_patchcore_experiment.py --experiment-id E00 \
    --train-batch-size 32 --eval-batch-size 32 --checkpoint "$ref/patchcore.pt" \
    --output-dir "$root/E00/eval_trial_$trial" > "$root/E00/eval_trial_$trial.console.log" 2>&1
done
"$py" scripts/summarize_anomalib_batch_size.py "$root"
"$py" -u scripts/diagnose_anomalib_batch_size.py "$root" > "$root/feature_diagnostics.log" 2>&1
