"""Summarize Backbone runs and compare fixed test subsets."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev
from types import SimpleNamespace

import numpy as np
from sklearn.metrics import roc_auc_score
import torch
from anomalib.metrics import AUPRO

from anomalib_backbone_preflight import BACKBONES
from anomalib_patchcore_baseline import DATA, ROOT, write_csv
from summarize_anomalib_batch_size import read_csv, MEASUREMENTS

from summarize_anomalib_coreset_ratio import bars, plot_tradeoff
from summarize_anomalib_feature_layers import (
    DEFECTS, KEYS, SCORE_STATS, defect_metrics, image_comparisons, stats, typed_predictions,
)

BACKBONE_MEASUREMENTS = MEASUREMENTS + ("checkpoint_bytes", "checkpoint_mib")
COHORTS = (32,)
PHASE_KEYS = ("train_cnn_seconds", "train_pool_embed_seconds", "coreset_seconds",
              "test_cnn_seconds", "test_pool_embed_seconds", "test_nn_seconds", "test_map_seconds")


def collect(root, estimates, paths, categories, truth):
    summary, trials, per_defect, diagnostics = [], [], [], []
    representatives = {}
    reference = ROOT / "results/Anomalib/Bottle_PatchCore_Baseline_Verified"
    reference_manifest = (reference / "manifest.csv").read_bytes()
    cache = {}
    for batch in COHORTS:
        if not (root / f"batch_{batch}").is_dir():
            continue
        for group, backbone in BACKBONES.items():
            entry = estimates[batch, group]
            overview = {"batch": batch, "experiment_id": group, "backbone": backbone}
            successful, hashes = [], []
            values = {defect: [] for defect in DEFECTS}
            configs = []
            oom = False
            for trial in (1, 2, 3):
                directory = root / f"batch_{batch}/{group}/trial_{trial}"
                metric = directory / "metrics.csv"
                if not metric.is_file():
                    log = directory.parent / f"trial_{trial}.console.log"
                    error = log.read_text(errors="replace") if log.is_file() else ""
                    is_oom = "out of memory" in error.lower() or "outofmemoryerror" in error.lower()
                    oom |= is_oom
                    status = ("skipped_capacity" if entry.get("status") == "skipped_capacity" else
                              "oom" if is_oom else "failed" if error else "not_run")
                    reason = (entry["reason"] if status == "skipped_capacity" else
                              next((line.strip() for line in reversed(error.splitlines())
                                    if "error" in line.lower()), ""))
                    trials.append({**overview, "trial": trial, "status": status, "reason": reason,
                                   **dict.fromkeys(BACKBONE_MEASUREMENTS, "")})
                    continue
                config = json.loads((directory / "experiment_config.json").read_text())
                assert config["train_batch_size"] == config["eval_batch_size"] == batch
                assert config["layers"] == ["layer2", "layer3"] and config["checkpoint"] is None
                assert (config["backbone"], config["coreset_ratio"], config["num_neighbors"], config["seed"],
                        config["image_size"], config["pre_trained"]) == (backbone, 0.1, 9, 0, [256, 256], True)
                assert config["bank_shape"] == [int(entry["coreset_output"]), int(entry["vector_dimensions"])]
                assert (directory / "manifest.csv").read_bytes() == reference_manifest
                names, types, scores = typed_predictions(directory)
                assert names == paths and np.array_equal(types, categories)
                row = read_csv(metric)[0]
                row["checkpoint_bytes"] = (directory / "patchcore.pt").stat().st_size
                row["checkpoint_mib"] = row["checkpoint_bytes"] / 2**20
                trials.append({**overview, "trial": trial, "status": "ok", "reason": "", **row})
                successful.append(row)
                configs.append(config)
                hashes.append(config["bank_sha256"])
                with np.load(directory / "raw_maps.npz", allow_pickle=False) as raw:
                    maps, masks = raw["anomaly_maps"], raw["gt_masks"]
                assert np.array_equal(masks, truth) and maps.shape == truth.shape
                assert abs(float(row["image_auroc"]) - roc_auc_score(categories != "good", scores)) < 1e-10
                digest = hashlib.sha256(maps.tobytes() + scores.tobytes()).hexdigest()
                if digest not in cache:
                    print(f"Per-defect metrics for batch {batch} {group} trial {trial}", flush=True)
                    cache[digest] = {d: defect_metrics(scores, maps, masks, categories, d) for d in DEFECTS}
                for defect in DEFECTS:
                    values[defect].append(cache[digest][defect])
                representatives.setdefault((batch, group), (directory, scores))
            for defect in DEFECTS:
                per_defect.append({
                    **overview, "defect": defect, "successful_trials": len(successful), "normal_images": 20,
                    "defect_images": int(np.count_nonzero(categories == defect)),
                    "pixel_and_aupro_scope": "20 normal zero masks + selected defect image GT masks; all pixels",
                    **stats(values[defect], (*KEYS, *SCORE_STATS)),
                })
            n_banks = len(set(hashes))
            status = "ok" if len(successful) == 3 else "oom" if oom else (
                entry["status"] if entry.get("status") == "skipped_capacity" else "incomplete"
            )
            summary.append({**overview, "status": status, "successful_trials": len(successful),
                            "bank_shape": f"{entry['coreset_output']}x{entry['vector_dimensions']}",
                            "bank_mib": entry["bank_mib"], "distance_gib": entry["distance_gib"],
                            "coreset_input": entry["coreset_input"], "coreset_output": entry["coreset_output"],
                            **stats(successful, BACKBONE_MEASUREMENTS)})
            if successful:
                diagnostics.append({**overview, "distinct_bank_hashes_across_trials": n_banks,
                                    "first_trial_bank_sha256": configs[0]["bank_sha256"]})
    for diagnostic in diagnostics:
        batch, group = diagnostic["batch"], diagnostic["experiment_id"]
        base = representatives.get((batch, "E00"))
        path, scores = representatives[batch, group]
        if base:
            with np.load(base[0] / "raw_maps.npz", allow_pickle=False) as raw:
                base_maps = raw["anomaly_maps"]
            with np.load(path / "raw_maps.npz", allow_pickle=False) as raw:
                delta = float(np.abs(raw["anomaly_maps"] - base_maps).max())
            diagnostic.update(max_abs_score_delta_vs_same_batch_e00=float(np.abs(scores - base[1]).max()),
                              max_abs_map_delta_vs_same_batch_e00=delta)
        else:
            diagnostic.update(max_abs_score_delta_vs_same_batch_e00="", max_abs_map_delta_vs_same_batch_e00="")
    phase_file = root / "phase_trials.csv"
    phase_rows = read_csv(phase_file) if phase_file.is_file() else []
    for row in summary:
        phases = [p for p in phase_rows if (p["batch"], p["experiment_id"]) ==
                  (str(row["batch"]), row["experiment_id"])]
        row.update(diagnostic_phase_trials=len(phases), **stats(phases, PHASE_KEYS))
        row["projection_dimensions"] = phases[0]["projection_dimensions"] if phases else ""
    arch = {r["experiment_id"]: r for r in read_csv(root / "backbone_architecture.csv")}
    for row in summary:
        model = arch[row["experiment_id"]]
        row.update({key: model[key] for key in ("full_parameters", "extractor_parameters", "conv_macs_per_image",
                                                "weights_name", "weights_revision")})
    write_csv(root / "summary.csv", summary)
    write_csv(root / "trials.csv", trials)
    write_csv(root / "per_defect_metrics.csv", per_defect)
    write_csv(root / "diagnostics.csv", diagnostics)
    return summary, per_defect, representatives


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    estimates = {(32, r["experiment_id"]): r for r in read_csv(root / "resource_estimation.csv")}
    architecture = read_csv(root / "backbone_architecture.csv")
    ref = ROOT / "results/Anomalib/Bottle_PatchCore_Baseline_Verified"
    paths, categories, reference_scores = typed_predictions(ref)
    with np.load(ref / "raw_maps.npz", allow_pickle=False) as raw:
        truth, reference_maps = raw["gt_masks"], raw["anomaly_maps"]
    write_csv(root / "per_defect_manifest.csv", [
        {"evaluation_defect": defect, "image": path, "category": category,
         "mask": "" if category == "good" else f"ground_truth/{category}/{Path(path).stem}_mask.png"}
        for defect in DEFECTS for path, category in zip(paths, categories) if category in ("good", defect)
    ])
    summary, per_defect, reps = collect(root, estimates, paths, categories, truth)
    if (32, "E00") in reps:
        path, scores = reps[32, "E00"]
        np.testing.assert_array_equal(scores, reference_scores)
        with np.load(path / "raw_maps.npz", allow_pickle=False) as raw:
            np.testing.assert_array_equal(raw["anomaly_maps"], reference_maps)
        (root / "baseline_check.json").write_text('{"scores_match":true,"heatmaps_match":true}\n')
    config = json.loads((ref / "settings.json").read_text())
    for key in ("bank_shape", "backbone"):
        config.pop(key)
    (root / "experiment_config.json").write_text(json.dumps({
        "fixed": config, "backbones": BACKBONES,
        "weights": json.loads((root / "weights.json").read_text()),
        "trials_per_setting": 3, "pre_trained": True, "num_workers": 4, "shuffle": False,
        "no_external_warmup": True, "reference_manifest": str(ref / "manifest.csv"),
        "phases": "Separate fresh diagnostic processes; CUDA event totals and synchronized Coreset host time excluding stack.",
        "macs": "Conv2d only, counted in executed PatchCore extractor with batch 1 at 256x256. One MAC is two FLOPs.",
        "per_defect_scope": "Each defect category plus the same 20 normal test images for all metrics.",
    }, indent=2) + "\n")
    bars(root, summary, "auroc_comparison.png", [(k, t) for k, t in zip(KEYS, ("Image AUROC (%)", "Pixel AUROC (%)", "AUPRO@30% (%)"))], True)
    bars(root, summary, "runtime_comparison.png", [("fit_seconds", "Formal fit (s)"),
        ("inference_seconds", "Formal inference (s)"), ("metric_seconds", "Formal metrics (s)")])
    bars(root, summary, "gpu_memory_comparison.png", [("fit_peak_gpu_allocated_mib", "Fit peak (MiB)"),
                                                      ("inference_peak_gpu_allocated_mib", "Inference peak (MiB)")])
    bank_rows = [{**r, "bank_mean": r["bank_mib"] if r["successful_trials"] else "", "bank_sd": 0} for r in summary]
    bars(root, bank_rows, "memory_bank_size_comparison.png", [("bank", "Bank (MiB)")])
    bars(root, per_defect, "per_defect_comparison.png", [(k, t) for k, t in zip(KEYS, ("Image AUROC (%)", "Pixel AUROC (%)", "AUPRO@30% (%)"))], True)
    model_rows = [{**r, "batch": 32,
                   "full_mean": int(r["full_parameters"]) / 1e6, "full_sd": 0,
                   "extractor_mean": int(r["extractor_parameters"]) / 1e6, "extractor_sd": 0,
                   "macs_mean": int(r["conv_macs_per_image"]) / 1e9, "macs_sd": 0}
                  for r in architecture]
    bars(root, model_rows, "model_parameter_comparison.png", [
        ("full", "Full parameters (M)"), ("extractor", "Extractor parameters (M)"), ("macs", "Conv GMAC / image"),
    ])
    if any(r["diagnostic_phase_trials"] for r in summary):
        bars(root, summary, "diagnostic_train_phases.png", [
            ("train_cnn_seconds", "Train CNN (s)"), ("train_pool_embed_seconds", "Train pooling and embedding (s)"),
            ("coreset_seconds", "Coreset sampling (s)"),
        ])
        bars(root, summary, "diagnostic_inference_phases.png", [
            ("test_cnn_seconds", "Test CNN (s)"), ("test_pool_embed_seconds", "Test pooling and embedding (s)"),
            ("test_nn_seconds", "Nearest neighbors (s)"), ("test_map_seconds", "Heatmap generation (s)"),
        ])
    plot_tradeoff(root, summary)
    image_comparisons(root, reps, paths, categories, truth)
    print(f"Verified and summarized {sum(r['successful_trials'] for r in summary)} successful trials.", flush=True)


if __name__ == "__main__":
    main()
