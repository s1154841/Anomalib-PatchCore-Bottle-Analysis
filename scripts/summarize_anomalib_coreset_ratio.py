"""Summarize Coreset Ratio cohorts and compare fixed test subsets."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score
import torch
from anomalib.metrics import AUPRO

from anomalib_coreset_preflight import RATIOS
from anomalib_patchcore_baseline import DATA, ROOT, write_csv
from summarize_anomalib_batch_size import read_csv, MEASUREMENTS

from summarize_anomalib_feature_layers import (
    DEFECTS, KEYS, SCORE_STATS, defect_metrics, stats, typed_predictions,
)

CORESET_MEASUREMENTS = MEASUREMENTS + ("checkpoint_bytes", "checkpoint_mib")
COHORTS = (32, 16)


def collect(root, estimates, paths, categories, truth):
    summary, trials, per_defect, diagnostics = [], [], [], []
    representatives = {}
    reference = ROOT / "results/Anomalib/Bottle_PatchCore_Baseline_Verified"
    reference_manifest = (reference / "manifest.csv").read_bytes()
    cache = {}
    for batch in COHORTS:
        if not (root / f"batch_{batch}").is_dir():
            continue
        for group, ratio in sorted(RATIOS.items(), key=lambda item: item[1]):
            entry = estimates[batch, group]
            overview = {"batch": batch, "experiment_id": group, "ratio": ratio}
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
                    status = ("skipped_capacity" if entry["status"] == "skipped_capacity" else
                              "oom" if is_oom else "failed" if error else "not_run")
                    reason = (entry["reason"] if status == "skipped_capacity" else
                              next((line.strip() for line in reversed(error.splitlines())
                                    if "error" in line.lower()), ""))
                    trials.append({**overview, "trial": trial, "status": status, "reason": reason,
                                   **dict.fromkeys(CORESET_MEASUREMENTS, "")})
                    continue
                config = json.loads((directory / "experiment_config.json").read_text())
                assert config["train_batch_size"] == config["eval_batch_size"] == batch
                assert config["layers"] == ["layer2", "layer3"] and config["checkpoint"] is None
                assert (config["backbone"], config["coreset_ratio"], config["num_neighbors"], config["seed"],
                        config["image_size"], config["pre_trained"]) == ("wide_resnet50_2", ratio, 9, 0, [256, 256], True)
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
                entry["status"] if entry["status"] == "skipped_capacity" else "incomplete"
            )
            summary.append({**overview, "status": status, "successful_trials": len(successful),
                            "bank_shape": f"{entry['coreset_output']}x{entry['vector_dimensions']}",
                            "bank_mib": entry["bank_mib"], "distance_gib": entry["distance_gib"],
                            "coreset_input": entry["coreset_input"], "coreset_output": entry["coreset_output"],
                            **stats(successful, CORESET_MEASUREMENTS)})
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
        row.update(diagnostic_phase_trials=len(phases),
                   **stats(phases, ("feature_seconds", "sampling_seconds")))
        row["projection_dimensions"] = phases[0]["projection_dimensions"] if phases else ""
    write_csv(root / "summary.csv", summary)
    write_csv(root / "trials.csv", trials)
    write_csv(root / "per_defect_metrics.csv", per_defect)
    write_csv(root / "diagnostics.csv", diagnostics)
    return summary, per_defect, representatives


def bars(root, rows, filename, panels, percent=False):
    cohorts = sorted({r["batch"] for r in rows}, reverse=True)
    fig, axes = plt.subplots(len(cohorts), len(panels), figsize=(4.3 * len(panels), 3.5 * len(cohorts)),
                             squeeze=False, layout="constrained")
    for batch, line in zip(cohorts, axes):
        cohort = [r for r in rows if r["batch"] == batch]
        labels = list(dict.fromkeys(r["experiment_id"] for r in cohort))
        for ax, (key, title) in zip(line, panels):
            subsets = DEFECTS if "defect" in cohort[0] else (None,)
            for i, defect in enumerate(subsets):
                points = [r for r in cohort if r.get("defect") == defect and r[key + "_mean"] != ""]
                multiplier = 100 if percent else 1
                x = [labels.index(r["experiment_id"]) + (i - (len(subsets) - 1) / 2) * 0.24 for r in points]
                ax.bar(x, [float(r[key + "_mean"]) * multiplier for r in points],
                       yerr=[float(r[key + "_sd"] or 0) * multiplier for r in points],
                       capsize=2, width=0.22 if defect else 0.62, label=defect)
            mark_skipped = {r["experiment_id"] for r in cohort if r[key + "_mean"] == ""}
            ax.set_xticks(range(len(labels)), [label + ("*" if label in mark_skipped else "") for label in labels],
                          rotation=15)
            ax.set_title(f"Batch {batch} | {title}")
            ax.grid(axis="y", alpha=0.2)
            if percent:
                metric_values = [100 * float(r[key + "_mean"]) for r in rows if r[key + "_mean"] != ""]
                ax.set_ylim(max(0, min(90, int(min(metric_values, default=90)) - 2)), 100.5)
            if len(subsets) > 1:
                ax.legend(fontsize=7)
    fig.supxlabel("* = no successful measurement")
    fig.savefig(root / filename, dpi=150)
    plt.close(fig)


def image_comparisons(root, reps, paths, categories, truth):
    selected = [int(np.flatnonzero(categories == kind)[0]) for kind in ("good", *DEFECTS)]
    all_maps = {}
    for key, (path, _) in reps.items():
        with np.load(path / "raw_maps.npz", allow_pickle=False) as archive:
            all_maps[key] = archive["anomaly_maps"][selected]
    if not all_maps:
        return
    norm = Normalize(vmin=0, vmax=max(values.max() for values in all_maps.values()))
    for batch in COHORTS:
        members = {group: value for (b, group), value in reps.items() if b == batch}
        if not members:
            continue
        fig, axes = plt.subplots(4, len(members) + 2, figsize=(2 * (len(members) + 2), 8),
                                 layout="constrained")
        maps = {group: all_maps[batch, group] for group in members}
        for r, i in enumerate(selected):
            with Image.open(DATA / paths[i]) as image:
                axes[r, 0].imshow(image.convert("RGB").resize((256, 256)))
            axes[r, 0].set_ylabel(paths[i].removeprefix("test/"))
            axes[r, 1].imshow(truth[i], cmap="gray", vmin=0, vmax=1)
            for c, values in enumerate(maps.values(), start=2):
                heat = axes[r, c].imshow(values[r], norm=norm, cmap="inferno")
            for ax in axes[r]:
                ax.set_xticks([])
                ax.set_yticks([])
        for ax, title in zip(axes[0], ("Input", "Ground truth", *(f"{g} ({RATIOS[g]:g})" for g in maps))):
            ax.set_title(title)
        fig.colorbar(heat, ax=axes[:, 2:], label="Raw anomaly score")
        fig.savefig(root / f"heatmap_comparison_batch_{batch}.png", dpi=150)
        plt.close(fig)

        fig, axes = plt.subplots(1, len(members), figsize=(3.1 * len(members), 4), layout="constrained",
                                 sharey=True, squeeze=False)
        for ax, (group, (_, scores)) in zip(axes[0], members.items()):
            ax.boxplot([scores[categories == c] for c in ("good", *DEFECTS)],
                       tick_labels=["Good", "Large", "Small", "Contam."])
            ax.set_title(group)
            ax.tick_params(axis="x", labelrotation=25)
        axes[0, 0].set_ylabel("Raw image anomaly score")
        fig.savefig(root / f"score_distribution_batch_{batch}.png", dpi=150)
        plt.close(fig)


def plot_coverage(root):
    path = root / "coreset_coverage.csv"
    if not path.is_file():
        return
    rows = read_csv(path)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for batch in sorted({r["batch"] for r in rows}):
        selected = sorted((r for r in rows if r["batch"] == batch), key=lambda r: float(r["ratio"]))
        ratios = [float(r["ratio"]) for r in selected]
        for metric in ("mean", "median", "p95", "maximum"):
            ax = axes[1] if metric == "maximum" else axes[0]
            ax.plot(ratios, [float(r[metric]) for r in selected], marker="o", label=f"{metric}, batch {batch}")
    for ax in axes:
        ax.set(xlabel="Coreset ratio", ylabel="Nearest L2 distance")
        ax.legend()
        ax.grid(alpha=0.2)
    fig.savefig(root / "coreset_coverage_comparison.png", dpi=150)
    plt.close(fig)


def plot_tradeoff(root, summary):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for batch in sorted({r["batch"] for r in summary}):
        selected = [r for r in summary if r["batch"] == batch and r["successful_trials"]]
        for ax, key, label in zip(axes, ("images_per_second", "bank_mib"), ("Images/s", "Bank size (MiB)")):
            x = [float(r.get(key + "_mean", r.get(key))) for r in selected]
            y = [100 * float(r["aupro_30_mean"]) for r in selected]
            ax.scatter(x, y, label=f"Batch {batch}")
            for row, a, b in zip(selected, x, y):
                ax.annotate(row["experiment_id"], (a, b), xytext=(4, 4), textcoords="offset points")
            ax.set(xlabel=label, ylabel="AUPRO@30% (%)")
            ax.grid(alpha=0.2)
            ax.legend()
    fig.savefig(root / "accuracy_efficiency_tradeoff.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    estimates = {(int(r["batch"]), r["experiment_id"]): r for r in read_csv(root / "resource_estimation.csv")}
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
    for key in ("train_batch_size", "eval_batch_size", "bank_shape", "coreset_ratio"):
        config.pop(key)
    (root / "experiment_config.json").write_text(json.dumps({
        "fixed": config, "ratios": RATIOS, "cohorts_run": sorted({r["batch"] for r in summary}),
        "trials_per_setting": 3, "pre_trained": True, "num_workers": 4, "shuffle": False,
        "no_external_warmup": True, "reference_manifest": str(ref / "manifest.csv"),
        "phases": "Separate fresh diagnostic processes; one shared extraction per repeat; sampling excludes stack.",
        "coverage": "4096 fixed seed-0 normal training patches, no replacement, float64, full-bank nearest L2 in query blocks.",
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
    if any(r["diagnostic_phase_trials"] for r in summary):
        bars(root, summary, "diagnostic_phase_runtime.png", [
            ("feature_seconds", "Diagnostic feature extraction (s)"),
            ("sampling_seconds", "Diagnostic Coreset sampling (s)"),
        ])
    plot_coverage(root)
    plot_tradeoff(root, summary)
    image_comparisons(root, reps, paths, categories, truth)
    print(f"Verified and summarized {sum(r['successful_trials'] for r in summary)} successful trials.", flush=True)


if __name__ == "__main__":
    main()
