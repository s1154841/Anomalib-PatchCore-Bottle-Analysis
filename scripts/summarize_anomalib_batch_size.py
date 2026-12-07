"""Aggregate the seed-0 Batch Size runs and render the comparison figures."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
from PIL import Image
import torch

from anomalib_patchcore_baseline import DATA, write_csv

MATRIX = [(32, 32), (4, 32), (8, 32), (16, 32), (32, 4), (32, 8), (32, 16)]
METRICS = ("image_auroc", "pixel_auroc", "aupro_30")
MEASUREMENTS = METRICS + (
    "fit_seconds", "inference_seconds", "metric_seconds", "seconds_per_image",
    "images_per_second", "fit_peak_gpu_allocated_mib", "inference_peak_gpu_allocated_mib",
)


def read_csv(path):
    with path.open() as file:
        return list(csv.DictReader(file))


def summarize(root, baseline):
    results, trial_rows, diagnostics, outputs = [], [], [], {}
    for i, (train, inference) in enumerate(MATRIX):
        experiment_id = f"E{i:02}"
        group = root / experiment_id
        successes = []
        configs = []
        bank_hashes = []
        for n in (1, 2, 3):
            directory = group / f"trial_{n}"
            metric_file = directory / "metrics.csv"
            if not metric_file.is_file():
                trial_rows.append({
                    "experiment_id": experiment_id, "trial": n, "phase": "fit_and_eval" if i < 4 else "eval_only", "status": "incomplete_or_failed",
                    **dict.fromkeys(MEASUREMENTS, ""),
                })
                continue
            settings = json.loads((directory / "experiment_config.json").read_text())
            assert (settings["train_batch_size"], settings["eval_batch_size"]) == (train, inference)
            assert settings["experiment_id"] == experiment_id and settings["seed"] == 0
            assert settings["bank_shape"] == [21401, 1536] and settings["bank_bytes"] == 131487744
            assert (directory / "manifest.csv").read_bytes() == baseline.reference_manifest
            if i >= 4 and settings["bank_sha256"] != baseline.bank_hash:
                raise ValueError(f"Unexpected memory bank for {experiment_id}")
            sample = read_csv(metric_file)[0]
            trial_rows.append({"experiment_id": experiment_id, "trial": n, "phase": "fit_and_eval" if i < 4 else "eval_only", "status": "ok", **sample})
            successes.append(sample)
            configs.append(settings)
            bank_hashes.append(settings["bank_sha256"])
            outputs.setdefault(experiment_id, directory)
        if i == 0 and successes and not (outputs["E00"] / "baseline_check.json").is_file():
            raise ValueError("E00 baseline compatibility check has not passed.")
        row = {"experiment_id": experiment_id, "train_batch_size": train,
               "eval_batch_size": inference, "successful_trials": len(successes),
               "failed_or_missing_trials": 3 - len(successes),
               "bank_shape": "21401x1536" if successes else "",
               "bank_mib": configs[0]["bank_bytes"] / 1024**2 if configs else "",
               "unique_bank_hashes": len(set(bank_hashes))}
        checkpoint_trials = []
        if i == 0:
            for n in (1, 2, 3):
                path = group / f"eval_trial_{n}"
                if (path / "metrics.csv").is_file():
                    config = json.loads((path / "experiment_config.json").read_text())
                    assert config["bank_sha256"] == baseline.bank_hash
                    assert (path / "manifest.csv").read_bytes() == baseline.reference_manifest
                    sample = read_csv(path / "metrics.csv")[0]
                    trial_rows.append({"experiment_id": experiment_id, "trial": n,
                                       "phase": "eval_only", "status": "ok", **sample})
                    checkpoint_trials.append(sample)
        row["fit_and_eval_trials"] = len(successes) if i < 4 else 0
        row["eval_only_trials"] = len(checkpoint_trials) if i == 0 else (len(successes) if i >= 4 else 0)
        for key in MEASUREMENTS:
            population = checkpoint_trials if i == 0 and not key.startswith("fit_") else successes
            values = [float(sample[key]) for sample in population if sample[key] != ""]
            row[f"{key}_mean"] = mean(values) if values else ""
            row[f"{key}_sd"] = stdev(values) if len(values) > 1 else ""
        results.append(row)
        if configs:
            scores = read_csv(outputs[experiment_id] / "predictions.csv")
            assert [sample["image"] for sample in scores] == baseline.images
            delta = np.array([float(sample["anomaly_score"]) for sample in scores]) - baseline.scores
            with np.load(outputs[experiment_id] / "raw_maps.npz", allow_pickle=False) as archive:
                np.testing.assert_array_equal(archive["gt_masks"], baseline.masks)
                map_delta = float(np.max(np.abs(archive["anomaly_maps"] - baseline.maps)))
            diagnostics.append({
                "experiment_id": experiment_id, "same_bank_as_e00_checkpoint": bank_hashes[0] == baseline.bank_hash,
                "bank_sha256": bank_hashes[0], "unique_bank_hashes": len(set(bank_hashes)),
                "max_absolute_image_score_delta": float(np.abs(delta).max()),
                "max_absolute_heatmap_delta": map_delta,
                "largest_score_delta_image": scores[int(np.abs(delta).argmax())]["image"],
            })
    write_csv(root / "summary.csv", results)
    write_csv(root / "trials.csv", trial_rows)
    if diagnostics:
        write_csv(root / "diagnostics.csv", diagnostics)
    return results, outputs


def plot_bars(root, rows, filename, panels, multiplier=1):
    fig, axes = plt.subplots(1, len(panels), figsize=(4.4 * len(panels), 4), layout="constrained")
    for ax, (key, title, ylabel) in zip(np.atleast_1d(axes), panels):
        xs = np.arange(len(rows))
        x = [i for i, row in enumerate(rows) if row[f"{key}_mean"] != ""]
        chosen = [rows[i] for i in x]
        means = [float(r[f"{key}_mean"]) * multiplier for r in chosen]
        errors = [float(r[f"{key}_sd"] or 0) * multiplier for r in chosen]
        ax.bar(x, means, yerr=errors, capsize=3, color="#207b8c")
        ax.set_xticks(xs, [r["experiment_id"] for r in rows])
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.25)
        if multiplier == 100:
            ax.set_ylim(90, 100.5)
    fig.savefig(root / filename, dpi=150)
    plt.close(fig)


def plot_heatmaps(root, outputs, baseline):
    selected = [next(i for i, path in enumerate(baseline.images) if path.startswith(f"test/{kind}/"))
                for kind in ("good", "broken_large", "broken_small", "contamination")]
    maps = {}
    for name, directory in outputs.items():
        with np.load(directory / "raw_maps.npz", allow_pickle=False) as archive:
            maps[name] = archive["anomaly_maps"][selected]
    norm = Normalize(vmin=0, vmax=max(data.max() for data in maps.values()))
    fig, axes = plt.subplots(4, len(maps) + 2, figsize=(2 * (len(maps) + 2), 8), layout="constrained")
    for row, index in enumerate(selected):
        with Image.open(DATA / baseline.images[index]) as img:
            axes[row, 0].imshow(img.convert("RGB"))
        axes[row, 0].set_ylabel(baseline.images[index].removeprefix("test/"))
        axes[row, 1].imshow(baseline.masks[index], cmap="gray", vmin=0, vmax=1)
        for col, data in enumerate(maps.values(), start=2):
            heatmap = axes[row, col].imshow(data[row], norm=norm, cmap="inferno")
        for ax in axes[row]:
            ax.set_xticks([])
            ax.set_yticks([])
    for ax, title in zip(axes[0], ("Input", "Ground truth", *maps)):
        ax.set_title(title)
    fig.colorbar(heatmap, ax=axes[:, 2:], label="Raw anomaly score")
    fig.savefig(root / "heatmap_comparison.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    baseline = SimpleNamespace()
    reference = root.parent / "Bottle_PatchCore_Baseline_Verified"
    if not reference.is_dir():
        reference = DATA.parents[1] / "results/Anomalib/Bottle_PatchCore_Baseline_Verified"
    baseline.reference_manifest = (reference / "manifest.csv").read_bytes()
    predictions = read_csv(reference / "predictions.csv")
    baseline.images = [r["image"] for r in predictions]
    baseline.scores = np.array([float(r["anomaly_score"]) for r in predictions])
    with np.load(reference / "raw_maps.npz", allow_pickle=False) as raw:
        baseline.maps, baseline.masks = raw["anomaly_maps"], raw["gt_masks"]
    state = torch.load(reference / "patchcore.pt", map_location="cpu", weights_only=True)
    baseline.bank_hash = hashlib.sha256(state["state_dict"]["model.memory_bank"].numpy().tobytes()).hexdigest()
    del state
    rows, outputs = summarize(root, baseline)
    reference_settings = json.loads((reference / "settings.json").read_text())
    (root / "experiment_config.json").write_text(json.dumps({
        "fixed_settings": {key: reference_settings[key] for key in (
            "anomalib", "python", "torch", "torchvision", "cuda", "gpu",
            "backbone", "layers", "coreset_ratio", "num_neighbors", "preprocessor",
            "train_count", "test_counts",
        )},
        "image_size": [256, 256], "pre_trained": True, "shuffle": False, "num_workers": 4,
        "reference": str(reference), "reference_bank_sha256": baseline.bank_hash, "seed": 0,
        "matrix": {f"E{i:02}": {"train_batch_size": train, "eval_batch_size": test,
                                "uses_reference_bank": i >= 4}
                   for i, (train, test) in enumerate(MATRIX)},
        "timing": "Three sequential fresh processes per setting, no external warm-up. Sample SD (n-1).",
        "e00_inference_control": "Uses the reference checkpoint and the same execution path as E04–E06.",
    }, indent=2) + "\n")
    plot_bars(root, rows, "auroc_comparison.png",
              [(key, label, "Percent") for key, label in zip(METRICS,
                ("Image AUROC", "Pixel AUROC", "AUPRO@30%"))], 100)
    plot_bars(root, rows, "runtime_comparison.png", [
        ("fit_seconds", "Build memory bank", "Seconds"),
        ("inference_seconds", "Inference: 83 images", "Seconds"),
        ("metric_seconds", "Metric computation", "Seconds"),
    ])
    plot_bars(root, rows, "gpu_memory_comparison.png", [
        ("fit_peak_gpu_allocated_mib", "Build peak", "MiB allocated"),
        ("inference_peak_gpu_allocated_mib", "Inference peak", "MiB allocated"),
    ])
    if outputs:
        plot_heatmaps(root, outputs, baseline)
    print(f"Summary: {sum(r['successful_trials'] for r in rows)} successful trials")


if __name__ == "__main__":
    main()
