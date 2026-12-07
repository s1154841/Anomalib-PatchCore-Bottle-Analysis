"""Summarize Feature Layers cohorts and compare fixed test subsets."""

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

from anomalib_feature_preflight import LAYERS
from anomalib_patchcore_baseline import DATA, ROOT, write_csv
from summarize_anomalib_batch_size import read_csv, MEASUREMENTS

DEFECTS = ("broken_large", "broken_small", "contamination")
KEYS = ("image_auroc", "pixel_auroc", "aupro_30")
SCORE_STATS = ("normal_score_mean", "defect_score_mean", "normal_score_median",
               "defect_score_median", "min_defect_minus_max_normal")


def stats(rows, keys):
    result = {}
    for key in keys:
        values = [float(r[key]) for r in rows]
        result[f"{key}_mean"] = mean(values) if values else ""
        result[f"{key}_sd"] = stdev(values) if len(values) > 1 else ""
    return result


def typed_predictions(directory):
    rows = read_csv(directory / "predictions.csv")
    return [r["image"] for r in rows], np.array([r["category"] for r in rows]), np.array(
        [float(r["anomaly_score"]) for r in rows],
    )


def defect_metrics(scores, maps, masks, categories, defect):
    subset = (categories == "good") | (categories == defect)
    labels = categories[subset] == defect
    maps, masks = maps[subset], masks[subset]
    scaled = (maps - maps.min()) / (maps.max() - maps.min())
    metric = AUPRO(fields=["anomaly_map", "gt_mask"], fpr_limit=0.30)
    metric.update(SimpleNamespace(anomaly_map=torch.from_numpy(scaled), gt_mask=torch.from_numpy(masks).int()))
    normal_scores, defect_scores = scores[categories == "good"], scores[categories == defect]
    return {
        "image_auroc": roc_auc_score(labels, scores[subset]),
        "pixel_auroc": roc_auc_score(masks.ravel(), maps.ravel()),
        "aupro_30": float(metric.compute()),
        "normal_score_mean": float(normal_scores.mean()),
        "defect_score_mean": float(defect_scores.mean()),
        "normal_score_median": float(np.median(normal_scores)),
        "defect_score_median": float(np.median(defect_scores)),
        "min_defect_minus_max_normal": float(defect_scores.min() - normal_scores.max()),
    }


def collect(root, estimates, paths, categories, truth):
    summary, trials, per_defect, diagnostics = [], [], [], []
    representatives = {}
    reference = ROOT / "results/Anomalib/Bottle_PatchCore_Baseline_Verified"
    reference_manifest = (reference / "manifest.csv").read_bytes()
    cache = {}
    for batch in (32, 2):
        for group, layers in LAYERS.items():
            entry = estimates[batch, group]
            overview = {"batch": batch, "experiment_id": group, "layers": "+".join(layers)}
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
                                   **dict.fromkeys(MEASUREMENTS, "")})
                    continue
                config = json.loads((directory / "experiment_config.json").read_text())
                assert config["train_batch_size"] == config["eval_batch_size"] == batch
                assert config["layers"] == list(layers) and config["checkpoint"] is None
                assert (config["backbone"], config["coreset_ratio"], config["num_neighbors"], config["seed"],
                        config["image_size"], config["pre_trained"]) == ("wide_resnet50_2", 0.1, 9, 0, [256, 256], True)
                assert config["bank_shape"] == [int(entry["coreset_output"]), int(entry["vector_dimensions"])]
                assert (directory / "manifest.csv").read_bytes() == reference_manifest
                names, types, scores = typed_predictions(directory)
                assert names == paths and np.array_equal(types, categories)
                row = read_csv(metric)[0]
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
                            **stats(successful, MEASUREMENTS)})
            if successful:
                base = representatives.get((batch, "E00"))
                assert base is not None
                scores = representatives[batch, group][1]
                with np.load(base[0] / "raw_maps.npz", allow_pickle=False) as raw:
                    base_maps = raw["anomaly_maps"]
                with np.load(representatives[batch, group][0] / "raw_maps.npz", allow_pickle=False) as raw:
                    delta = np.abs(raw["anomaly_maps"] - base_maps)
                diagnostics.append({
                    **overview, "distinct_bank_hashes_across_trials": n_banks,
                    "first_trial_bank_sha256": configs[0]["bank_sha256"],
                    "max_abs_score_delta_vs_same_batch_e00": float(np.abs(scores - base[1]).max()),
                    "max_abs_map_delta_vs_same_batch_e00": float(delta.max()),
                    "max_score_delta_image": paths[int(np.abs(scores - base[1]).argmax())],
                })
    write_csv(root / "summary.csv", summary)
    write_csv(root / "trials.csv", trials)
    write_csv(root / "per_defect_metrics.csv", per_defect)
    write_csv(root / "diagnostics.csv", diagnostics)
    return summary, per_defect, representatives


def bars(root, rows, filename, panels, percent=False):
    fig, axes = plt.subplots(2, len(panels), figsize=(4.3 * len(panels), 7), squeeze=False, layout="constrained")
    for batch, line in zip((32, 2), axes):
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
    for batch in (32, 2):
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
        for ax, title in zip(axes[0], ("Input", "Ground truth", *maps)):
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    estimates = {(int(r["batch"]), r["experiment_id"]): r for r in read_csv(root / "resource_estimation.csv")}
    ref = ROOT / "results/Anomalib/Bottle_PatchCore_Baseline_Verified"
    paths, categories, ref_scores = typed_predictions(ref)
    with np.load(ref / "raw_maps.npz", allow_pickle=False) as raw:
        truth = raw["gt_masks"]
        reference_maps = raw["anomaly_maps"]
    write_csv(root / "per_defect_manifest.csv", [
        {"evaluation_defect": defect, "image": path, "category": category,
         "mask": "" if category == "good" else f"ground_truth/{category}/{Path(path).stem}_mask.png"}
        for defect in DEFECTS for path, category in zip(paths, categories)
        if category in ("good", defect)
    ])
    summary, per_defect, reps = collect(root, estimates, paths, categories, truth)
    e00 = reps.get((32, "E00"))
    if e00:
        with np.load(e00[0] / "raw_maps.npz", allow_pickle=False) as archive:
            score_delta = float(np.max(np.abs(e00[1] - ref_scores)))
            map_delta = float(np.max(np.abs(archive["anomaly_maps"] - reference_maps)))
        (root / "baseline_check.json").write_text(json.dumps({
            "batch_32_e00_trial": str(e00[0]), "reference": str(ref),
            "max_abs_score_delta": score_delta, "max_abs_heatmap_delta": map_delta,
            "matches_reference": score_delta == 0 and map_delta == 0,
        }, indent=2) + "\n")
    config = json.loads((ref / "settings.json").read_text())
    for key in ("train_batch_size", "eval_batch_size", "bank_shape", "layers"):
        config.pop(key)
    (root / "experiment_config.json").write_text(json.dumps({
        "fixed": config, "layers": LAYERS,
        "cohorts": {"primary": 32, "supplement": 2}, "trials_per_setting": 3,
        "pre_trained": True, "shuffle": False, "num_workers": 4,
        "no_external_warmup": True, "reference_manifest": str(ref / "manifest.csv"),
        "per_defect_scope": "Each defect category plus the same 20 normal test images for all three metrics.",
    }, indent=2) + "\n")
    bars(root, summary, "auroc_comparison.png", [(k, t) for k, t in zip(KEYS, ("Image AUROC (%)", "Pixel AUROC (%)", "AUPRO@30% (%)"))], True)
    bars(root, summary, "runtime_comparison.png", [("fit_seconds", "Fit (s)"), ("inference_seconds", "Predict (s)"),
                                                   ("metric_seconds", "Metrics (s)")])
    bars(root, summary, "gpu_memory_comparison.png", [
        ("fit_peak_gpu_allocated_mib", "Fit peak (MiB)"), ("inference_peak_gpu_allocated_mib", "Predict peak (MiB)"),
    ])
    bank_rows = [{**r, "bank_mean": r["bank_mib"] if r["successful_trials"] else "", "bank_sd": 0} for r in summary]
    bars(root, bank_rows, "memory_bank_size_comparison.png", [("bank", "Bank (MiB)")])
    bars(root, per_defect, "per_defect_comparison.png", [(k, t) for k, t in zip(KEYS, ("Image AUROC (%)", "Pixel AUROC (%)", "AUPRO@30% (%)"))], True)
    image_comparisons(root, reps, paths, categories, truth)
    print(f"Verified and summarized {sum(r['successful_trials'] for r in summary)} successful trials.", flush=True)


if __name__ == "__main__":
    main()
