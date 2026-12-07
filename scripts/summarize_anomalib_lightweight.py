"""Analyze fixed-seed runtime, three-seed accuracy, and paired resource trade-offs."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score
import torch
from anomalib.models.components.sampling.k_center_greedy import KCenterGreedy

from anomalib_lightweight_preflight import CONFIGS
from anomalib_patchcore_baseline import DATA, ROOT, write_csv
from summarize_anomalib_batch_size import MEASUREMENTS, read_csv
from summarize_anomalib_feature_layers import (
    DEFECTS, KEYS, SCORE_STATS, defect_metrics, stats, typed_predictions,
)

REFERENCE = ROOT / "results/Anomalib/Bottle_PatchCore_Baseline_Verified"
SIZES = ("bank_mib", "checkpoint_mib", "extractor_parameters", "conv_macs_per_image", "distance_gib")
VALUES = (*MEASUREMENTS, *SIZES)


def collect(root, resources, paths, categories, reference_masks):
    runs, trials = defaultdict(list), []
    manifest = (REFERENCE / "manifest.csv").read_bytes()
    for seed in range(3):
        for group, (backbone, layers, ratio, train, test) in CONFIGS.items():
            route = root / f"seed_{seed}/{group}"
            resource = resources[group]
            for number in range(1, 4 if seed == 0 else 2):
                trial = route / f"trial_{number}"
                info = {"seed": seed, "experiment_id": group, "trial": number, "backbone": backbone,
                        "layers": "+".join(layers), "coreset_ratio": ratio, "train_batch_size": train,
                        "eval_batch_size": test, "bank_shape": f"{resource['coreset_output']}x{resource['vector_dimensions']}"}
                if not (trial / "metrics.csv").is_file():
                    console = route / f"trial_{number}.console.log"
                    log = console.read_text(errors="replace").lower() if console.is_file() else ""
                    status = "oom" if "out of memory" in log or "outofmemoryerror" in log else "missing_or_failed"
                    trials.append({**info, "status": status, **dict.fromkeys(VALUES, "")})
                    continue
                c = json.loads((trial / "experiment_config.json").read_text())
                assert (c["backbone"], c["layers"], c["coreset_ratio"], c["train_batch_size"], c["eval_batch_size"],
                        c["seed"], c["num_neighbors"], c["image_size"], c["pre_trained"], c["checkpoint"]) == (
                    backbone, list(layers), ratio, train, test, seed, 9, [256, 256], True, None)
                assert c["bank_shape"] == [int(resource["coreset_output"]), int(resource["vector_dimensions"])]
                assert c["bank_bytes"] == int(resource["bank_bytes"])
                assert (trial / "manifest.csv").read_bytes() == manifest
                names, observed, scores = typed_predictions(trial)
                assert names == paths and np.array_equal(observed, categories)
                with np.load(trial / "raw_maps.npz", allow_pickle=False) as raw:
                    assert raw["anomaly_maps"].shape == reference_masks.shape
                    np.testing.assert_array_equal(raw["gt_masks"], reference_masks)
                metrics = read_csv(trial / "metrics.csv")[0]
                assert abs(float(metrics["image_auroc"]) - roc_auc_score(categories != "good", scores)) < 1e-10
                row = {**info, "status": "ok", **metrics,
                       **{k: resource[k] for k in SIZES if k != "checkpoint_mib"},
                       "checkpoint_mib": (trial / "patchcore.pt").stat().st_size / 2**20}
                trials.append(row)
                runs[seed, group].append((trial, row, c["bank_sha256"], scores))
    write_csv(root / "trials.csv", trials)
    return runs


def summarize(root, resources, runs):
    seed_rows, repeat_summary, robustness = [], [], []
    for group in CONFIGS:
        r = resources[group]
        common = {k: r[k] for k in ("backbone", "layers", "coreset_ratio", "train_batch_size", "eval_batch_size",
                                    "coreset_input", "coreset_output", "vector_dimensions")}
        for seed in range(3):
            repeats = runs[seed, group]
            if repeats:
                # Pick the first completed run by trial number, independent of its metric values.
                _, representative, digest, _ = repeats[0]
                row = dict(representative, representative_bank_sha256=digest,
                           completed_repeats=len(repeats))
                seed_rows.append(row)
        relevant = [r for r in seed_rows if r["experiment_id"] == group]
        robust = {"experiment_id": group, "independent_seed_count": len(relevant), **stats(relevant, KEYS)}
        robustness.append(robust)
        repeat = runs[0, group]
        full = {"experiment_id": group, **common, "seed0_runs": len(repeat),
                "seed0_unique_bank_sha256": len({x[2] for x in repeat}),
                **stats([x[1] for x in repeat], VALUES), "independent_seed_count": len(relevant)}
        for key in KEYS:
            full[f"{key}_cross_seed_mean"] = robust[f"{key}_mean"]
            full[f"{key}_cross_seed_sd"] = robust[f"{key}_sd"]
        repeat_summary.append(full)
    write_csv(root / "summary.csv", repeat_summary)
    if seed_rows:
        write_csv(root / "seed_summary.csv", seed_rows)
    write_csv(root / "cross_seed_accuracy.csv", robustness)
    return repeat_summary, seed_rows


def paired(root, runs):
    rows = []
    reductions = ("fit_seconds", "inference_seconds", "fit_peak_gpu_allocated_mib",
                  "inference_peak_gpu_allocated_mib", "bank_mib", "checkpoint_mib",
                  "extractor_parameters", "conv_macs_per_image")
    for seed in range(3):
        for target, reference in (("E16", "E00"), ("E17", "E00"), ("E18", "E00"),
                                  ("E17", "E16"), ("E18", "E17")):
            left_rows, right_rows = runs[seed, target], runs[seed, reference]
            if not left_rows or not right_rows:
                continue
            compare = (*reductions, "images_per_second")
            left = stats([r[1] for r in left_rows], compare)
            right = stats([r[1] for r in right_rows], compare)
            rows.append({
                "seed": seed, "experiment_id": target, "reference_experiment_id": reference,
                "target_timing_repeats": len(left_rows), "reference_timing_repeats": len(right_rows),
                **{f"{k}_delta_pp": 100*(float(left_rows[0][1][k])-float(right_rows[0][1][k])) for k in KEYS},
                **{f"{k}_reduction_pct": 100*(1-left[f"{k}_mean"]/right[f"{k}_mean"]) for k in reductions},
                "throughput_improvement_pct": 100*(left["images_per_second_mean"]/right["images_per_second_mean"]-1),
            })
    if rows:
        write_csv(root / "relative_improvement.csv", rows)


def pareto(root, summary):
    # Multi-objective result, with no scalar weighting or threshold search.
    full = [r for r in summary if r["independent_seed_count"] == 3 and r["seed0_runs"] == 3]
    dimensions = ("aupro_30_cross_seed_mean", "inference_seconds_mean",
                  "inference_peak_gpu_allocated_mib_mean", "bank_mib_mean")
    report = []
    for row in full:
        point = np.array([-row[dimensions[0]], *(row[key] for key in dimensions[1:])])
        dominators = []
        for other in full:
            rival = np.array([-other[dimensions[0]], *(other[key] for key in dimensions[1:])])
            if np.all(rival <= point) and np.any(rival < point):
                dominators.append(other["experiment_id"])
        report.append(dict(experiment_id=row["experiment_id"], **{k: row[k] for k in dimensions},
                           is_nondominated=not dominators, dominated_by=";".join(dominators)))
    if report:
        write_csv(root / "pareto_analysis.csv", report)
    return report


def defect_report(root, runs, categories):
    cache, rows, full = {}, [], []
    for group in CONFIGS:
        by_defect = defaultdict(list)
        for seed in range(3):
            if not runs[seed, group]:
                continue
            path, _, _, scores = runs[seed, group][0]
            with np.load(path / "raw_maps.npz", allow_pickle=False) as raw:
                maps, masks = raw["anomaly_maps"], raw["gt_masks"]
            key = hashlib.sha256(maps.tobytes()+scores.tobytes()).hexdigest()
            if key not in cache:
                print(f"Per-defect metrics for seed {seed} {group}", flush=True)
                cache[key] = {d: defect_metrics(scores, maps, masks, categories, d) for d in DEFECTS}
            for defect, values in cache[key].items():
                by_defect[defect].append(values)
                rows.append({"experiment_id": group, "seed": seed, "defect": defect, **values})
        for defect in DEFECTS:
            if by_defect[defect]:
                full.append({"experiment_id": group, "defect": defect,
                             "independent_seed_count": len(by_defect[defect]), "normal_images": 20,
                             "defect_images": int(np.count_nonzero(categories == defect)),
                             "scope": "20 good images + target defect images; all pixels and corresponding GT",
                             **stats(by_defect[defect], (*KEYS, *SCORE_STATS))})
    if full:
        write_csv(root / "per_defect_metrics.csv", full)
        write_csv(root / "per_defect_seed_metrics.csv", rows)
    return full


def plot_metrics(root, rows, filename, panels, title, percent=False):
    fig, axes = plt.subplots(1, len(panels), figsize=(4.4*len(panels), 4), layout="constrained", squeeze=False)
    labels = list(dict.fromkeys(r["experiment_id"] for r in rows))
    for ax, (key, label) in zip(axes[0], panels):
        categories = DEFECTS if "defect" in rows[0] else (None,)
        scale = 100 if percent else 1
        for i, defect in enumerate(categories):
            data = [r for r in rows if r.get("defect") == defect and r[key + "_mean"] != ""]
            offset = (i - (len(categories) - 1) / 2) * .24
            ax.bar([labels.index(r["experiment_id"])+offset for r in data],
                   [r[key + "_mean"]*scale for r in data],
                   yerr=[(r[key + "_sd"] or 0)*scale for r in data], capsize=3,
                   width=.22 if defect else .59, label=defect)
        ax.set_xticks(range(len(labels)), labels)
        ax.set_title(label)
        ax.grid(axis="y", alpha=.2)
        if percent:
            floor = min((r[key + "_mean"]*scale-(r[key + "_sd"] or 0)*scale for r in rows
                         if r[key + "_mean"] != ""), default=90)
            ax.set_ylim(max(0, min(90, int(floor)-1)), 101)
        if len(categories) > 1:
            ax.legend(fontsize=8)
    fig.suptitle(title)
    fig.savefig(root / filename, dpi=150)
    plt.close(fig)


def plot_stability(root, seed_rows):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for ax, key, title in zip(axes, KEYS, ("Image AUROC", "Pixel AUROC", "AUPRO@30%")):
        for group in CONFIGS:
            rows = sorted((r for r in seed_rows if r["experiment_id"] == group), key=lambda r: r["seed"])
            ax.plot([r["seed"] for r in rows], [100*float(r[key]) for r in rows], marker="o", label=group)
        ax.set(xticks=[0, 1, 2], xlabel="Seed", ylabel="Percent", title=title)
        ax.grid(alpha=.2)
        ax.legend()
    fig.savefig(root / "cross_seed_stability.png", dpi=150)
    plt.close(fig)


def plot_pareto(root, records):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for ax, (key, title) in zip(axes, (
        ("inference_seconds_mean", "83-image inference (s)"),
        ("inference_peak_gpu_allocated_mib_mean", "Inference peak (MiB)"),
        ("bank_mib_mean", "Memory bank (MiB)"),
    )):
        for row in records:
            x, y = row[key], 100*row["aupro_30_cross_seed_mean"]
            ax.scatter([x], [y], marker="o" if row["is_nondominated"] else "x", color="#226d85")
            ax.annotate(row["experiment_id"], (x, y), xytext=(5, 5), textcoords="offset points")
        ax.set(xlabel=title, ylabel="3-seed mean AUPRO (%)")
        ax.margins(.18)
        ax.grid(alpha=.2)
    fig.suptitle("Four-objective Pareto analysis: circles = nondominated")
    fig.savefig(root / "accuracy_efficiency_tradeoff.png", dpi=150)
    plt.close(fig)


def plot_examples(root, runs, paths, categories, truth):
    selected = [int(np.flatnonzero(categories == kind)[0]) for kind in ("good", *DEFECTS)]
    examples, scores = {}, {}
    for group in CONFIGS:
        if runs[0, group]:
            path, _, _, scores[group] = runs[0, group][0]
            with np.load(path / "raw_maps.npz", allow_pickle=False) as raw:
                examples[group] = raw["anomaly_maps"][selected]
    if not examples:
        return
    norm = Normalize(vmin=0, vmax=max(v.max() for v in examples.values()))
    fig, axes = plt.subplots(4, len(examples)+2, figsize=(12, 8), layout="constrained")
    for y, i in enumerate(selected):
        with Image.open(DATA / paths[i]) as image:
            axes[y, 0].imshow(image.convert("RGB").resize((256, 256)))
        axes[y, 0].set_ylabel(paths[i].removeprefix("test/"))
        axes[y, 1].imshow(truth[i], cmap="gray", vmin=0, vmax=1)
        for x, data in enumerate(examples.values(), 2):
            heat = axes[y, x].imshow(data[y], norm=norm, cmap="inferno")
        for ax in axes[y]:
            ax.set_xticks([])
            ax.set_yticks([])
    for ax, label in zip(axes[0], ("Input", "Ground truth", *examples)):
        ax.set_title(label)
    fig.colorbar(heat, ax=axes[:, 2:], label="Raw anomaly score")
    fig.savefig(root / "heatmap_comparison.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(1, len(scores), figsize=(12, 4), squeeze=False, sharey=True, layout="constrained")
    for ax, (group, values) in zip(axes[0], scores.items()):
        ax.boxplot([values[categories == c] for c in ("good", *DEFECTS)],
                   tick_labels=("Good", "Large", "Small", "Contam."))
        ax.set_title(group)
        ax.tick_params(axis="x", labelrotation=25)
    axes[0, 0].set_ylabel("Raw image anomaly score")
    fig.savefig(root / "score_distribution.png", dpi=150)
    plt.close(fig)


def projection_checks(root, resource):
    """Confirm the upstream transform's actual output width, even for D < 303."""
    checks = []
    for group, row in resource.items():
        d, n = int(row["vector_dimensions"]), int(row["coreset_input"])
        sample = torch.zeros(1, d)
        sampler = KCenterGreedy(sample, float(row["coreset_ratio"]))
        projector = sampler.model.fit(sample.expand(n, d))
        shape = projector.transform(sample).shape
        assert shape[1] == int(row["projection_dimensions"])
        checks.append(dict(experiment_id=group, raw_dimension=d, output_dimension=shape[1],
                           projection_matrix_shape="x".join(map(str, projector.sparse_random_matrix.shape))))
    write_csv(root / "projection_checks.csv", checks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    resource = {r["experiment_id"]: r for r in read_csv(root / "resource_estimation.csv")}
    paths, categories, scores = typed_predictions(REFERENCE)
    with np.load(REFERENCE / "raw_maps.npz", allow_pickle=False) as raw:
        masks, base_maps = raw["gt_masks"], raw["anomaly_maps"]
    runs = collect(root, resource, paths, categories, masks)
    if runs[0, "E00"]:
        e00, _, _, e00_scores = runs[0, "E00"][0]
        np.testing.assert_array_equal(e00_scores, scores)
        with np.load(e00 / "raw_maps.npz", allow_pickle=False) as raw:
            np.testing.assert_array_equal(raw["anomaly_maps"], base_maps)
        (root / "baseline_check.json").write_text('{"scores_match":true,"heatmaps_match":true}\n')
    summary, seed_rows = summarize(root, resource, runs)
    paired(root, runs)
    frontier = pareto(root, summary)
    projection_checks(root, resource)
    write_csv(root / "per_defect_manifest.csv", [
        {"evaluation_defect": defect, "image": name, "category": category,
         "mask": "" if category == "good" else f"ground_truth/{category}/{Path(name).stem}_mask.png"}
        for defect in DEFECTS for name, category in zip(paths, categories) if category in ("good", defect)
    ])
    per_defect = defect_report(root, runs, categories)
    (root / "experiment_config.json").write_text(json.dumps({
        "configurations": {g: dict(zip(("backbone", "layers", "coreset_ratio", "train_batch_size", "eval_batch_size"), c))
                           for g, c in CONFIGS.items()},
        "fixed": {"image_size": [256, 256], "num_neighbors": 9, "pre_trained": True,
                  "train_count": 209, "test_count": 83, "anomalib": "2.2.0",
                  "weight_provenance": "Experiment_04_Backbone/weights.json (same cached timm weights)",
                  "shuffle": False, "num_workers": 4, "no_external_warmup": True},
        "formal_repeats_per_seed": {0: 3, 1: 1, 2: 1},
        "seed_accuracy": "First completed trial by trial number for each seed. Sample SD over seeds 0/1/2.",
        "paired_comparison": "Same seed; accuracy uses the representative trial; resource time averages within seed.",
        "pareto": "Maximize 3-seed mean AUPRO, minimize seed-0 mean inference time and peak GPU allocation, "
                  "and minimize theoretical bank size. Dominance requires no worse on all and better on at least one.",
        "per_defect": "Same 20 normal images plus all images and masks for one defect category. One trial per seed.",
        "heatmap": "Seed 0 trial 1, first sorted image per category; one common raw scale.",
        "limitation": "Exploratory comparisons reuse the same Bottle test set. Seeds do not provide independent test data.",
    }, indent=2) + "\n")
    accuracy = [{**r, **{f"{k}_{stat}": r[f"{k}_cross_seed_{stat}"] for k in KEYS for stat in ("mean", "sd")}}
                for r in summary]
    plot_metrics(root, accuracy, "auroc_comparison.png", [(k, t) for k, t in zip(
        KEYS, ("Image AUROC (%)", "Pixel AUROC (%)", "AUPRO@30% (%)"))], "Independent seeds 0, 1, 2", True)
    plot_metrics(root, summary, "runtime_comparison.png", [
        ("fit_seconds", "Fit (s)"), ("inference_seconds", "Inference (s)"), ("metric_seconds", "Metrics (s)"),
    ], "Seed 0, three timing repeats")
    plot_metrics(root, summary, "gpu_memory_comparison.png", [
        ("fit_peak_gpu_allocated_mib", "Fit peak (MiB)"),
        ("inference_peak_gpu_allocated_mib", "Inference peak (MiB)"),
    ], "Seed 0, three timing repeats")
    sizes = [{**r, "extractor_millions_mean": r["extractor_parameters_mean"]/1e6 if r["seed0_runs"] else "",
              "extractor_millions_sd": 0} for r in summary]
    plot_metrics(root, sizes, "model_and_memory_bank_size_comparison.png", [
        ("extractor_millions", "Extractor parameters (M)"), ("bank_mib", "Memory bank (MiB)"),
        ("checkpoint_mib", "Checkpoint (MiB)"),
    ], "Model and stored state")
    if seed_rows:
        plot_stability(root, seed_rows)
    if frontier:
        plot_pareto(root, frontier)
    if per_defect:
        plot_metrics(root, per_defect, "per_defect_comparison.png", [
            (k, t) for k, t in zip(KEYS, ("Image AUROC (%)", "Pixel AUROC (%)", "AUPRO@30% (%)"))
        ], "Per-defect evaluation across independent seeds", True)
    plot_examples(root, runs, paths, categories, masks)
    print(f"Verified {sum(map(len, runs.values()))} formal trials across {len(seed_rows)} configuration/seed settings.",
          flush=True)


if __name__ == "__main__":
    main()
