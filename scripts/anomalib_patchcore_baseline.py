"""Run Anomalib PatchCore defaults on the fixed local Bottle split."""

import argparse
from collections import Counter
import csv
from importlib.metadata import version
import json
import logging
from pathlib import Path
import platform
from time import perf_counter
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score
import torch
from lightning import seed_everything
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms.functional import pil_to_tensor

from anomalib.metrics import AUPRO
from anomalib.models import Patchcore

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets" / "bottle"
TRAIN_BATCH = 32
EVAL_BATCH = 32
SEED = 0
SIZE = (256, 256)
TEST_COUNTS = {"good": 20, "broken_large": 20, "broken_small": 22, "contamination": 21}


class Bottle(Dataset):
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        with Image.open(path) as image:
            return pil_to_tensor(image.convert("RGB")).float().div_(255)


def evaluate_masks(paths):
    masks = []
    for path in paths:
        category = path.parent.name
        if category == "good":
            masks.append(np.zeros(SIZE, dtype=bool))
        else:
            target = DATA / "ground_truth" / category / f"{path.stem}_mask.png"
            with Image.open(target) as image:
                mask = np.asarray(image.convert("L").resize(SIZE, Image.Resampling.NEAREST)) > 0
            if not mask.any():
                raise ValueError(f"Empty defect mask: {target}")
            masks.append(mask)
    return np.stack(masks)


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_figure(output, paths, masks, maps, categories):
    fig, axes = plt.subplots(4, 3, figsize=(8, 10), layout="constrained")
    for row, category in zip(axes, TEST_COUNTS):
        i = categories.index(category)
        with Image.open(paths[i]) as original:
            row[0].imshow(original.convert("RGB").resize(SIZE))
        row[0].set_ylabel(f"{category}/{paths[i].name}")
        row[1].imshow(masks[i], cmap="gray", vmin=0, vmax=1)
        heatmap = row[2].imshow(maps[i], cmap="inferno", vmin=0, vmax=maps.max())
        for ax in row:
            ax.set_xticks([])
            ax.set_yticks([])
    for ax, name in zip(axes[0], ("Input", "Ground truth", "Anomalib PatchCore")):
        ax.set_title(name)
    fig.colorbar(heatmap, ax=axes[:, 2], label="Raw patch distance")
    fig.savefig(output / "heatmaps.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(output / "run.log")])
    log = logging.getLogger(__name__)
    seed_everything(SEED, workers=True)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this experiment.")
    device = torch.device("cuda:0")
    gpu = torch.cuda.get_device_name(device)
    log.info("GPU=%s torch=%s CUDA=%s Anomalib=%s", gpu, torch.__version__, torch.version.cuda, version("anomalib"))
    normal = sorted((DATA / "train" / "good").glob("*.png"))
    test = sorted((DATA / "test").glob("*/*.png"))
    categories = [p.parent.name for p in test]
    if len(normal) != 209 or len(test) != 83 or Counter(categories) != TEST_COUNTS:
        raise ValueError("Unexpected Bottle split contents.")
    if {p.resolve() for p in normal} & {p.resolve() for p in test}:
        raise ValueError("Training and test paths overlap.")
    train = DataLoader(Bottle(normal), batch_size=TRAIN_BATCH, shuffle=False, num_workers=4)
    loader = DataLoader(Bottle(test), batch_size=EVAL_BATCH, shuffle=False, num_workers=4)
    write_csv(output / "manifest.csv", [
        {"split": split, "image": p.relative_to(DATA).as_posix()}
        for split, paths in (("train", normal), ("test", test)) for p in paths
    ])

    # Keep Anomalib's model and preprocessor defaults. Bypass the Lightning
    # validation/postprocessing path so test labels never calibrate the model.
    model = Patchcore(post_processor=False, evaluator=False, visualizer=False).to(device)
    settings = {
        "anomalib": version("anomalib"), "python": platform.python_version(),
        "torch": str(torch.__version__), "torchvision": version("torchvision"),
        "cuda": torch.version.cuda, "gpu": gpu, "seed": SEED,
        "backbone": model.model.feature_extractor.backbone,
        "layers": list(model.model.feature_extractor.layers),
        "coreset_ratio": model.coreset_sampling_ratio, "num_neighbors": model.model.num_neighbors,
        "preprocessor": repr(model.pre_processor.transform),
        "train_batch_size": TRAIN_BATCH, "eval_batch_size": EVAL_BATCH,
        "train_count": len(normal), "test_counts": dict(Counter(categories)),
    }
    (output / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")

    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    start = perf_counter()
    model.train()
    with torch.no_grad():
        seen = 0
        for images in train:
            model.model(model.pre_processor(images.to(device)))
            seen += len(images)
            log.info("Normal images embedded: %d/%d", seen, len(normal))
        if seen != 209 or not model.model.embedding_store:
            raise RuntimeError("Incomplete training embedding collection.")
        model.fit()
    torch.cuda.synchronize(device)
    fit_time = perf_counter() - start
    fit_peak = torch.cuda.max_memory_allocated(device) / 1024**2
    bank = list(model.model.memory_bank.shape)
    log.info("Memory bank %s on %s; fit %.3f sec / %.1f MiB", bank, model.model.memory_bank.device, fit_time, fit_peak)
    settings["bank_shape"] = bank
    (output / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    torch.save({"state_dict": model.state_dict(), "settings": settings}, output / "patchcore.pt")

    model.eval()
    scores, maps = [], []
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    start = perf_counter()
    with torch.no_grad():
        for images in loader:
            prediction = model.model(model.pre_processor(images.to(device)))
            scores.append(prediction.pred_score.reshape(-1).cpu().numpy())
            maps.append(prediction.anomaly_map[:, 0].cpu().numpy())
            log.info("Test predictions: %d/%d", sum(map(len, scores)), len(test))
    torch.cuda.synchronize(device)
    predict_time = perf_counter() - start
    predict_peak = torch.cuda.max_memory_allocated(device) / 1024**2
    scores = np.concatenate(scores)
    maps = np.concatenate(maps)
    masks = evaluate_masks(test)
    labels = np.array([c != "good" for c in categories])
    if scores.shape != (83,) or maps.shape != masks.shape or not np.isfinite(scores).all() or not np.isfinite(maps).all():
        raise RuntimeError("Invalid evaluation outputs.")

    write_csv(output / "predictions.csv", [
        {"image": path.relative_to(DATA).as_posix(), "category": category,
         "is_anomaly": int(label), "anomaly_score": float(score)}
        for path, category, label, score in zip(test, categories, labels, scores)
    ])
    np.savez_compressed(output / "raw_maps.npz", anomaly_maps=maps, gt_masks=masks)
    save_figure(output, test, masks, maps, categories)
    start = perf_counter()
    aupro = AUPRO(fields=["anomaly_map", "gt_mask"], fpr_limit=0.30)
    # Keep scores within [0,1] to avoid TorchMetrics' logit auto-conversion.
    scaled = (maps - maps.min()) / (maps.max() - maps.min())
    aupro.update(SimpleNamespace(anomaly_map=torch.from_numpy(scaled),
                                 gt_mask=torch.from_numpy(masks).int()))
    results = {
        "image_auroc": roc_auc_score(labels, scores),
        "pixel_auroc": roc_auc_score(masks.ravel(), maps.ravel()),
        "aupro_30": float(aupro.compute()),
        "fit_seconds": fit_time, "inference_seconds": predict_time,
        "metric_seconds": perf_counter() - start,
        "fit_peak_gpu_allocated_mib": fit_peak, "inference_peak_gpu_allocated_mib": predict_peak,
    }
    write_csv(output / "metrics.csv", [results])
    log.info("Results: %s", results)


if __name__ == "__main__":
    main()
