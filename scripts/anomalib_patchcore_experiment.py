"""Train or evaluate Anomalib PatchCore on the fixed local Bottle split."""

import argparse
from collections import Counter
import hashlib
from importlib.metadata import version
import json
import logging
from pathlib import Path
import platform
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score
import torch
from lightning import seed_everything
from torch.utils.data import DataLoader

from anomalib.metrics import AUPRO
from anomalib.models import Patchcore
from anomalib_patchcore_baseline import Bottle, DATA, ROOT, TEST_COUNTS, write_csv

REFERENCE = ROOT / "results/Anomalib/Bottle_PatchCore_Baseline_Verified"


def evaluation_masks(paths, size):
    masks = []
    for path in paths:
        category = path.parent.name
        if category == "good":
            masks.append(np.zeros(size, dtype=bool))
        else:
            target = DATA / "ground_truth" / category / f"{path.stem}_mask.png"
            with Image.open(target) as image:
                mask = np.asarray(image.convert("L").resize(size[::-1], Image.Resampling.NEAREST)) > 0
            if not mask.any():
                raise ValueError(f"Empty defect mask: {target}")
            masks.append(mask)
    return np.stack(masks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--backbone", default="wide_resnet50_2")
    parser.add_argument("--layers", nargs="+", default=["layer2", "layer3"])
    parser.add_argument("--coreset-sampling-ratio", type=float, default=0.1)
    parser.add_argument("--num-neighbors", type=int, default=9)
    parser.add_argument("--image-size", nargs=2, type=int, default=(256, 256), metavar=("HEIGHT", "WIDTH"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--checkpoint", type=Path, help="Reuse a fitted model and memory bank without training.")
    parser.add_argument("--reference-manifest", type=Path, default=REFERENCE / "manifest.csv")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(output / "run.log")])
    log = logging.getLogger(__name__)
    seed_everything(args.seed, workers=True)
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
    train = DataLoader(Bottle(normal), batch_size=args.train_batch_size, shuffle=False, num_workers=4)
    loader = DataLoader(Bottle(test), batch_size=args.eval_batch_size, shuffle=False, num_workers=4)
    write_csv(output / "manifest.csv", [
        {"split": split, "image": p.relative_to(DATA).as_posix()}
        for split, paths in (("train", normal), ("test", test)) for p in paths
    ])

    if (output / "manifest.csv").read_bytes() != args.reference_manifest.read_bytes():
        raise ValueError("Training or test manifest differs from the reference baseline.")

    # Keep Anomalib's model and preprocessor defaults. Bypass the Lightning
    # validation/postprocessing path so test labels never calibrate the model.
    model = Patchcore(
        backbone=args.backbone, layers=args.layers, pre_trained=args.checkpoint is None,
        coreset_sampling_ratio=args.coreset_sampling_ratio, num_neighbors=args.num_neighbors,
        pre_processor=Patchcore.configure_pre_processor(image_size=tuple(args.image_size)),
        post_processor=False, evaluator=False, visualizer=False,
    ).to(device)
    settings = {
        "anomalib": version("anomalib"), "python": platform.python_version(),
        "torch": str(torch.__version__), "torchvision": version("torchvision"),
        "cuda": torch.version.cuda, "gpu": gpu, "seed": args.seed,
        "backbone": model.model.feature_extractor.backbone,
        "layers": list(model.model.feature_extractor.layers),
        "coreset_ratio": model.coreset_sampling_ratio, "num_neighbors": model.model.num_neighbors,
        "preprocessor": repr(model.pre_processor.transform),
        "train_batch_size": args.train_batch_size, "eval_batch_size": args.eval_batch_size,
        "train_count": len(normal), "test_counts": dict(Counter(categories)),
    }
    settings.update(experiment_id=args.experiment_id, image_size=list(args.image_size),
                    checkpoint=str(args.checkpoint.resolve()) if args.checkpoint else None,
                    pre_trained=True, workers=4)
    (output / "experiment_config.json").write_text(json.dumps(settings, indent=2) + "\n")

    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
        for key in ("backbone", "layers", "coreset_ratio", "num_neighbors", "seed",
                    "preprocessor", "train_batch_size"):
            if settings[key] != checkpoint["settings"][key]:
                raise ValueError(f"Checkpoint configuration differs for {key}")
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        del checkpoint
        fit_time = fit_peak = None
        log.info("Reused checkpoint %s", args.checkpoint)
    else:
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
    bank = model.model.memory_bank
    settings["bank_shape"] = list(bank.shape)
    settings["bank_bytes"] = bank.numel() * bank.element_size()
    settings["bank_dtype"] = str(bank.dtype)
    settings["bank_sha256"] = hashlib.sha256(bank.detach().cpu().numpy().tobytes()).hexdigest()
    if bank.device != device or bank.numel() == 0:
        raise RuntimeError("Expected a populated CUDA memory bank.")
    (output / "experiment_config.json").write_text(json.dumps(settings, indent=2) + "\n")
    if not args.checkpoint:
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
    masks = evaluation_masks(test, tuple(args.image_size))
    labels = np.array([c != "good" for c in categories])
    if scores.shape != (83,) or maps.shape != masks.shape or not np.isfinite(scores).all() or not np.isfinite(maps).all():
        raise RuntimeError("Invalid evaluation outputs.")

    write_csv(output / "predictions.csv", [
        {"image": path.relative_to(DATA).as_posix(), "category": category,
         "is_anomaly": int(label), "anomaly_score": float(score)}
        for path, category, label, score in zip(test, categories, labels, scores)
    ])
    np.savez_compressed(output / "raw_maps.npz", anomaly_maps=maps, gt_masks=masks)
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
        "seconds_per_image": predict_time / len(test),
        "images_per_second": len(test) / predict_time,
        "metric_seconds": perf_counter() - start,
        "fit_peak_gpu_allocated_mib": fit_peak, "inference_peak_gpu_allocated_mib": predict_peak,
    }
    write_csv(output / "metrics.csv", [results])
    log.info("Results: %s", results)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        logging.exception("Experiment failed")
        raise SystemExit(1) from None
