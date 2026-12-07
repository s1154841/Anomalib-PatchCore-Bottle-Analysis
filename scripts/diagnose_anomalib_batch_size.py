"""Re-extract ordered features and audit the sampled training patch indices."""

import argparse
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch
from lightning import seed_everything
from torch.utils.data import DataLoader

from anomalib.models import Patchcore
from anomalib_patchcore_baseline import Bottle, DATA
from summarize_anomalib_batch_size import read_csv


def digest(row):
    return hashlib.blake2b(row.tobytes(), digest_size=16).digest()


@torch.no_grad()
def diagnose(group, normal, reference):
    config = json.loads((group / "experiment_config.json").read_text())
    checkpoint = torch.load(group / "patchcore.pt", weights_only=True, map_location="cpu")
    bank = checkpoint["state_dict"]["model.memory_bank"].numpy()
    lookup = {digest(row): i for i, row in enumerate(bank)}
    if len(lookup) != len(bank):
        raise RuntimeError("Duplicate saved bank vectors prevent unique provenance mapping.")
    del checkpoint

    seed_everything(config["seed"], workers=True)
    model = Patchcore(post_processor=False, evaluator=False, visualizer=False).to("cuda:0")
    model.train()
    loader = DataLoader(Bottle(normal), batch_size=config["train_batch_size"], shuffle=False, num_workers=4)
    selected = np.full(len(bank), -1, dtype=np.int64)
    offset = 0
    max_delta = 0.0
    total_delta = 0.0
    different = 0
    for images in loader:
        # Read the normal model's append output while discarding stored batches.
        embedding = model.model(model.pre_processor(images.to("cuda:0"))).cpu().numpy()
        model.model.embedding_store.clear()
        end = offset + len(embedding)
        if group.parent.name == "E00":
            reference[offset:end] = embedding
        else:
            delta = np.abs(embedding - reference[offset:end])
            max_delta = max(max_delta, float(delta.max()))
            total_delta += float(delta.sum(dtype=np.float64))
            different += int(np.count_nonzero(delta))
        for j, feature in enumerate(embedding):
            index = lookup.get(digest(feature))
            if index is not None:
                if selected[index] != -1:
                    raise RuntimeError("Multiple source patches match a bank entry.")
                selected[index] = j + offset
        offset = end
    if offset != reference.shape[0] or np.any(selected < 0):
        raise RuntimeError(f"Provenance replay matched {(selected >= 0).sum()}/{len(selected)} entries.")
    np_rng = np.random.get_state()
    return selected, {
        "train_batch_size": config["train_batch_size"],
        "feature_rows": offset,
        "features_max_abs_delta_vs_e00": max_delta,
        "features_mean_abs_delta_vs_e00": total_delta / reference.size,
        "different_feature_values": different,
        "python_rng_after_extraction": hashlib.sha256(repr(random.getstate()).encode()).hexdigest(),
        "numpy_rng_after_extraction": hashlib.sha256(
            np_rng[1].tobytes() + repr((np_rng[0], *np_rng[2:])).encode(),
        ).hexdigest(),
        "cpu_rng_after_extraction": hashlib.sha256(torch.random.get_rng_state().numpy().tobytes()).hexdigest(),
        "cuda_rng_after_extraction": hashlib.sha256(torch.cuda.get_rng_state().numpy().tobytes()).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    normal = [DATA / row["image"] for row in read_csv(root / "E00/trial_1/manifest.csv") if row["split"] == "train"]
    assert len(normal) == 209 and all(path.parent == DATA / "train/good" for path in normal)
    reference = np.empty((209 * 1024, 1536), dtype=np.float32)
    results = {}
    selections = {}
    for experiment_id in ("E00", "E01", "E02", "E03"):
        selected, stats = diagnose(root / experiment_id / "trial_1", normal, reference)
        selections[experiment_id] = selected
        e00 = selections["E00"]
        stats["shared_selected_patches_with_e00"] = int(np.intersect1d(e00, selected).size)
        stats["same_selection_order_as_e00"] = bool(np.array_equal(e00, selected))
        results[experiment_id] = stats
        print(experiment_id, stats, flush=True)
    np.savez_compressed(root / "coreset_source_indices.npz", **selections)
    (root / "feature_diagnostics.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
