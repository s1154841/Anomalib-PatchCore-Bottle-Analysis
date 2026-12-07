"""Replay the official sampler and measure coverage of fixed normal patch queries."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch
from anomalib.models import Patchcore
from anomalib.models.components.sampling.k_center_greedy import KCenterGreedy
from lightning import seed_everything
from torch.utils.data import DataLoader

from anomalib_coreset_preflight import RATIOS
from anomalib_patchcore_baseline import Bottle, DATA, write_csv

QUERY_SEED = 0
QUERY_COUNT = 4096
QUERY_BLOCK = 128


def coverage(model, raw, bank, queries):
    # Each query block is searched against the full bank, preserving all candidates.
    source = raw[queries].double()
    selected = bank.double()
    distances = []
    for query in source.split(QUERY_BLOCK):
        distances.append(model.euclidean_dist(query, selected).amin(dim=1).cpu())
    result = torch.cat(distances).numpy()
    direct = torch.cdist(source[:4], selected[:256], compute_mode="donot_use_mm_for_euclid_dist")
    torch.testing.assert_close(model.euclidean_dist(source[:4], selected[:256]).square(),
                               direct.square(), atol=1e-8, rtol=1e-10)
    # Also check the blocked reduction against a single full-bank matrix for 16 queries.
    torch.testing.assert_close(torch.tensor(result[:16], device="cuda"),
                               model.euclidean_dist(source[:16], selected).amin(dim=1),
                               atol=2e-5, rtol=1e-10)
    return result


@torch.no_grad()
def replay(root, batch, trial):
    groups = [g for g in RATIOS if (root / f"batch_{batch}/{g}/trial_{trial}/metrics.csv").is_file()]
    if not groups:
        return
    seed_everything(0, workers=True)
    model = Patchcore(post_processor=False, evaluator=False, visualizer=False).cuda().train()
    paths = sorted((DATA / "train/good").glob("*.png"))
    assert len(paths) == 209
    loader = DataLoader(Bottle(paths), batch_size=batch, shuffle=False, num_workers=4)
    torch.cuda.synchronize()
    start = perf_counter()
    for images in loader:
        model.model(model.pre_processor(images.cuda()))
    torch.cuda.synchronize()
    extraction_seconds = perf_counter() - start
    rng = (random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state())
    samples = np.sort(np.random.default_rng(QUERY_SEED).choice(214016, QUERY_COUNT, replace=False))
    if trial == 1:
        write_csv(root / f"coverage_queries_batch_{batch}.csv", [
            {"feature_index": int(i), "training_image": paths[i // 1024].relative_to(DATA).as_posix(),
             "patch_row": int(i % 1024 // 32), "patch_col": int(i % 32)}
            for i in samples
        ])
    phase_rows, coverage_rows, selections, query_distances = [], [], {}, {}
    # Retain ordered embeddings across diagnostic replays. The measured sampler
    # interval starts after stacking; the formal total fit remains untouched.
    raw = torch.vstack(model.model.embedding_store)
    model.model.embedding_store.clear()
    assert raw.shape == (214016, 1536)
    for group in groups:
        random.setstate(rng[0])
        np.random.set_state(rng[1])
        torch.set_rng_state(rng[2])
        torch.cuda.set_rng_state(rng[3])
        torch.cuda.synchronize()
        start = perf_counter()
        sampler = KCenterGreedy(raw, RATIOS[group])
        indices = sampler.select_coreset_idxs()
        bank = raw[indices]
        torch.cuda.synchronize()
        sampling_seconds = perf_counter() - start
        settings = json.loads((root / f"batch_{batch}/{group}/trial_{trial}/experiment_config.json").read_text())
        digest = hashlib.sha256(bank.cpu().numpy().tobytes()).hexdigest()
        if digest != settings["bank_sha256"]:
            raise ValueError(f"Sampler replay differs from formal bank {batch}/{group}/{trial}")
        assert len(indices) == len(set(indices))
        phase_rows.append(dict(batch=batch, experiment_id=group, trial=trial, ratio=RATIOS[group],
                               feature_seconds=extraction_seconds, sampling_seconds=sampling_seconds,
                               projection_dimensions=sampler.model.n_components,
                               bank_sha256=digest))
        if trial == 1:
            selections[group] = np.array(indices)
            distances = coverage(model.model, raw, bank, samples)
            query_distances[group] = distances
            coverage_rows.append(dict(batch=batch, experiment_id=group, ratio=RATIOS[group],
                                      sample_seed=QUERY_SEED, sample_count=QUERY_COUNT, query_chunk=QUERY_BLOCK,
                                      mean=float(distances.mean()), median=float(np.median(distances)),
                                      p95=float(np.percentile(distances, 95)), maximum=float(distances.max())))
        print(f"Verified replay: batch {batch} {group} trial {trial}", flush=True)
        del sampler, bank
    write_csv(root / f"phase_batch_{batch}_trial_{trial}.csv", phase_rows)
    if trial == 1:
        write_csv(root / f"coverage_batch_{batch}.csv", coverage_rows)
        np.savez_compressed(root / f"coreset_indices_batch_{batch}.npz", **selections)
        np.savez_compressed(root / f"coverage_distances_batch_{batch}.npz",
                            query_indices=samples, **query_distances)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--child", nargs=2, type=int, metavar=("BATCH", "TRIAL"))
    args = parser.parse_args()
    root = args.root
    if args.child:
        replay(root, *args.child)
        return
    phases, all_coverage, nesting = [], [], []
    import csv
    for batch in (32, 16):
        if not (root / f"batch_{batch}").is_dir():
            continue
        for trial in (1, 2, 3):
            subprocess.run([sys.executable, __file__, str(root), "--child", str(batch), str(trial)], check=True)
            phase_file = root / f"phase_batch_{batch}_trial_{trial}.csv"
            if phase_file.is_file():
                with phase_file.open() as file:
                    phases.extend(csv.DictReader(file))
        coverage_file = root / f"coverage_batch_{batch}.csv"
        if not coverage_file.is_file():
            continue
        with coverage_file.open() as file:
            all_coverage.extend(csv.DictReader(file))
        with (np.load(root / f"coreset_indices_batch_{batch}.npz", allow_pickle=False) as bank,
              np.load(root / f"coverage_distances_batch_{batch}.npz", allow_pickle=False) as distances):
            keys = sorted(bank.files, key=RATIOS.__getitem__)
            for i, small in enumerate(keys):
                for large in keys[i + 1:]:
                    left, right = bank[small], bank[large]
                    nesting.append(dict(batch=batch, smaller=small, larger=large,
                                        smaller_size=len(left), larger_size=len(right),
                                        shared_patches=int(np.intersect1d(left, right).size),
                                        is_ordered_prefix=bool(np.array_equal(left, right[:len(left)])),
                                        sampled_queries_with_increase_gt_2e_5=int(
                                            np.count_nonzero(distances[large] - distances[small] > 2e-5),
                                        )))
    if phases:
        write_csv(root / "phase_trials.csv", phases)
    if all_coverage:
        write_csv(root / "coreset_coverage.csv", all_coverage)
    if nesting:
        write_csv(root / "coreset_nesting.csv", nesting)


if __name__ == "__main__":
    main()
