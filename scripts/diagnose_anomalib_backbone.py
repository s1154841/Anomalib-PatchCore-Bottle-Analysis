"""Measure GPU phase times separately from the formal PatchCore runs."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
from anomalib.models import Patchcore
from anomalib.models.components.sampling.k_center_greedy import KCenterGreedy
from lightning import seed_everything
from torch.utils.data import DataLoader

from anomalib_backbone_preflight import BACKBONES
from anomalib_patchcore_baseline import Bottle, DATA, write_csv
from summarize_anomalib_batch_size import read_csv


def instrument(stack, events, obj, method, phase):
    original = getattr(obj, method)

    def wrapped(*args, **kwargs):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        result = original(*args, **kwargs)
        end.record()
        events[phase].append((start, end))
        return result

    stack.enter_context(patch.object(obj, method, wrapped))


def totals(events, prefix, phases):
    return {f"{prefix}_{phase}_seconds": sum(start.elapsed_time(end) for start, end in events[phase]) / 1000
            for phase in phases}


@torch.no_grad()
def diagnose(root, group, trial):
    formal = root / f"batch_32/{group}/trial_{trial}"
    config = json.loads((formal / "experiment_config.json").read_text())
    seed_everything(0, workers=True)
    normal = sorted((DATA / "train/good").glob("*.png"))
    test = sorted((DATA / "test").glob("*/*.png"))
    assert len(normal) == 209 and len(test) == 83
    train = DataLoader(Bottle(normal), batch_size=32, shuffle=False, num_workers=4)
    loader = DataLoader(Bottle(test), batch_size=32, shuffle=False, num_workers=4)
    model = Patchcore(backbone=BACKBONES[group], post_processor=False,
                      evaluator=False, visualizer=False).cuda().train()
    torch_model = model.model
    events = defaultdict(list)
    extraction_phases = ("cnn", "pool_embed")
    with ExitStack() as stack:
        instrument(stack, events, torch_model.feature_extractor, "forward", "cnn")
        instrument(stack, events, torch_model.feature_pooler, "forward", "pool_embed")
        instrument(stack, events, torch_model, "generate_embedding", "pool_embed")
        instrument(stack, events, torch_model, "reshape_embedding", "pool_embed")
        instrument(stack, events, torch_model, "nearest_neighbors", "nn")
        instrument(stack, events, torch_model.anomaly_map_generator, "forward", "map")
        for images in train:
            torch_model(model.pre_processor(images.cuda()))
        torch.cuda.synchronize()
        fit = totals(events, "train", extraction_phases)
        events.clear()
        raw = torch.vstack(torch_model.embedding_store)
        torch_model.embedding_store.clear()
        assert raw.shape[0] == 214016
        torch.cuda.synchronize()
        start = perf_counter()
        sampler = KCenterGreedy(raw, model.coreset_sampling_ratio)
        torch_model.memory_bank = sampler.sample_coreset()
        torch.cuda.synchronize()
        coreset_time = perf_counter() - start
        projection = sampler.model.n_components
        del raw, sampler
        digest = hashlib.sha256(torch_model.memory_bank.cpu().numpy().tobytes()).hexdigest()
        if digest != config["bank_sha256"]:
            raise ValueError(f"Diagnostic bank differs from formal {group} trial {trial}")
        model.eval()
        scores = []
        for images in loader:
            pred = torch_model(model.pre_processor(images.cuda()))
            scores.extend(pred.pred_score.reshape(-1).cpu().tolist())
        torch.cuda.synchronize()
        inference = totals(events, "test", (*extraction_phases, "nn", "map"))
        nn_calls = len(events["nn"])
    reference_scores = [float(r["anomaly_score"]) for r in read_csv(formal / "predictions.csv")]
    np.testing.assert_allclose(scores, reference_scores, rtol=1e-5, atol=1e-5)
    row = dict(batch=32, experiment_id=group, trial=trial, backbone=BACKBONES[group], **fit,
               coreset_seconds=coreset_time, **inference, projection_dimensions=int(projection),
               test_nn_calls=nn_calls, bank_sha256=digest,
               maximum_image_score_delta=float(np.max(np.abs(np.array(scores) - reference_scores))))
    write_csv(root / f"phase_{group}_trial_{trial}.csv", [row])
    print("Verified diagnostic replay:", row, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--child", nargs=2, metavar=("EXPERIMENT_ID", "TRIAL"))
    args = parser.parse_args()
    root = args.root
    if args.child:
        diagnose(root, args.child[0], int(args.child[1]))
        return
    phases = []
    for group in BACKBONES:
        for trial in (1, 2, 3):
            if not (root / f"batch_32/{group}/trial_{trial}/metrics.csv").is_file():
                continue
            subprocess.run([sys.executable, __file__, str(root), "--child", group, str(trial)], check=True)
            phases.extend(read_csv(root / f"phase_{group}_trial_{trial}.csv"))
    if phases:
        write_csv(root / "phase_trials.csv", phases)


if __name__ == "__main__":
    main()
