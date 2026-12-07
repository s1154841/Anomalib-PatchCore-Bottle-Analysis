"""Probe Anomalib PatchCore shapes and GPU budget for Coreset Ratio runs."""
import argparse
from pathlib import Path

import torch
from anomalib.models import Patchcore

from anomalib_patchcore_baseline import write_csv

RATIOS = {"E13": 0.20, "E11": 0.01, "E12": 0.05, "E00": 0.10}


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    model = Patchcore(post_processor=False, evaluator=False, visualizer=False).cuda().eval()
    image = model.pre_processor(torch.zeros(1, 3, 256, 256, device="cuda"))
    features = model.model.feature_extractor(image)
    patches = model.model.reshape_embedding(model.model.generate_embedding({
        layer: model.model.feature_pooler(value) for layer, value in features.items()
    }))
    p, d = patches.shape
    assert (p, d) == (1024, 1536) and patches.dtype == torch.float32
    torch.cuda.synchronize()
    free, total = torch.cuda.mem_get_info()
    rows = []
    for batch in (32, 16):
        for group, ratio in RATIOS.items():
            n = int(209 * p * ratio)
            matrix = batch * p * n * patches.element_size()
            # Previous E00 peak included about two dense matrices plus other allocations.
            # Check free memory with a conservative extra GiB for remaining allocations.
            budget = 2 * matrix + 2**30
            row = dict(experiment_id=group, ratio=ratio, batch=batch, gpu=torch.cuda.get_device_name(),
                       gpu_free_bytes=free, gpu_total_bytes=total, vector_dimensions=d,
                       patches_per_image=p, coreset_input=209 * p, coreset_output=n,
                       bank_mib=n * d * 4 / 2**20, distance_query_rows=batch * p,
                       distance_gib=matrix / 2**30, budget_gib=budget / 2**30,
                       status="eligible" if budget <= free else "skipped_capacity")
            rows.append(row)
            print(row, flush=True)
    write_csv(root / "resource_estimation.csv", rows)


if __name__ == "__main__":
    main()
