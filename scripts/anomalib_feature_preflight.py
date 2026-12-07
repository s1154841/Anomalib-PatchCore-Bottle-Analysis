"""Measure feature shapes and calculate memory requirements before a feature sweep."""
import argparse
from pathlib import Path

import torch
from anomalib.models import Patchcore

from anomalib_patchcore_baseline import write_csv

LAYERS = {
    "E00": ("layer2", "layer3"), "E07": ("layer2",), "E08": ("layer3",),
    "E09": ("layer1", "layer2"), "E10": ("layer3", "layer4"),
}


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output
    device = torch.device("cuda:0")
    gpu = torch.cuda.get_device_properties(device)
    shapes, estimates = [], []
    for experiment, layers in LAYERS.items():
        model = Patchcore(layers=layers, post_processor=False, evaluator=False, visualizer=False).to(device).eval()
        features = model.model.feature_extractor(model.pre_processor(torch.zeros(1, 3, 256, 256, device=device)))
        embedding = model.model.generate_embedding({key: model.model.feature_pooler(val) for key, val in features.items()})
        patches = model.model.reshape_embedding(embedding)
        count, channels = patches.shape
        before, after = 209 * count, 209 * count // 10
        bpe = patches.element_size()
        shapes.extend(dict(experiment_id=experiment, layer=layer, feature_shape="x".join(map(str, features[layer].shape)),
                           embedding_shape="x".join(map(str, embedding.shape)), patch_vector_shape=f"{count}x{channels}",
                           patches_per_image=count, vector_dimensions=channels)
                      for layer in layers)
        for batch in (32, 2):
            distance_bytes = batch * count * after * bpe
            eligible = distance_bytes < gpu.total_memory
            estimates.append(dict(experiment_id=experiment, batch=batch, gpu=gpu.name, gpu_bytes=gpu.total_memory,
                                  dtype=str(patches.dtype), patches_per_image=count, vector_dimensions=channels,
                                  coreset_input=before, coreset_output=after, bank_mib=after * channels * bpe / 2**20,
                                  fit_raw_embeddings_gib=before * channels * bpe / 2**30,
                                  distance_query_rows=batch * count, distance_bank_columns=after,
                                  distance_gib=distance_bytes / 2**30,
                                  status="eligible" if eligible else "skipped_capacity",
                                  reason="" if eligible else "Single distance matrix exceeds total GPU capacity."))
            print(experiment, layers, batch, count, channels, after, f"{distance_bytes / 2**30:.3f} GiB", flush=True)
        del model, features, embedding, patches
    write_csv(output / "feature_shapes.csv", shapes)
    write_csv(output / "resource_estimation.csv", estimates)


if __name__ == "__main__":
    main()
