"""Verify the fixed lightweight configurations on the installed Anomalib."""
import argparse
from pathlib import Path

from anomalib.models import Patchcore
from anomalib.models.components.sampling.k_center_greedy import KCenterGreedy
import torch

from anomalib_backbone_preflight import parameters
from anomalib_patchcore_baseline import write_csv

CONFIGS = {
    "E00": ("wide_resnet50_2", ("layer2", "layer3"), .10, 32, 32),
    "E16": ("wide_resnet50_2", ("layer2",), .10, 32, 4),
    "E17": ("wide_resnet50_2", ("layer2",), .05, 32, 4),
    "E18": ("resnet18", ("layer2",), .05, 32, 4),
}


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    output = parser.parse_args().root
    rows = []
    for group, (backbone, layers, ratio, train_batch, eval_batch) in CONFIGS.items():
        model = Patchcore(backbone=backbone, layers=layers, coreset_sampling_ratio=ratio,
                          post_processor=False, evaluator=False, visualizer=False).cuda().eval()
        image = model.pre_processor(torch.zeros(1, 3, 256, 256, device="cuda"))
        extractor = model.model.feature_extractor
        macs = []

        def count(module, _inputs, result):
            macs.append(result.numel() * (module.in_channels // module.groups)
                        * module.kernel_size[0] * module.kernel_size[1])

        hooks = [layer.register_forward_hook(count) for layer in extractor.modules()
                 if isinstance(layer, torch.nn.Conv2d)]
        observed = extractor(image)
        for hook in hooks:
            hook.remove()
        embedding = model.model.generate_embedding({k: model.model.feature_pooler(v) for k, v in observed.items()})
        patches = model.model.reshape_embedding(embedding)
        n, d = patches.shape
        before, after = 209 * n, int(209 * n * ratio)
        assert n == 1024 and patches.dtype == torch.float32
        assert d == {"E00":1536, "E16":512, "E17":512, "E18":128}[group]
        sampler = KCenterGreedy(patches, ratio)
        projection = sampler.model._johnson_lindenstrauss_min_dim(before, sampler.model.eps)
        free, total = torch.cuda.mem_get_info()
        rows.append(dict(experiment_id=group, backbone=backbone, layers="+".join(layers),
                         coreset_ratio=ratio, train_batch_size=train_batch, eval_batch_size=eval_batch,
                         feature_shapes=";".join(f"{layer}="+"x".join(map(str, value.shape))
                                                 for layer, value in observed.items()),
                         embedding_shape="x".join(map(str, embedding.shape)),
                         patches_per_image=n, vector_dimensions=d, coreset_input=before,
                         coreset_output=after, projection_dimensions=int(projection),
                         extractor_parameters=parameters(extractor), conv_macs_per_image=sum(macs),
                         bank_bytes=after*d*4, bank_mib=after*d*4/2**20,
                         distance_shape=f"{eval_batch*n}x{after}",
                         distance_gib=eval_batch*n*after*4/2**30,
                         gpu=torch.cuda.get_device_name(), gpu_free_bytes=free, gpu_total_bytes=total))
        print(rows[-1], flush=True)
        del model, extractor, observed, embedding, patches, sampler, image, hooks
        torch.cuda.empty_cache()
    write_csv(output / "resource_estimation.csv", rows)


if __name__ == "__main__":
    main()
