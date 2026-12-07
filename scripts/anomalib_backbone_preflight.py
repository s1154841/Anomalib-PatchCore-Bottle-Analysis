"""Probe Anomalib's actual backbone graph, weights and resource requirements."""
import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path

from huggingface_hub import try_to_load_from_cache
import timm
import torch
from anomalib.models import Patchcore
from anomalib.models.components.sampling.k_center_greedy import KCenterGreedy

from anomalib_patchcore_baseline import write_csv

BACKBONES = {"E00": "wide_resnet50_2", "E14": "resnet18", "E15": "resnet50"}
LAYERS = ["layer2", "layer3"]


def parameters(model):
    return sum(p.numel() for p in model.parameters())


def weight_info(cfg):
    repo = cfg.get("hf_hub_id")
    # timm prefers model.safetensors when available for these default weights.
    cached = try_to_load_from_cache(repo, "model.safetensors") if repo else None
    if not isinstance(cached, str) and repo:
        cached = try_to_load_from_cache(repo, "pytorch_model.bin")
    if not isinstance(cached, str):
        raise RuntimeError(f"Cannot identify the downloaded checkpoint for {repo}")
    path = Path(cached)
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    return dict(weights_name=cfg["tag"], weights_source=f"https://huggingface.co/{repo}",
                weights_revision=path.parent.name, weights_file=path.name, weights_sha256=digest,
                pretrained_input_size=cfg.get("input_size"), pretrained_mean=cfg.get("mean"),
                pretrained_std=cfg.get("std"), pretrained_crop_pct=cfg.get("crop_pct"),
                pretrained_interpolation=cfg.get("interpolation"))


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    architecture, shapes, resources, weights = [], [], [], {}
    for group, backbone in BACKBONES.items():
        full = timm.create_model(backbone, pretrained=False).cuda().eval()
        model = Patchcore(backbone=backbone, post_processor=False,
                          evaluator=False, visualizer=False).cuda().eval()
        cfg = timm.get_pretrained_cfg(backbone).to_dict()
        weights[group] = weight_info(cfg)
        extractor = model.model.feature_extractor
        image = model.pre_processor(torch.zeros(1, 3, 256, 256, device="cuda"))
        macs, visited, active_parameters = {}, [], {}
        hooks = []
        for name, module in extractor.feature_extractor.named_modules():
            if name and "." not in name:
                hooks.append(module.register_forward_hook(lambda m, _x, _y, name=name: visited.append(name)))
            if not list(module.children()):
                def count(m, _x, y, name=name):
                    active_parameters[name] = sum(p.numel() for p in m.parameters(recurse=False))
                    if isinstance(m, torch.nn.Conv2d):
                        macs[name] = y.numel() * (m.in_channels // m.groups) * m.kernel_size[0] * m.kernel_size[1]
                hooks.append(module.register_forward_hook(count))
        features = extractor(image)
        for hook in hooks:
            hook.remove()
        embedding = model.model.generate_embedding({k: model.model.feature_pooler(v) for k, v in features.items()})
        patches = model.model.reshape_embedding(embedding)
        n, d = patches.shape
        pre, post = 209 * n, int(209 * n * .1)
        assert n == 1024 and patches.dtype == torch.float32
        sampler = KCenterGreedy(patches, .1)
        projection = int(sampler.model._johnson_lindenstrauss_min_dim(pre, sampler.model.eps))
        free, total = torch.cuda.mem_get_info()
        architecture.append(dict(experiment_id=group, backbone=backbone, timm=version("timm"),
                                 full_parameters=parameters(full), extractor_parameters=parameters(extractor),
                                 visited_leaf_parameters=sum(active_parameters.values()),
                                 forward_modules=",".join(visited), conv_macs_per_image=sum(macs.values()),
                                 conv_flops_per_image=2*sum(macs.values()), **weights[group]))
        # Full backbone probe obtains the four stages, including the unused layer4.
        x = full.maxpool(full.act1(full.bn1(full.conv1(image))))
        for stage in ("layer1", "layer2", "layer3", "layer4"):
            blocks = getattr(full, stage)
            x = blocks(x)
            first = blocks[0]
            shapes.append(dict(experiment_id=group, backbone=backbone, stage=stage,
                               block_type=type(first).__name__, blocks=len(blocks),
                               first_block_conv2_channels=first.conv2.out_channels,
                               inner_3x3_channels=(first.conv2.out_channels if hasattr(first, "conv3")
                                                   else first.conv1.out_channels),
                               full_stage_output="x".join(map(str, x.shape)),
                               participates_in_patchcore=stage in visited,
                               returned_feature_shape="x".join(map(str, features[stage].shape)) if stage in features else "",
                               embedding_shape="x".join(map(str, embedding.shape)),
                               patch_vector_shape=f"{n}x{d}"))
        resources.append(dict(experiment_id=group, backbone=backbone, patches_per_image=n,
                              vector_dimensions=d, coreset_input=pre, coreset_output=post,
                              projection_dimensions=projection, bank_mib=post*d*4/2**20,
                              distance_query_rows=32*n, distance_gib=32*n*post*4/2**30,
                              gpu=torch.cuda.get_device_name(), gpu_free_bytes=free, gpu_total_bytes=total))
        print(architecture[-1], resources[-1], flush=True)
        del model, extractor, full, features, embedding, patches, sampler, image, x, blocks, first
        torch.cuda.empty_cache()
    write_csv(root / "backbone_architecture.csv", architecture)
    write_csv(root / "feature_shapes.csv", shapes)
    write_csv(root / "resource_estimation.csv", resources)
    (root / "weights.json").write_text(json.dumps(weights, indent=2) + "\n")


if __name__ == "__main__":
    main()
