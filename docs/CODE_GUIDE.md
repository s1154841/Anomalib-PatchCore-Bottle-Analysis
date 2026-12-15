[English](CODE_GUIDE.md) / [繁體中文](CODE_GUIDE_ZH.md)

# Changing Parameters and Tracing the Implementation

This repository includes the complete Bottle category of the MVTec AD dataset, located in `datasets/bottle/`. It contains training images, test images, and ground truth masks for anomalous regions. Users can reproduce the experiments after downloading or cloning this repository without downloading the Bottle dataset separately.

| Experimental factor | Local parameter | Corresponding Anomalib source |
|---|---|---|
| Train/Eval batch | scripts/anomalib_patchcore_experiment.py L44–58, L77–78 | TimmFeatureExtractor.forward and PatchcoreModel.nearest_neighbors |
| Feature layers | layers in the same file, L89–94 | torch_model.py L195–248 generate_embedding / reshape_embedding |
| Coreset ratio | coreset_sampling_ratio in the same file | torch_model.py L251–281 and k_center_greedy.py L47–50, L104–131 |
| Backbone | backbone in the same file | timm feature extractor and model stage outputs |

The project adds a data pipeline, experiment CLI, parameter sweeps and results analysis. It calls the official model without modifying third-party core packages.

- **Training** reads only normal images with the CNN frozen in eval/no_grad mode. embedding_store collects features for vstack followed by coreset selection.
- **Inference** assigns each patch its minimum Euclidean distance and reweights the maximum patch score using 9 neighbors. The heatmap undergoes interpolation and Gaussian smoothing.
- **Evaluation** reads labels and ground-truth masks only after inference. Post-processing and the Lightning evaluation path are disabled.
- **Resources** follow P=H×W, D=the sum of channel counts across selected layers, M=floor(209×P×ratio), float32 bank bytes=4MD and distance matrix bytes=4BPM.

[Upstream documentation](https://anomalib.readthedocs.io/en/v2.2.0/markdown/guides/reference/models/image/patchcore.html)

The only operational change from the original experiments is that the five Bash runners now default HF_HUB_OFFLINE to 0 to allow the initial download. Set it to 1 for offline use. The Python experiment scripts are unchanged. Historical outputs now reside in evidence/ and new results go to results/.
