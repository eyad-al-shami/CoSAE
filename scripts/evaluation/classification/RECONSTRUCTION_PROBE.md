# Reconstructed-Feature Classification

Frozen CLIP and SAE representations feed an affine 512-to-1000 ImageNet
classifier. Pool full SAE reconstructions by their patch mean, then normalize
the image vector. Train for 50 epochs with Adam, lr=0.001, batch size 4096
and probe seed 42. Report final-epoch validation top-1/top-5, not the best epoch.

Reconstruction uses BatchTopK (`use_threshold=False`) in fixed 1024-image
batches in cache order, including the final short batch. This is the original
experiment protocol, not independent threshold inference. Training keeps
pooled image vectors in memory, not a second patch-feature cache.

The study trains an original-CLIP head and a separate head per SAE. It also
evaluates the original head on each SAE reconstruction. Inputs are ImageNet
labels only, without class text embeddings.

## Inputs

- Train/validation caches produced by `save_imagenet_clip_activations.py`,
  with manifests, sample ordering and raw memmaps. Full ImageNet splits are
  required (1,281,167 training and 50,000 validation images).
- An ImageNet class-index JSON mapping `"0"` through `"999"` to
  `[synset, description]`, in the same class order as the caches.
- A JSON file with a `models` list. Each record has `family`, `seed`, and
  an absolute `checkpoint` path to `checkpoints/trainer_0/ae.pt`.
  Include each seed 42-45 for each family: `plain_ef8_k20_fraction_1`,
  `monoloss_weight_10`, and `spatial_weight_10`. Preparation checks the
  saved trainer settings and records input hashes.

```bash
python -m scripts.evaluation.classification.reconstruction_probe prepare \
  --study-dir outputs/reconstruction_probe --paper-snapshot /path/to/models.json \
  --train-cache /path/to/imagenet/train/cache --val-cache /path/to/imagenet/val/cache \
  --class-index /path/to/imagenet_class_index.json
python -m scripts.evaluation.classification.reconstruction_probe run \
  --study-dir outputs/reconstruction_probe --index 0
python -m scripts.evaluation.classification.reconstruction_probe run \
  --study-dir outputs/reconstruction_probe --index 1
python -m scripts.evaluation.classification.reconstruction_probe summarize \
  --study-dir outputs/reconstruction_probe
```

Index 0 trains the original head. Indices 1-12 follow the saved study's model
order and can run independently after index 0. Summary requires all twelve
model results. Each output includes `head.pt`, `history.json` and `metrics.json`.

`probe_utils.py` owns checkpoint checks, exact reconstruction, normalization
and scoring. `ImageNetActivationDataset` reads `[N,196,512]` patch arrays and
integer labels. `PooledSplit` stores `[N,512]` unit image vectors and labels.
Do not edit source files or inputs while a prepared study is running: the
runner checks their hashes and refuses protocol mismatches.
