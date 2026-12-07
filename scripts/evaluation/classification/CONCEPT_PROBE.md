# Sparse-Concept Classification

The SAE is frozen. Encode each patch with its saved inference threshold,
pool the full sparse dictionary, then train a bias-free linear classifier
using ImageNet labels. Poolings are `mean`, `max`, and `mean_max` (max followed
by mean concatenation). No text encoder is involved.

Inputs are a complete SAE run directory and ImageNet train/validation caches
written by `scripts.evaluation.c2.save_imagenet_clip_activations`. The loader
checks feature dimension, model, class ordering, sample rows and manifests.

```bash
python -m scripts.evaluation.classification.train_linear_probe \
  --sae-run-dir outputs/cosae_seed42 \
  --train-activations-dir /path/to/imagenet/train/cache \
  --val-activations-dir /path/to/imagenet/val/cache \
  --concept-mode sparse --pooling all
```

Defaults are 50 epochs, Adam lr=0.0001, batch size 4096, probe seed 42.
Report final-epoch validation accuracy. Validation does not select an epoch.
Results are under `evaluation/classification/sparse_threshold/<pooling>`.

To separate expensive encoding from independent head jobs, first use
`--stage cache --pooling all --pooled-cache-dir /path/to/pooled` with the
same input arguments. After completion, use `--stage train`, the same cache
directory, and one of `--pooling mean`, `max`, or `mean_max` per job. Cache
manifests record checkpoint hashes, threshold, pooling and source metadata.
Run directories must remain unchanged until dependent jobs complete.

`encode_sparse_concepts` maps `[B,P,D]` patches to `[B,P,C]` codes.
`mean_max_pool` produces `[B,2C]` vectors. Mean/max arrays are saved in
float16 on disk, then cast to float32 for classifier computation.
`PooledConceptProbe` maps the selected pooled vector to 1000 class scores.
Checkpoint and history files support the existing resume protocol.
