# CoSAE

Training and evaluation code for semantic consistency in sparse autoencoders
of visual patch features. The Python package keeps the name `spatial_sae` for
checkpoint and import compatibility.

## Installation

Use Python 3.12 and install from the checkout root:

```bash
uv sync --locked --python 3.12
source .venv/bin/activate
```

## Pretrained Checkpoints

[CoSAE, Vanilla MSAE and MonoLoss checkpoints](https://huggingface.co/eyadshami/CoSAE)
are available for CLIP ViT-B/16:

```bash
hf download eyadshami/CoSAE --local-dir /path/to/checkpoints
```

Use `/path/to/checkpoints/cosae`, `/path/to/checkpoints/vanilla` or
`/path/to/checkpoints/monoloss` as the SAE run directory in the evaluation
commands below. The model page includes an image-to-concept example.

## Datasets

Download and prepare the evaluation datasets:

```bash
mkdir -p datasets
bash scripts/download_datasets.sh voc2012 datasets/VOC2012
bash scripts/download_datasets.sh coco-stuff datasets/coco_stuff164k
bash scripts/download_datasets.sh partimagenet datasets/PartImageNet
```

The helper downloads official archives, extracts them, prepares annotations
and checks them with the evaluation loaders. Each destination must be new.
COCO-Stuff prepares the validation split. PartImageNet also downloads the small
official ImageNet devkit for class names.

- **CC3M:** available on [Hugging Face](https://huggingface.co/datasets/google-research-datasets/conceptual_captions) as captions and image URLs. Download and prepare the images yourself.
- **ImageNet:** download and prepare it through [ImageNet](https://www.image-net.org/challenges/LSVRC/2012/).
- **Cityscapes:** download it through [Cityscapes](https://www.cityscapes-dataset.com/downloads/) and prepare train-ID masks with their [official scripts](https://github.com/mcordts/cityscapesScripts).

The helper prints acquisition instructions for these three datasets without
downloading them. Place Cityscapes in `datasets/cityscapes`; datasets stored
elsewhere can be linked into `datasets/`.

## Training

The default experiment trains a Matryoshka SAE on CC3M using frozen CLIP
ViT-B/16 patch features and DINOv3 ViT-B/16 semantic supervision.

| Setting | Default |
| --- | --- |
| Dictionary size | 4096 concepts |
| Sparsity | BatchTopK, k = 20 |
| Group sizes | 256, 512, 1024, 2304 |
| Training | 3 epochs, batch size 1024, learning rate 0.0001 |
| Semantic supervision | First three cumulative prefixes |
| Prefix weights | 4/7, 2/7, 1/7 |
| Semantic loss weight | 10 |
| Positive / negative margins | 0.7 / 0.1 |
| Teacher affinity threshold | 0.2 |
| Semantic gradients | Straight-through estimator |

Run the commands below from the checkout root and replace each placeholder
with your local path.

### Extract Features and Affinities

#### DINOv3

Extract CLIP ViT-B/16 features and DINOv3 ViT-B/16 affinities. DINOv3 requires
access to its Hugging Face checkpoint.

```bash
python -m scripts.training.save_activations --config-name paper \
  data.root_path=/path/to/cc3m/shards \
  activation_extraction.saving_dump_root=/path/to/cc3m/artifacts
```

#### TIPSv2

Extract CLIP ViT-L/14 features and TIPSv2-B/14 affinities. This changes both
the CLIP backbone and the teacher. TIPSv2 uses the pinned model code in the registry.

```bash
python -m scripts.training.extract_registered_activations \
  --config-name cc3m_clip_l14_tipsv2 \
  data.root_path=/path/to/cc3m/shards \
  activation_extraction.artifact_root=/path/to/tips/artifacts
```

Use the feature and affinity cache paths recorded in the extraction manifest.

### Train CoSAE

With the DINOv3 cache:

```bash
python -m scripts.training.train_sae --config-name paper \
  activation_extraction.cache_dir=/path/to/cc3m/cache \
  hydra.run.dir=outputs/cosae
```

With the TIPSv2 cache:

```bash
python -m scripts.training.train_sae --config-name cc3m_clip_l14_tipsv2_training \
  activation_extraction.feature_cache_dir=/path/to/clip/features \
  activation_extraction.affinity_cache_dir=/path/to/tips/affinities \
  hydra.run.dir=outputs/cosae_tips
```

### Train Vanilla MSAE

```bash
python -m scripts.training.train_sae --config-name paper \
  activation_extraction.cache_dir=/path/to/cc3m/cache \
  sae.use_spatial_loss=false sae_training.lambda_spatial=0 \
  hydra.run.dir=outputs/vanilla
```

For a TIPSv2-matched Vanilla model, use the same CLIP-L/14 cache:

```bash
python -m scripts.training.train_sae --config-name cc3m_clip_l14_tipsv2_training \
  activation_extraction.feature_cache_dir=/path/to/clip/features \
  activation_extraction.affinity_cache_dir=/path/to/tips/affinities \
  sae.use_spatial_loss=false sae_training.lambda_spatial=0 \
  hydra.run.dir=outputs/vanilla_clip_l14
```

### Train MonoLoss

MonoLoss uses final-layer DINOv3 patch embeddings. Extract these on the same
images, in the same order as the CLIP cache:

```bash
python -m experiments.patch_monoloss.save_dino_patch_embeddings \
  --config-name paper_monoloss \
  data.root_path=/path/to/cc3m/shards \
  patch_monoloss.dino_cache_root=/path/to/dino/patch/embeddings
```

After preparing that cache:

```bash
python -m experiments.patch_monoloss.train --config-name paper_monoloss \
  activation_extraction.cache_dir=/path/to/cc3m/cache \
  patch_monoloss.dino_cache_root=/path/to/dino/patch/embeddings \
  hydra.run.dir=outputs/monoloss
```

Each run saves its configuration, checkpoint and metrics. Use a separate
output directory for each run.

## Evaluation

These commands evaluate the full dictionary. Replace `/path/to/sae/run` with
the training output directory. Segmentation dataset roots default to `datasets/`.

### Reconstruction R2

Uses the trained SAE and cached CC3M CLIP features.

```bash
python -m scripts.evaluation.reconstruction_r2.evaluate \
  /path/to/sae/run --activation-cache /path/to/cc3m/cache \
  --dataset-name cc3m --batch-size 1024
```

### Locality and Locality Consistency

Both metrics use the trained SAE, its CLIP backbone and segmentation masks.
The command computes both scores.

```bash
python -m scripts.evaluation.locality.evaluate_locality \
  /path/to/sae/run --dataset voc20
```

### Representation Consistency

Uses the trained SAE, its CLIP backbone and segmentation masks.

```bash
python -m scripts.evaluation.cross_image_comparison.evaluate_cross_image_comparison \
  /path/to/sae/run --dataset voc20
```

### ImageNet Feature Cache

Extract CLIP ViT-B/16 patch features for the default models. C2 needs the
validation cache; classification needs both splits.

```bash
python -m scripts.evaluation.c2.save_imagenet_clip_activations \
  +evaluation=imagenet_activations \
  evaluation.dataset.split=train \
  evaluation.dataset.images_root=/path/to/imagenet/train \
  evaluation.output_root=/path/to/artifacts

python -m scripts.evaluation.c2.save_imagenet_clip_activations \
  +evaluation=imagenet_activations \
  evaluation.dataset.split=val \
  evaluation.dataset.images_root=/path/to/imagenet/val \
  evaluation.output_root=/path/to/artifacts
```

Caches are saved under `clip_activations/imagenet/<split>/<model>` inside the
output root. Use these paths in the commands below.

### C2

Uses the trained SAE, cached CLIP features and ImageNet images. Choose
DINOv2-S/14 or TIPSv2-B/14 as the semantic reference. Both use AnyUp.
DINOv2 and AnyUp load through Torch Hub; TIPSv2 loads through Hugging Face.

With DINOv2:

```bash
python -m scripts.evaluation.c2.evaluate_c2 +evaluation=c2 \
  evaluation.sae_run_dir=/path/to/sae/run \
  evaluation.dataset.images_root=/path/to/imagenet/val \
  evaluation.clip_activations_dir=/path/to/imagenet/val/cache \
  evaluation.c2.reference_model=dinov2
```

With TIPSv2:

```bash
python -m scripts.evaluation.c2.evaluate_c2 +evaluation=c2 \
  evaluation.sae_run_dir=/path/to/sae/run \
  evaluation.dataset.images_root=/path/to/imagenet/val \
  evaluation.clip_activations_dir=/path/to/imagenet/val/cache \
  evaluation.c2.reference_model=tipsv2_b14
```

### Decoder Stability

Decoder stability requires four models trained with different random seeds.

```bash
python -m scripts.evaluation.sae_overlap.evaluate_seed_overlap \
  /path/to/models wprefix
```

### Sparse-Concept Classification

The paper trains a linear classifier on concatenated max- and average-pooled
sparse codes. This uses the trained SAE and ImageNet CLIP caches, with no
text encoder or additional pretrained model.

```bash
python -m scripts.evaluation.classification.train_linear_probe \
  --sae-run-dir /path/to/sae/run \
  --train-activations-dir /path/to/imagenet/train/cache \
  --val-activations-dir /path/to/imagenet/val/cache \
  --concept-mode sparse --pooling mean_max
```

Training uses Adam for 50 epochs, with learning rate 0.0001 and batch size
4096. Results report final-epoch validation accuracy.

## Planned

- Release code and checkpoints for targeted model steering.

## License

Our code is released under the [MIT license](LICENSE), allowing reuse,
modification and redistribution, including commercial use, with the required
license notices retained. Adapted upstream code keeps its original terms,
listed in [Third-Party Notices](THIRD_PARTY_NOTICES.md). Model weights,
downloaded model code and datasets are subject to their own licenses.

## Branches

- `main`: CoSAE, Vanilla MSAE, patch-level MonoLoss and evaluation.
- `dev`: additional experiments and linear segmentation.
