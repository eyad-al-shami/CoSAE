# CoSAE

Training and evaluation code for semantic consistency in sparse autoencoders
of visual patch features. The Python package keeps the name `spatial_sae` for
checkpoint and import compatibility.

## Branches

- `main`: the paper's CoSAE, Vanilla MSAE and patch-level MonoLoss,
  core evaluations and published training ablations.
- `dev`: the same code plus mask-supervised and joint training, Otsu/energy
  affinity targets, C2R, experimental objectives and linear segmentation.

## Installation

Use Python 3.12 and install from the checkout root:

```bash
uv sync --locked --python 3.12
source .venv/bin/activate
```

The experiments use `dictionary-learning==0.1.0`. C2 loads DINOv2 and AnyUp
through Torch Hub. DINOv3 requires access to its Hugging Face checkpoint.
TIPSv2 loads pinned remote model code from the registry.

## Datasets

Download public dataset archives into a new directory under an existing parent:

```bash
bash scripts/download_datasets.sh voc2012 /path/to/downloads/voc2012
bash scripts/download_datasets.sh coco-stuff /path/to/downloads/coco-stuff
bash scripts/download_datasets.sh partimagenet /path/to/downloads/partimagenet
```

`coco-stuff` downloads validation images and the authors' train/validation
mask archive. `coco-train-images` separately downloads the training images
needed by the dev segmentation study.

| Dataset | Official source | Required local input |
| --- | --- | --- |
| CC3M | [Google Conceptual Captions](https://github.com/google-research-datasets/conceptual-captions) | Train/validation images packaged as WebDataset tar shards |
| ImageNet-1K | [ImageNet ILSVRC 2012](https://www.image-net.org/challenges/LSVRC/2012/) | Train/validation images organized into the 1000 synset folders |
| PASCAL VOC 2012 | [Oxford VOC2012](https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/voc2012/) | `datasets/VOC2012/{JPEGImages,SegmentationClass,ImageSets}` |
| COCO-Stuff 164K | [Dataset authors](https://github.com/nightrome/cocostuff) | `datasets/coco_stuff164k/images/val2017` and prepared masks in `annotations/val2017` |
| Cityscapes | [Cityscapes downloads](https://www.cityscapes-dataset.com/downloads/) | `datasets/cityscapes/{leftImg8bit,gtFine}/val/<city>` |
| PartImageNet | [Dataset authors](https://github.com/TACJu/PartImageNet) | The Seg split in `datasets/PartImageNet/images/val` and `annotations/val/val.json` |

If the original CC3M download is unavailable, use the
[official Hugging Face version](https://huggingface.co/datasets/google-research-datasets/conceptual_captions).
It provides captions and image URLs; images still need to be downloaded.

ImageNet and Cityscapes require access through their providers.
PartImageNet also requires `imagenet_class_index.json` with entries
`[synset, description]`.

Before evaluation, extract the archives and convert COCO-Stuff masks to
171-class `*_labelTrainIds.png` masks. For Cityscapes, generate
`*_gtFine_labelTrainIds.png` with the
[official scripts](https://github.com/mcordts/cityscapesScripts).
Datasets stored elsewhere can be symlinked into the paths above.

## Training

Run all commands from this checkout root. The explicit `paper` recipe uses
CLIP-B/16 projected patch features, DINOv3-B/16 value affinities, 4096
concepts, BatchTopK k=20, three epochs, and disjoint groups of 256, 512,
1024 and 2304 concepts. CoSAE supervises the first three cumulative prefixes
with weights 4/7, 2/7 and 1/7. Its loss weight is 10, margins are 0.7/0.1,
affinity threshold is 0.2, and gradients use STE.

### Extract CC3M Features

```bash
python -m scripts.training.save_activations --config-name paper \
  data.root_path=/path/to/cc3m \
  activation_extraction.saving_dump_root=/path/to/artifacts
```

Set the generated cache path once for the training commands below:

```bash
CC3M_CACHE=/path/to/cc3m/cache
```

### Train CoSAE

```bash
python -m scripts.training.train_sae --config-name paper \
  activation_extraction.cache_dir="$CC3M_CACHE" \
  hydra.run.dir=outputs/cosae_seed42
```

### Train Vanilla MSAE

```bash
python -m scripts.training.train_sae --config-name paper \
  activation_extraction.cache_dir="$CC3M_CACHE" \
  sae.use_spatial_loss=false sae_training.lambda_spatial=0 \
  hydra.run.dir=outputs/vanilla_seed42
```

The default seed is 42. For the four-seed comparison, repeat with seeds 43-45
and separate output directories. Each run saves its configuration, checkpoint
and metrics. W&B is off by default.

### Train MonoLoss

MonoLoss requires a separate aligned cache of final-layer DINO patch
embeddings, not the value affinities used by CoSAE:

```bash
python -m experiments.patch_monoloss.save_dino_patch_embeddings --help
```

After preparing that cache:

```bash
python -m experiments.patch_monoloss.train --config-name paper_monoloss \
  activation_extraction.cache_dir="$CC3M_CACHE" \
  patch_monoloss.dino_cache_root=/path/to/dino/patch/cache \
  hydra.run.dir=outputs/monoloss_seed42
```

### Train with TIPSv2

Extract CLIP-L/14 features and TIPSv2-B/14 affinities:

```bash
python -m scripts.training.extract_registered_activations \
  --config-name cc3m_clip_l14_tipsv2 \
  data.root_path=/path/to/cc3m \
  activation_extraction.artifact_root=/path/to/tips/artifacts
```

Use the cache paths recorded in the extraction manifest:

```bash
python -m scripts.training.train_sae --config-name cc3m_clip_l14_tipsv2_training \
  activation_extraction.feature_cache_dir=/path/to/clip/features \
  activation_extraction.affinity_cache_dir=/path/to/tips/affinities \
  hydra.run.dir=outputs/cosae_tips_seed42
```

For its matched Vanilla model, use the same caches and disable spatial loss
as in the Vanilla command above. Save it in a separate run directory.

## Evaluation

These commands evaluate the full dictionary. Dataset roots default to
`datasets/`. Choose the trained model once:

```bash
RUN=outputs/cosae_seed42
```

### Reconstruction R2

```bash
python -m scripts.evaluation.reconstruction_r2.evaluate \
  "$RUN" --activation-cache "$CC3M_CACHE" \
  --dataset-name cc3m --batch-size 1024
```

### Locality and Locality Consistency

```bash
python -m scripts.evaluation.locality.evaluate_locality \
  "$RUN" --dataset voc20
```

### Representation Consistency

```bash
python -m scripts.evaluation.cross_image_comparison.evaluate_cross_image_comparison \
  "$RUN" --dataset voc20
```

### ImageNet Features

C2 needs the validation cache. Classification needs both train and validation:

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
output root. Set their paths for the commands below:

```bash
TRAIN_CACHE=/path/to/imagenet/train/cache
VAL_CACHE=/path/to/imagenet/val/cache
```

### C2

With DINOv2:

```bash
python -m scripts.evaluation.c2.evaluate_c2 +evaluation=c2 \
  evaluation.sae_run_dir="$RUN" \
  evaluation.dataset.images_root=/path/to/imagenet/val \
  evaluation.clip_activations_dir="$VAL_CACHE" \
  evaluation.c2.reference_model=dinov2
```

With TIPSv2:

```bash
python -m scripts.evaluation.c2.evaluate_c2 +evaluation=c2 \
  evaluation.sae_run_dir="$RUN" \
  evaluation.dataset.images_root=/path/to/imagenet/val \
  evaluation.clip_activations_dir="$VAL_CACHE" \
  evaluation.c2.reference_model=tipsv2_b14
```

Both use AnyUp.

### Decoder Stability

Place or link the four CoSAE run directories at
`/path/to/seed-study/seed{42,43,44,45}/wprefix`:

```bash
python -m scripts.evaluation.sae_overlap.evaluate_seed_overlap \
  /path/to/seed-study wprefix
```

### Sparse-Concept Classification

Train classifiers for average, max and concatenated pooling:

```bash
python -m scripts.evaluation.classification.train_linear_probe \
  --sae-run-dir "$RUN" \
  --train-activations-dir "$TRAIN_CACHE" \
  --val-activations-dir "$VAL_CACHE" \
  --concept-mode sparse --pooling all
```

See [concept classification](scripts/evaluation/classification/CONCEPT_PROBE.md)
for caching and separate classifier jobs.

### Reconstructed-Feature Classification

Follow the [study setup](scripts/evaluation/classification/RECONSTRUCTION_PROBE.md)
to prepare the model list and caches. Then train the original-CLIP head and
the first SAE head:

```bash
python -m scripts.evaluation.classification.reconstruction_probe run \
  --study-dir outputs/reconstruction_probe --index 0

python -m scripts.evaluation.classification.reconstruction_probe run \
  --study-dir outputs/reconstruction_probe --index 1
```

Repeat for the remaining model indices listed in the prepared study.

Locality and sparse-code probes use the checkpoint's inference threshold.
R2 and reconstruction probes preserve the paper's fixed-batch BatchTopK
protocol. These are deliberately different inference protocols.

## Ablations

Keep the paper recipe and change one setting per run. For example, sparsity:

```bash
python -m scripts.training.train_sae --config-name paper \
  activation_extraction.cache_dir="$CC3M_CACHE" \
  sae.hyperparameters.k=10 \
  hydra.run.dir=outputs/cosae_k10_seed42
```

For another ablation, replace the sparsity setting with one option below
and use a new output directory. These are command arguments, not standalone
commands:

```text
# Group layout
sae.hyperparameters.fractions=[0.1,0.2,0.3,0.4]

# Supervise all prefixes
sae_training.spatial_include_last_group=true

# Equal supervised-prefix weights
sae_training.spatial_weight_decay=1.0

# Negative margin
sae_training.bce_negative_margin=0.3

# Positive margin
sae_training.bce_margin=0.6

# Shared positive/negative boundary
sae_training.bce_negative_margin=null

# Semantic loss weight
sae_training.lambda_spatial=8

# Teacher affinity threshold
sae_training.affinity_gamma=0.4

# Without STE
sae_training.spatial_representation=post_topk

# Weighted cosine loss
sae_training.spatial_target=weighted_cosine
```

Non-Matryoshka CoSAE:

```bash
python -m scripts.training.train_sae --config-name paper \
  activation_extraction.cache_dir="$CC3M_CACHE" \
  'sae.hyperparameters.fractions=[1.0]' \
  sae_training.spatial_weighting=last_group_idx \
  sae.hyperparameters.spatial_last_group_idx=0 \
  hydra.run.dir=outputs/cosae_nonmatryoshka_seed42
```

Compare changed architectures with matched Vanilla models. A `null` negative
margin uses a shared boundary; it does not remove the negative-pair loss.

## Validation

Fresh-environment imports, command help, numerical regression checks and
short CPU training checks passed. RTX 5090 smoke checks covered CLIP/DINO
and CLIP/TIPS extraction, CoSAE training, checkpoint reload, R2, locality,
representation consistency, both C2 references with AnyUp, ImageNet train/val
extraction and sparse-code classifier training with all three poolings.
Cached model weights were used. These software checks are not a full
reproduction of the paper's training runs or reported scores.

## License

Our code is released under the [MIT license](LICENSE), allowing reuse,
modification and redistribution, including commercial use, with the required
license notices retained. Adapted upstream code keeps its original terms,
listed in [Third-Party Notices](THIRD_PARTY_NOTICES.md). Model weights,
downloaded model code and datasets are subject to their own licenses.
