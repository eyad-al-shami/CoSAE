# CoSAE

Training and evaluation code for semantic consistency in sparse autoencoders
of visual patch features. The Python package keeps the name `spatial_sae` for
checkpoint and import compatibility.

## Branches

- `main`: the paper's CoSAE, Vanilla MSAE and patch-level MonoLoss,
  core evaluations and published training ablations.
- `dev`: the same code plus mask-supervised and joint training, Otsu/energy
  affinity targets, C2R, experimental objectives and linear segmentation.

Neither branch includes steering, visualization tools, tests, or
the additional diagnostic and zero-shot studies excluded from this release.
Data, model weights, manuscript projects and generated results are not bundled.

## Installation

Use Python 3.12. For the verified dependency set, run this from the checkout
root with `uv`, then activate the environment before running the commands below:

```bash
uv sync --locked --python 3.12
source .venv/bin/activate
```

The lockfile was checked in a fresh Linux environment with PyTorch 2.9.1,
torchvision 0.24.1 and Transformers 4.57.6. For a different PyTorch build,
install PyTorch 2.9 and torchvision 0.24 for your machine, then install the
project with pip. This alternative does not use `uv.lock`:

```bash
python -m pip install -e .
```

The experiments use `dictionary-learning==0.1.0`. C2 loads DINOv2 and AnyUp
through Torch Hub. DINOv3 requires access to its Hugging Face checkpoint.
TIPSv2 loads pinned remote model code from the registry. Follow the upstream
model and dataset license/access requirements. No access tokens are included.

## Datasets

We do not host or redistribute datasets, annotations, or prepared image
archives. Obtain data from the original providers below, subject to their
access requirements. Any download helper must use only provider-published
URLs, with no third-party mirrors or replacement copies.

For public archives, use the Bash helper with a new destination directory
whose parent already exists. This downloads archives only, not prepared
datasets, and never overwrites an existing directory:

```bash
bash scripts/download_datasets.sh voc2012 /path/to/downloads/voc2012
bash scripts/download_datasets.sh coco-stuff /path/to/downloads/coco-stuff
bash scripts/download_datasets.sh partimagenet /path/to/downloads/partimagenet
```

`coco-stuff` downloads validation images and the authors' train/validation
mask archive. `coco-train-images` separately downloads the training images
needed by the dev segmentation study. COCO publishes its image archives over
HTTP; the helper uses those URLs without disabling TLS checks elsewhere.
Failed downloads remain as `.part` files and return a nonzero exit status.
There is no mirror fallback or automatic extraction. `cc3m`, `imagenet` and
`cityscapes` print official acquisition instructions and exit without downloading.

| Dataset | Official source | Required local input |
| --- | --- | --- |
| CC3M | [Google Conceptual Captions](https://github.com/google-research-datasets/conceptual-captions) | Train/validation images packaged as WebDataset tar shards |
| ImageNet-1K | [ImageNet ILSVRC 2012](https://www.image-net.org/challenges/LSVRC/2012/) | Train/validation images organized into the 1000 synset folders |
| PASCAL VOC 2012 | [Oxford VOC2012](https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/voc2012/) | `datasets/VOC2012/{JPEGImages,SegmentationClass,ImageSets}` |
| COCO-Stuff 164K | [Dataset authors](https://github.com/nightrome/cocostuff) | `datasets/coco_stuff164k/images/val2017` and prepared masks in `annotations/val2017` |
| Cityscapes | [Cityscapes downloads](https://www.cityscapes-dataset.com/downloads/) | `datasets/cityscapes/{leftImg8bit,gtFine}/val/<city>` |
| PartImageNet | [Dataset authors](https://github.com/TACJu/PartImageNet) | The Seg split in `datasets/PartImageNet/images/val` and `annotations/val/val.json` |

CC3M provides captions and source-image URLs, not a packaged image archive.
Acquire images from those original URLs and package them locally before
extraction. URL availability changes, so a new download need not reproduce
the original image count. Set `data.shards` to the actual local tar files
and `data.split` to the split being extracted. The shipped shard ranges
describe the original experiment layout, not the official download format.

ImageNet and Cityscapes access must be obtained from their providers.
PartImageNet's author-linked hosting is an official source, not a
third-party mirror. Its evaluator also requires a local
`imagenet_class_index.json` mapping indices to `[synset, description]`.

Downloading alone does not prepare every annotation format. COCO-Stuff
requires contiguous 171-class masks named `*_labelTrainIds.png`, not the
raw 182-index stuff/thing PNGs. Cityscapes requires
`*_gtFine_labelTrainIds.png`, generated with the
[official Cityscapes scripts](https://github.com/mcordts/cityscapesScripts).
Do not rename raw masks without converting their label values.
Data can live outside the checkout and be linked into these paths.

## Training

Run all commands from this checkout root. The explicit `paper` recipe uses
CLIP-B/16 projected patch features, DINOv3-B/16 value affinities, 4096
concepts, BatchTopK k=20, three epochs, and disjoint groups of 256, 512,
1024 and 2304 concepts. CoSAE supervises the first three cumulative prefixes
with weights 4/7, 2/7 and 1/7. Its loss weight is 10, margins are 0.7/0.1,
affinity threshold is 0.2, and gradients use STE.

Extract CC3M features and affinities, then use the output cache root:

```bash
python -m scripts.training.save_activations --config-name paper \
  data.root_path=/path/to/cc3m activation_extraction.saving_dump_root=/path/to/artifacts

python -m scripts.training.train_sae --config-name paper \
  activation_extraction.cache_dir=/path/to/cache seed=42 \
  hydra.run.dir=outputs/cosae_seed42

python -m scripts.training.train_sae --config-name paper \
  activation_extraction.cache_dir=/path/to/cache seed=42 \
  sae.use_spatial_loss=false sae_training.lambda_spatial=0 \
  hydra.run.dir=outputs/vanilla_seed42
```

The combined cache stores aligned `[images, patches, features]` activations
and `[images, patches, patches]` affinities, with train/validation manifests.
The trainers check dimensions and cache compatibility. Outputs include
`.hydra/config.yaml`, `checkpoints/trainer_0/{ae.pt,config.json}`, metrics and
completion status. Use separate output directories and seeds 42-45 to match
the four-seed comparison. W&B is off by default.

MonoLoss requires a separate aligned cache of final-layer DINO patch
embeddings, not the value affinities used by CoSAE:

```bash
python -m experiments.patch_monoloss.save_dino_patch_embeddings --help
python -m experiments.patch_monoloss.train --config-name paper_monoloss \
  activation_extraction.cache_dir=/path/to/clip/cache \
  patch_monoloss.dino_cache_root=/path/to/dino/patch/cache \
  hydra.run.dir=outputs/monoloss_seed42
```

For CLIP-L/14 with TIPSv2-B/14, use
`scripts.training.extract_registered_activations --config-name cc3m_clip_l14_tipsv2`.
The extraction manifest records feature and affinity locations. Train with
`--config-name cc3m_clip_l14_tipsv2_training` and set
`activation_extraction.feature_cache_dir` and `activation_extraction.affinity_cache_dir`.
The paired Vanilla model uses the same feature cache, disabling spatial loss.

## Evaluation

Use the full dictionary unless explicitly studying a prefix or shell.
Dataset roots default to `datasets/` under this checkout. Place data there
or use symlinks. No datasets are redistributed.

| Measure | Module (`python -m ... --help`) |
| --- | --- |
| R2 and explained variance | `scripts.evaluation.reconstruction_r2.evaluate` |
| IoU locality and locality consistency | `scripts.evaluation.locality.evaluate_locality` |
| Within/across-image representation consistency | `scripts.evaluation.cross_image_comparison.evaluate_cross_image_comparison` |
| C2 with DINOv2 or TIPSv2 | `scripts.evaluation.c2.evaluate_c2` |
| Matched decoder stability | `scripts.evaluation.sae_overlap.evaluate_seed_overlap` |
| Sparse-code classification | `scripts.evaluation.classification.train_linear_probe` |
| Reconstructed-feature classification | `scripts.evaluation.classification.reconstruction_probe` |

```bash
python -m scripts.evaluation.locality.evaluate_locality outputs/cosae_seed42 --dataset voc20
python -m scripts.evaluation.cross_image_comparison.evaluate_cross_image_comparison \
  outputs/cosae_seed42 --dataset voc20
python -m scripts.evaluation.reconstruction_r2.evaluate \
  outputs/cosae_seed42 --activation-cache /path/to/cc3m/cache \
  --dataset-name cc3m --batch-size 1024
python -m scripts.evaluation.c2.evaluate_c2 +evaluation=c2 \
  evaluation.sae_run_dir=outputs/cosae_seed42 \
  evaluation.dataset.images_root=/path/to/imagenet/val \
  evaluation.clip_activations_dir=/path/to/imagenet/val/cache \
  evaluation.c2.reference_model=dinov2 evaluation.c2.concept_scope=all
```

For TIPSv2 C2, change only `evaluation.c2.reference_model=tipsv2_b14`.
Both references retain AnyUp. C2 writes scores and numerical attribution
summaries, not image galleries. ImageNet cache extraction is provided by
`scripts.evaluation.c2.save_imagenet_clip_activations` with
`+evaluation=imagenet_activations` and explicit split and image-root settings.

```bash
python -m scripts.evaluation.c2.save_imagenet_clip_activations \
  +evaluation=imagenet_activations evaluation.dataset.split=train \
  evaluation.dataset.images_root=/path/to/imagenet/train \
  evaluation.output_root=/path/to/artifacts
python -m scripts.evaluation.c2.save_imagenet_clip_activations \
  +evaluation=imagenet_activations evaluation.dataset.split=val \
  evaluation.dataset.images_root=/path/to/imagenet/val \
  evaluation.output_root=/path/to/artifacts
```

The caches are written below `clip_activations/imagenet/<split>/<model>`
inside the output root. C2 uses only validation; classifiers use both splits.
C2 does not require experiment-name labels in the saved training configuration.
When present, `experiment.id` and `experiment.condition` are retained in the
result metadata; otherwise these fields are omitted. Checkpoint, training
configuration and dataset checks still apply.

Locality and sparse-code probes use the checkpoint's inference threshold.
R2 and reconstruction probes preserve the paper's fixed-batch BatchTopK
protocol. These are deliberately different inference protocols.
Classification inputs and commands are documented next to their scripts.

## Ablations

Keep `--config-name paper` and change only the requested setting:

| Factor | Hydra override |
| --- | --- |
| Sparsity | `sae.hyperparameters.k=10` |
| Group layout | `sae.hyperparameters.fractions=[0.1,0.2,0.3,0.4]` |
| All prefixes supervised | `sae_training.spatial_include_last_group=true` |
| Uniform supervised-prefix weights | `sae_training.spatial_weight_decay=1.0` |
| Negative/positive margin | `sae_training.bce_negative_margin=0.3` / `sae_training.bce_margin=0.6` |
| Shared positive/negative boundary | `sae_training.bce_negative_margin=null` |
| Semantic weight / affinity threshold | `sae_training.lambda_spatial=8` / `sae_training.affinity_gamma=0.4` |
| Without STE | `sae_training.spatial_representation=post_topk` |
| Weighted cosine | `sae_training.spatial_target=weighted_cosine` |

For non-Matryoshka training set `sae.hyperparameters.fractions=[1.0]`,
`sae_training.spatial_weighting=last_group_idx` and
`sae.hyperparameters.spatial_last_group_idx=0`. Group sizes must form the
intended dictionary. Compare each changed architecture with its matched
Vanilla model. `null` negative margin means a shared boundary, not removal
of the negative-pair loss.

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
