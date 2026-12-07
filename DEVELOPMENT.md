# Research Training

This branch retains experimental training without mixing it into the release
entry points. Start with `--config-name paper` for matched settings.

- Mask supervision: `scripts.training.save_mseg_activations` prepares aligned
  CLIP features and MSeg labels. Train with `data=mseg_relabeled`,
  `sae_training.spatial_supervision_source=semantic_labels` and an explicit
  cache directory. Use `config/data/mseg_relabeled.yaml` for dataset mappings.
- Fine-tuning: `scripts.training.finetune_sae`, with
  `finetuning.source_run_dir` and the target cache. The source checkpoint is
  read-only. Write to a new Hydra run directory.
- Sequential CC3M/MSeg: `scripts.training.train_sae_joint`, with both
  `joint_training.cache_dirs` and the configured phase order.
- Teacher targets: `sae_training.affinity_masking_method=otsu`, or `energy`
  with `sae_training.energy_fraction` explicitly set.
- Experimental objectives: `sae_training.spatial_target=hard|soft|circle_loss`.
  Circle loss requires `circle_margin` and `circle_gamma`. Jaccard similarity
  uses `spatial_similarity=jaccard` with `post_topk_ste`.
- C2R: `python -m scripts.training.train_c2r --help`. Supply a saved training
  recipe, ordinary/local mode, regularizer weight and a new output directory.
  The ordinary CoSAE training entry point does not enable C2R implicitly.
- Two-group sweeps: set fractions to `[p,1-p]` for p=0.1 through 0.9 and run
  both CoSAE and Vanilla. At p=1 use the single-group configuration documented
  in the README. Check integer group sizes in the saved trainer config.
- Linear segmentation: `scripts.evaluation.segmentation.linear_probe`.
  Install the `segmentation` extra with an MMCV build compatible with the
  selected CUDA/PyTorch environment. Inputs are visual features and semantic
  segmentation labels, not text embeddings.

Experimental outputs are not claims of reproducibility or completed results.
Keep data, checkpoints and campaign logs outside tracked source files.

## C2R

```bash
python -m scripts.training.train_c2r /path/to/reference/.hydra/config.yaml \
  --variant ordinary --weight 1 --output outputs/cosae_c2r_seed42
```

Use `local` for teacher-defined neighborhoods. The regularizer acts once on
the full sparse dictionary, in addition to the reference training objective.
Supported weights are 0.5, 1, 5 and 10. The reference cache must exist.

## Linear Segmentation

The optional stack uses MMSegmentation 1.2.2, MMEngine 0.10.7 and MMCV 2.1.0.
MMCV has no PyPI wheel for the checked Python 3.12 / PyTorch 2.9 environment.
On Linux, install the core project first, then build MMCV's CPU operators:

```bash
python -m pip install 'setuptools==80.9.0' wheel ninja
CUDA_VISIBLE_DEVICES='' MMCV_WITH_OPS=1 FORCE_CUDA=0 MAX_JOBS=4 \
  python -m pip install --no-build-isolation 'mmcv==2.1.0'
python -m pip install -e '.[segmentation]'
```

This requires a C++ compiler. The setuptools pin supplies `pkg_resources`
for MMCV's legacy build. CPU-only MMCV operators are sufficient for this
head: its GPU computation uses ordinary PyTorch layers, not MMCV CUDA
operators. This is not a general installation recipe for other MMSeg models.
The extra includes `ftfy`, required by MMSeg's imports even though our
experiment uses no text encoder.

Train a 1x1 affine head on frozen CLIP patch features or their full SAE
reconstructions. Evaluate mask IoU and Boundary IoU on COCO-Stuff validation.
The original-feature head is also evaluated unchanged on reconstructions.
Default head training uses 20 epochs, batch size 8 and Adam lr=0.001.

```bash
python -m scripts.evaluation.segmentation.linear_probe prepare \
  --study-dir outputs/segmentation --dataset-root /path/to/coco_stuff164k \
  --paper-snapshot /path/to/models.json
python -m scripts.evaluation.segmentation.linear_probe run \
  --study-dir outputs/segmentation --index 0
python -m scripts.evaluation.segmentation.linear_probe run \
  --study-dir outputs/segmentation --index 1
python -m scripts.evaluation.segmentation.linear_probe summarize \
  --study-dir outputs/segmentation
```

The snapshot uses the twelve-model format in
[reconstruction probes](scripts/evaluation/classification/RECONSTRUCTION_PROBE.md),
with a `checkpoint_sha256` value added to each model record. Masks must be
mapped to contiguous train IDs under `annotations/{train2017,val2017}` with
`_labelTrainIds.png` filenames, alongside `images/{train2017,val2017}`.
Indices 1-12 require the completed original head at index 0. Settings and
input hashes are saved in the study directory and checked before evaluation.
