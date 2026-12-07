"""Compute FaCT's C2 score for cumulative Matryoshka SAE groups.

Run from the repository root with::

    uv run --no-sync python scripts/evaluation/c2/evaluate_c2.py \
        +evaluation=c2 \
        evaluation.clip_activations_dir=/path/to/imagenet/clip/activations \
        evaluation.sae_run_dir=/path/to/sae/training/run \
        evaluation.c2.concept_scope=regularized

The regularized group index is always read from a spatial model's saved
training metadata. Standalone plain models support only ``all``.
"""

from collections import defaultdict
import json
import logging
import shutil
from pathlib import Path

import hydra
import numpy as np
import torch
from dictionary_learning.trainers.matryoshka_batch_top_k import (
    MatryoshkaBatchTopKSAE,
)
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from torchvision.transforms.functional import resize
from tqdm import tqdm
from transformers import AutoModel

from spatial_sae.evaluation.c2 import (
    attribution_weighted_encoding,
    compute_c2_score,
    select_top_activating_images,
)
from spatial_sae.evaluation.c2.pipeline import (
    ImageNetDinoCollator,
    ImageNetRgbCollator,
    attribution_pixel_counts,
    c2_reference_root,
    c2_scope_dir,
    collect_group_presence,
    flush_raw_rows,
    get_dense_semantic_features,
    get_dense_tips_features,
    make_raw_rows,
    require_concept_scope,
    resolve_concept_range,
    standalone_regularized_group_idx,
)
from spatial_sae.evaluation.storage import open_memmap
from spatial_sae.models.model_registry import load_model_registry
from spatial_sae.utils.utils import set_seed


logger = logging.getLogger(__name__)


def validate_clip_contract(
    manifest: dict,
    training_config: dict,
    trainer_config: dict,
) -> None:
    """Reject incompatible ImageNet caches before C2 inference.

    Args:
        manifest: Legacy C2 CLIP cache metadata from ``manifest.json``.
        training_config: Resolved saved ``.hydra/config.yaml``. Registered
            runs must identify their registry and student profile. Legacy
            B/16 runs predate registry keys and use ``clip_b16_224``.
        trainer_config: Saved ``trainer_0/config.json`` containing the trained
            model name, feature space, and activation dimension.

    Raises:
        ValueError: Model, representation, dimension, or geometry disagrees.
        KeyError: Required saved metadata is absent.

    The caller also checks the actual memmap and checkpoint against these
    dimensions; this function neither loads weights nor changes the cache.
    """
    encoder_config = training_config["image_encoder"]
    if "registry_key" in encoder_config:
        registry = load_model_registry(training_config["model_registry_path"])
        student = registry.validate_student(
            encoder_config["registry_key"],
            training_config["data"]["preprocessing"]["image_size"],
        )
    else:
        if encoder_config["model_name"] != "openai/clip-vit-base-patch16":
            raise ValueError("Non-legacy CLIP training requires a saved registry_key")
        student = load_model_registry().validate_student("clip_b16_224")

    if encoder_config["model_name"] != student.model_id:
        raise ValueError("Saved training CLIP model differs from its registry profile")
    if student.adapter != "clip_post_projection":
        raise ValueError("C2 requires a post-projection CLIP registry profile")

    trainer = trainer_config["trainer"]
    for field, expected in {
        "lm_name": student.model_id,
        "submodule_name": student.feature_space,
        "activation_dim": student.feature_dim,
    }.items():
        if trainer[field] != expected:
            raise ValueError(f"Saved trainer {field} differs from the CLIP profile")

    num_patches = student.grid_size[0] * student.grid_size[1]
    for field, expected in {
        "dataset": "imagenet",
        "split": "val",
        "model_name": student.model_id,
        "feature_space": student.feature_space,
        "feature_dim": student.feature_dim,
        "patch_size": student.patch_size,
        "grid_size": list(student.grid_size),
        "num_patches": num_patches,
        "features_shape": [manifest["num_images"], num_patches, student.feature_dim],
    }.items():
        if manifest[field] != expected:
            raise ValueError(
                f"Cached CLIP {field} differs from the saved training contract"
            )
    if manifest["l2_normalized"] is not False:
        raise ValueError("C2 CLIP features must not be L2-normalized")
    if "revision" in manifest and manifest["revision"] != student.revision:
        raise ValueError("Cached CLIP revision differs from the saved training profile")

    preprocessing = manifest["preprocessing"]
    for field, expected in {
        "resize_shortest_edge": student.input_size,
        "crop_size": [student.input_size, student.input_size],
        "interpolation": "bicubic",
    }.items():
        if preprocessing[field] != expected:
            raise ValueError(
                f"Cached CLIP preprocessing {field} differs from C2 geometry"
            )


def select_scored_concepts(
    all_presence: torch.Tensor,
    cfg: DictConfig,
) -> tuple[dict[int, list[int]], list[int], list[dict[str, object]]]:
    """Select C2 concepts and rank their strongest ImageNet examples.

    Args:
        all_presence: Image-level concept presence values shaped
            ``[num_images, num_concepts]``.
        cfg: C2 evaluation configuration.

    Returns:
        Image-to-concept selections, scored concept indices, and the strongest
        configured images for every scored concept.
    """
    image_to_concepts = select_top_activating_images(
        all_presence=all_presence,
        quantile=float(cfg.evaluation.c2.quantile_per_concept),
        base_image_count=int(cfg.evaluation.c2.base_image_count),
        minimum_image_count=int(cfg.evaluation.c2.extraction_min_image_count),
    )
    concept_to_images: dict[int, list[int]] = defaultdict(list)
    for image_index, concept_indices in image_to_concepts.items():
        for concept_index in concept_indices:
            concept_to_images[concept_index].append(image_index)

    minimum_count = int(cfg.evaluation.c2.scoring_min_image_count)
    top_count = int(cfg.evaluation.c2.top_images_per_concept)
    if top_count > minimum_count:
        raise ValueError("top_images_per_concept cannot exceed scoring_min_image_count")

    scored_concepts = sorted(
        concept_index
        for concept_index, image_indices in concept_to_images.items()
        if len(image_indices) >= minimum_count
    )
    top_images = []
    for concept_index in scored_concepts:
        ranked_images = sorted(
            concept_to_images[concept_index],
            key=lambda image_index: (
                -float(all_presence[image_index, concept_index]),
                image_index,
            ),
        )[:top_count]
        top_images.append(
            {
                "concept_index": concept_index,
                "image_indices": ranked_images,
            }
        )
    return image_to_concepts, scored_concepts, top_images


@hydra.main(
    version_base=None,
    config_path="../../../config",
    config_name="config",
)
def main(cfg: DictConfig) -> None:
    """Evaluate cumulative SAE groups with the full FaCT C2 procedure.

    Args:
        cfg: Hydra configuration composed with ``evaluation=c2`` and explicit
            cached CLIP activation and SAE training-run paths.
            Saved training labels ``experiment.id`` and ``experiment.condition``
            are copied into result metadata only when present.
    """
    logging.basicConfig(
        level=getattr(logging, cfg.logging.log_level.upper()),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    run_config = OmegaConf.to_container(
        cfg,
        resolve=True,
        throw_on_missing=True,
    )

    dataset_config = cfg.evaluation.dataset
    if dataset_config.name != "imagenet" or dataset_config.split != "val":
        raise ValueError("C2 evaluation currently requires ImageNet validation")

    clip_activations_dir = Path(cfg.evaluation.clip_activations_dir)
    if cfg.evaluation.sae_run_dir is None:
        raise ValueError("evaluation.sae_run_dir is required")
    concept_scope = require_concept_scope(cfg.evaluation.c2.concept_scope)
    sae_run_dir = Path(cfg.evaluation.sae_run_dir)
    reference_model = str(cfg.evaluation.c2.reference_model)
    reference_root = c2_reference_root(
        sae_run_dir / "evaluation" / "c2",
        reference_model,
    )
    clip_manifest_path = clip_activations_dir / "manifest.json"
    samples_path = clip_activations_dir / "samples.json"
    checkpoint_path = sae_run_dir / "checkpoints" / "trainer_0" / "ae.pt"
    trainer_config_path = sae_run_dir / "checkpoints" / "trainer_0" / "config.json"
    training_config_path = sae_run_dir / ".hydra" / "config.yaml"
    for required_path in (
        clip_manifest_path,
        samples_path,
        checkpoint_path,
        trainer_config_path,
        training_config_path,
    ):
        if not required_path.is_file():
            raise FileNotFoundError(f"Required C2 input not found: {required_path}")

    with clip_manifest_path.open("r", encoding="utf-8") as manifest_file:
        clip_manifest = json.load(manifest_file)
    with samples_path.open("r", encoding="utf-8") as samples_file:
        saved_samples = json.load(samples_file)
    with trainer_config_path.open("r", encoding="utf-8") as config_file:
        trainer_config = json.load(config_file)
    training_config = OmegaConf.to_container(
        OmegaConf.load(training_config_path),
        resolve=True,
    )
    if clip_manifest["model_name"] != cfg.image_encoder.model_name:
        raise ValueError("Cached CLIP model does not match image_encoder.model_name")
    validate_clip_contract(clip_manifest, training_config, trainer_config)

    images_root = Path(dataset_config.images_root).resolve()
    if Path(clip_manifest["images_root"]).resolve() != images_root:
        raise ValueError("Configured ImageNet root differs from the CLIP manifest")
    dataset = ImageFolder(images_root)
    if len(dataset) != clip_manifest["num_images"]:
        raise ValueError("ImageNet size differs from the CLIP manifest")
    if len(saved_samples) != len(dataset):
        raise ValueError("Saved ImageNet samples do not match the dataset size")

    for row, ((path, label), saved_sample) in enumerate(
        zip(dataset.samples, saved_samples, strict=True)
    ):
        relative_path = str(Path(path).resolve().relative_to(images_root))
        if saved_sample != {
            "row": row,
            "relative_path": relative_path,
            "label": int(label),
        }:
            raise ValueError(f"ImageNet sample order differs at row {row}")

    clip_features = open_memmap(
        clip_activations_dir / clip_manifest["files"]["clip_features"]
    )
    if tuple(clip_features.shape) != tuple(clip_manifest["features_shape"]):
        raise ValueError("CLIP memmap shape differs from its manifest")
    if clip_features.dtype != np.dtype(clip_manifest["features_dtype"]):
        raise ValueError("CLIP memmap dtype differs from its manifest")

    sae = MatryoshkaBatchTopKSAE.from_pretrained(
        checkpoint_path,
        device=str(cfg.device),
    )
    sae.eval()
    if clip_features.shape[-1] != sae.activation_dim:
        raise ValueError("Cached CLIP dimension does not match the SAE")
    if float(sae.threshold.item()) < 0:
        raise ValueError("The SAE checkpoint does not contain a learned threshold")

    training_last_group_idx = int(
        training_config["sae"]["hyperparameters"]["spatial_last_group_idx"]
    )
    trainer_group_idx = int(trainer_config["trainer"]["spatial_last_group_idx"])
    use_spatial_loss = bool(training_config["sae"]["use_spatial_loss"])
    if use_spatial_loss and training_last_group_idx != trainer_group_idx:
        raise ValueError(
            "Training and trainer configurations use different group indices"
        )
    spatial_weighting = str(
        training_config["sae_training"].get("spatial_weighting", "last_group_idx")
    )
    if use_spatial_loss and spatial_weighting != "last_group_idx":
        # The weighted modes regularize every group except the last; results
        # are stored under that regularized span's index.
        training_last_group_idx = int(sae.active_groups) - 2
    regularized_last_group_idx = standalone_regularized_group_idx(
        use_spatial_loss=use_spatial_loss,
        concept_scope=concept_scope,
        saved_group_idx=training_last_group_idx,
    )
    group_start, group_end, evaluated_last_group_idx = resolve_concept_range(
        sae=sae,
        concept_scope=concept_scope,
        regularized_last_group_idx=regularized_last_group_idx,
    )
    group_size = group_end - group_start
    c2_output_dir = c2_scope_dir(
        c2_root=reference_root,
        concept_scope=concept_scope,
        use_spatial_loss=use_spatial_loss,
        regularized_last_group_idx=regularized_last_group_idx,
    )
    if c2_output_dir.exists():
        raise FileExistsError(f"C2 output already exists: {c2_output_dir}")
    logger.info(
        "Evaluating concept_scope=%s through group %d with range [%d:%d]",
        concept_scope,
        evaluated_last_group_idx,
        group_start,
        group_end,
    )

    all_presence = collect_group_presence(
        clip_features=clip_features,
        sae=sae,
        group_start=group_start,
        group_end=group_end,
        batch_size=int(cfg.evaluation.sae_batch_size),
        device=str(cfg.device),
    )
    image_to_concepts, scored_concepts, top_images = select_scored_concepts(
        all_presence,
        cfg,
    )
    selected_concepts = set(scored_concepts)
    logger.info(
        "Selected activating images for %d of %d concepts",
        len(selected_concepts),
        group_size,
    )

    logger.info("Loading C2 reference: %s", reference_model)
    if reference_model == "dinov2":
        semantic_model = (
            torch.hub.load(
                cfg.evaluation.c2.semantic_model_repository,
                cfg.evaluation.c2.semantic_model,
            )
            .to(cfg.device)
            .eval()
        )
        semantic_collator = ImageNetDinoCollator
        extract_semantic_features = get_dense_semantic_features
        reference_metadata = {
            "name": reference_model,
            "repository": str(cfg.evaluation.c2.semantic_model_repository),
            "model_id": str(cfg.evaluation.c2.semantic_model),
            "feature_source": "forward_features.x_norm_patchtokens",
            "input_normalization": "imagenet_mean_std",
        }
    else:
        reference_spec = load_model_registry().teachers[reference_model]
        semantic_model = (
            AutoModel.from_pretrained(
                reference_spec.model_id,
                revision=reference_spec.revision,
                trust_remote_code=reference_spec.trust_remote_code,
            )
            .to(cfg.device)
            .eval()
        )
        semantic_collator = ImageNetRgbCollator
        extract_semantic_features = get_dense_tips_features
        reference_metadata = {
            "name": reference_model,
            "model_id": reference_spec.model_id,
            "revision": reference_spec.revision,
            "feature_source": "encode_image.patch_tokens",
            "input_normalization": "float_rgb_in_0_1_without_normalization",
        }
    semantic_model.requires_grad_(False)
    logger.info("Loading upsampler: %s", cfg.evaluation.c2.upsampler)
    upsampler = torch.hub.load(
        cfg.evaluation.c2.upsampler_repository,
        cfg.evaluation.c2.upsampler,
    ).to(cfg.device)
    upsampler.eval()
    upsampler.requires_grad_(False)
    reference_metadata["upsampler"] = {
        "repository": str(cfg.evaluation.c2.upsampler_repository),
        "model": str(cfg.evaluation.c2.upsampler),
        "input_normalization": "imagenet_mean_std",
    }
    set_seed(int(cfg.evaluation.c2.random_seed))

    preprocessing = clip_manifest["preprocessing"]
    crop_size = tuple(int(value) for value in preprocessing["crop_size"])
    dataloader = DataLoader(
        dataset,
        batch_size=int(cfg.evaluation.dino_batch_size),
        shuffle=False,
        num_workers=int(cfg.evaluation.num_workers),
        collate_fn=semantic_collator(
            resize_size=int(preprocessing["resize_shortest_edge"]),
            crop_size=crop_size,
        ),
    )

    raw_output_dir = c2_output_dir / "raw_encodings"
    raw_output_dir.mkdir(parents=True)

    top_image_output = []
    for concept in top_images:
        local_concept_index = int(concept["concept_index"])
        global_concept_index = group_start + local_concept_index
        image_records = []
        for rank, image_index in enumerate(concept["image_indices"], start=1):
            image_records.append(
                {
                    "rank": rank,
                    "image_index": image_index,
                    "relative_path": saved_samples[image_index]["relative_path"],
                    "imagenet_label": saved_samples[image_index]["label"],
                    "presence": float(all_presence[image_index, local_concept_index]),
                }
            )
        top_image_output.append(
            {
                "concept_index": global_concept_index,
                "images": image_records,
            }
        )

    grid_height, grid_width = clip_manifest["grid_size"]
    num_patches = int(clip_manifest["num_patches"])
    activation_dim = int(clip_manifest["feature_dim"])

    buffered_rows: list[np.ndarray] = []
    raw_paths = []
    part_index = 0
    row = 0
    for batch_index, (images, labels) in tqdm(
        enumerate(dataloader),
        total=len(dataloader),
        desc="Collecting C2 semantic encodings",
        unit="batch",
    ):
        batch_size = len(images)
        end_row = row + batch_size
        expected_labels = torch.tensor(
            [target for _, target in dataset.samples[row:end_row]],
            dtype=torch.long,
        )
        if not torch.equal(labels, expected_labels):
            raise ValueError("ImageNet dataloader order changed during C2 evaluation")

        images = images.to(cfg.device)
        semantic_features = extract_semantic_features(
            semantic_model,
            upsampler,
            images,
        )
        image_indices = torch.arange(row, end_row, dtype=torch.int64)

        concepts_to_explain = [
            image_to_concepts[global_image_index]
            for global_image_index in range(row, end_row)
        ]
        maximum_concepts_per_image = max(
            (len(concepts) for concepts in concepts_to_explain),
            default=0,
        )

        if maximum_concepts_per_image > 0:
            clip_batch = torch.from_numpy(
                np.array(clip_features[row:end_row], copy=True)
            ).to(device=cfg.device, dtype=sae.W_enc.dtype)
            with torch.inference_mode():
                encoded = sae.encode(
                    clip_batch.reshape(-1, activation_dim),
                    use_threshold=True,
                ).reshape(batch_size, num_patches, sae.dict_size)
            group_activations = encoded[:, :, group_start:group_end]

            for rank_index in range(maximum_concepts_per_image):
                local_image_indices = [
                    local_image_index
                    for local_image_index, concepts in enumerate(concepts_to_explain)
                    if len(concepts) > rank_index
                ]
                local_concept_indices = [
                    concepts[rank_index]
                    for concepts in concepts_to_explain
                    if len(concepts) > rank_index
                ]
                global_image_indices = [
                    row + local_image_index for local_image_index in local_image_indices
                ]

                image_index_tensor = torch.tensor(
                    local_image_indices,
                    device=cfg.device,
                    dtype=torch.long,
                )
                concept_index_tensor = torch.tensor(
                    local_concept_indices,
                    device=cfg.device,
                    dtype=torch.long,
                )
                patch_attribution = group_activations[
                    image_index_tensor,
                    :,
                    concept_index_tensor,
                ]
                attribution = resize(
                    patch_attribution.reshape(
                        -1,
                        1,
                        grid_height,
                        grid_width,
                    ).float(),
                    images.shape[-2:],
                ).clip(min=0)
                encodings = attribution_weighted_encoding(
                    attribution,
                    semantic_features[image_index_tensor],
                )
                global_index_tensor = torch.tensor(
                    global_image_indices,
                    dtype=torch.long,
                )
                local_concept_tensor = torch.tensor(
                    local_concept_indices,
                    dtype=torch.long,
                )
                local_image_tensor = torch.tensor(
                    local_image_indices,
                    dtype=torch.long,
                )
                presences = all_presence[
                    global_index_tensor,
                    local_concept_tensor,
                ]
                buffered_rows.append(
                    make_raw_rows(
                        concept_ids=local_concept_tensor + group_start,
                        presences=presences,
                        image_indices=global_index_tensor,
                        labels=labels[local_image_tensor],
                        attribution_pixels=attribution_pixel_counts(attribution).cpu(),
                        encodings=encodings.cpu(),
                    )
                )

        mean_encodings = semantic_features.mean(dim=(-2, -1)).cpu()
        buffered_rows.append(
            make_raw_rows(
                concept_ids=torch.full((batch_size,), -1, dtype=torch.long),
                presences=torch.zeros(batch_size),
                image_indices=image_indices,
                labels=labels,
                attribution_pixels=torch.zeros(batch_size, dtype=torch.long),
                encodings=mean_encodings,
            )
        )

        random_attribution = torch.stack(
            [
                torch.rand(crop_size).clip(torch.rand(1).item(), None)
                for _ in range(batch_size)
            ]
        )[:, None].to(cfg.device)
        random_encodings = attribution_weighted_encoding(
            random_attribution,
            semantic_features,
        ).cpu()
        buffered_rows.append(
            make_raw_rows(
                concept_ids=torch.full((batch_size,), -2, dtype=torch.long),
                presences=random_attribution.sum(dim=(-2, -1)).squeeze(1).cpu(),
                image_indices=image_indices,
                labels=labels,
                attribution_pixels=torch.full((batch_size,), -1, dtype=torch.long),
                encodings=random_encodings,
            )
        )

        if (batch_index + 1) % int(cfg.evaluation.raw_chunk_batches) == 0:
            raw_paths.append(flush_raw_rows(buffered_rows, raw_output_dir, part_index))
            part_index += 1
        row = end_row

    if row != len(dataset):
        raise ValueError(f"Processed {row} images, expected {len(dataset)}")
    if buffered_rows:
        raw_paths.append(flush_raw_rows(buffered_rows, raw_output_dir, part_index))

    logger.info("Loading %d raw-encoding chunks", len(raw_paths))
    raw_encodings = np.vstack([np.load(path, allow_pickle=False) for path in raw_paths])
    raw_encodings = raw_encodings[np.argsort(raw_encodings[:, 0])]
    results = compute_c2_score(
        raw_encodings=raw_encodings,
        num_images=len(dataset),
        minimum_image_count=int(cfg.evaluation.c2.scoring_min_image_count),
    )
    concept_results = results.pop("concepts")
    results.update(
        {
            "dataset": dataset_config.name,
            "semantic_reference": reference_metadata,
            "split": dataset_config.split,
            "num_images": len(dataset),
            "lambda_spatial": trainer_config["trainer"]["lambda_spatial"],
            "spatial_target": trainer_config["trainer"]["spatial_target"],
            "bce_margin": trainer_config["trainer"]["bce_margin"],
            "clip_activations_dir": str(clip_activations_dir.resolve()),
            "sae_run_dir": str(sae_run_dir.resolve()),
            "checkpoint": str(checkpoint_path.resolve()),
            "use_spatial_loss": use_spatial_loss,
            "concept_scope": concept_scope,
            "training_last_group_idx": training_last_group_idx,
            "regularized_last_group_idx": regularized_last_group_idx,
            "evaluated_last_group_idx": evaluated_last_group_idx,
            "last_group_idx": evaluated_last_group_idx,
            "group_start": group_start,
            "group_end": group_end,
            "group_size": group_size,
            "num_selected_concepts": len(selected_concepts),
            "num_unselected_concepts": group_size - len(selected_concepts),
            "raw_encoding_files": [
                str(path.relative_to(c2_output_dir)) for path in raw_paths
            ],
        }
    )
    experiment_config = training_config.get("experiment", {})
    if "id" in experiment_config:
        results["experiment_id"] = experiment_config["id"]
    if "condition" in experiment_config:
        results["condition"] = experiment_config["condition"]
    results_path = c2_output_dir / "metrics.json"
    with results_path.open("x", encoding="utf-8") as results_file:
        json.dump(results, results_file, indent=2)
    with (c2_output_dir / "concepts.json").open(
        "x",
        encoding="utf-8",
    ) as concepts_file:
        json.dump(concept_results, concepts_file, indent=2)
    with (c2_output_dir / "top_images.json").open(
        "x",
        encoding="utf-8",
    ) as top_images_file:
        json.dump(top_image_output, top_images_file, indent=2)
    with (c2_output_dir / "provenance.json").open(
        "x",
        encoding="utf-8",
    ) as provenance_file:
        json.dump(
            {
                "training_config": training_config,
                "semantic_reference": reference_metadata,
                "trainer_config": trainer_config,
                "evaluation_config": run_config,
                "clip_manifest": clip_manifest,
                "concept_scope": concept_scope,
                "regularized_last_group_idx": regularized_last_group_idx,
                "evaluated_concept_range": {
                    "start": group_start,
                    "end": group_end,
                },
                "attribution": {
                    "method": "native_sae_patch_activation",
                    "upsampling": "bilinear",
                    "last_group_idx": evaluated_last_group_idx,
                },
            },
            provenance_file,
            indent=2,
        )

    logger.info("C2 score: %.6f", results["c2_score"])
    logger.info("Saved C2 results to %s", results_path)

    # The raw-encoding chunks are only needed for the scoring above; keeping
    # them costs ~1.1 GB per run and has filled the volume before.
    shutil.rmtree(raw_output_dir)
    logger.info("Removed raw-encoding chunks: %s", raw_output_dir)


if __name__ == "__main__":
    main()
