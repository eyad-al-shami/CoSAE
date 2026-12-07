"""IoU locality and locality consistency on annotated segmentation datasets.

Uses 90%-energy concept masks, the CFM target dilation, and the original
sliding-window inference. Writes metrics.json and selections.jsonl only.
Run as a module from the repository root with --help for arguments.
"""

from __future__ import annotations
import argparse
import json
import sys
from bisect import bisect_left
from pathlib import Path
import numpy as np
import torch
from dictionary_learning.trainers.matryoshka_batch_top_k import MatryoshkaBatchTopKSAE
from omegaconf import DictConfig, OmegaConf
from PIL import Image
from tqdm import tqdm
from transformers import AutoImageProcessor, CLIPVisionModelWithProjection

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))
from spatial_sae.attribution.native_attributer import NativeAttributer
from spatial_sae.data.coco_stuff import CocoStuff164kDataset
from spatial_sae.data.part_imagenet import PartImageNetDataset
from spatial_sae.data.segmentation_datasets import (
    IGNORE_LABEL,
    CityscapesDataset,
    Voc20Dataset,
)
from spatial_sae.evaluation.metrics import (
    LOCALITY_ENERGY_FRACTION,
    binarize_concept_activation_maps,
    compute_concept_ious,
    dilate_label_mask,
)
from spatial_sae.models.model_registry import load_model_registry

ENERGY_FRACTION = LOCALITY_ENERGY_FRACTION
CONCEPT_CHUNK = 128
SCORE_KEYS = ("iou", "precision", "recall", "f1")
WINDOW_SIZE = 448
WINDOW_STRIDE = 224
DATASETS = {
    "coco_stuff164k": {
        "builder": CocoStuff164kDataset,
        "root": PROJECT_ROOT / "datasets/coco_stuff164k",
        "num_classes": 171,
        "resize_scale": (2048, 512),
    },
    "voc20": {
        "builder": Voc20Dataset,
        "root": PROJECT_ROOT / "datasets/VOC2012",
        "num_classes": 20,
        "resize_scale": (2048, 448),
    },
    "cityscapes": {
        "builder": CityscapesDataset,
        "root": PROJECT_ROOT / "datasets/cityscapes",
        "num_classes": 19,
        "resize_scale": (2048, 1024),
    },
    "part_imagenet_object": {
        "builder": PartImageNetDataset,
        "builder_kwargs": {"split": "val", "label_level": "object"},
        "root": PROJECT_ROOT / "datasets/PartImageNet",
        "resize_scale": (2048, 448),
        "classes_from_dataset": True,
        "evaluate_all_prefixes": True,
        "different_label_control": "all_labels",
    },
    "part_imagenet_part": {
        "builder": PartImageNetDataset,
        "builder_kwargs": {"split": "val", "label_level": "part"},
        "root": PROJECT_ROOT / "datasets/PartImageNet",
        "resize_scale": (2048, 448),
        "classes_from_dataset": True,
        "evaluate_all_prefixes": True,
        "different_label_control": "same_object",
    },
}


def resolve_clip_revision(training_config: DictConfig) -> str:
    """Return the trained CLIP revision for image-based evaluation.

    Registered runs require their saved student profile and registry path.
    Model identity and any explicit revision must match that profile. Legacy
    runs without a registered cache/profile retain their existing main revision.
    The same revision must be passed to both model and image processor loaders.
    Missing or mismatched registered metadata fails rather than loading main.
    """
    encoder = training_config.image_encoder
    registered = (
        OmegaConf.select(training_config, "activation_extraction.cache_format")
        == "registered"
    )
    if not registered and "registry_key" not in encoder:
        return str(encoder.get("revision", "main"))
    student = load_model_registry(training_config.model_registry_path).validate_student(
        encoder.registry_key, training_config.data.preprocessing.image_size
    )
    if encoder.model_name != student.model_id:
        raise ValueError("Saved CLIP model differs from the registered student")
    if "revision" in encoder and encoder.revision != student.revision:
        raise ValueError("Saved CLIP revision differs from the registered student")
    return student.revision


def scaled_size(
    width: int, height: int, resize_scale: tuple[int, int]
) -> tuple[int, int]:
    """Return the ratio-preserving target size for one image.

    The short side is scaled to ``resize_scale[1]`` unless that would push
    the long side beyond ``resize_scale[0]`` (MMSegmentation's keep-ratio
    rule). The result is never smaller than ``WINDOW_SIZE`` on either side.

    Args:
        width: Source image width.
        height: Source image height.
        resize_scale: ``(max_long_side, short_side)`` of the dataset.

    Returns:
        ``(target_width, target_height)``.
    """
    max_long, short = resize_scale
    scale = min(short / min(width, height), max_long / max(width, height))
    target_width = max(round(width * scale), WINDOW_SIZE)
    target_height = max(round(height * scale), WINDOW_SIZE)
    return (target_width, target_height)


def make_transforms(resize_scale: tuple[int, int]):
    """Build the ratio-preserving image and mask transforms for one dataset.

    Args:
        resize_scale: ``(max_long_side, short_side)`` of the dataset.

    Returns:
        ``(image_transform, mask_transform)`` where the image transform
        returns a resized PIL image and the mask transform a matching
        ``[H, W]`` long tensor (nearest interpolation).
    """

    def image_transform(image: Image.Image) -> Image.Image:
        target = scaled_size(image.width, image.height, resize_scale)
        return image.resize(target, Image.BICUBIC)

    def mask_transform(mask: np.ndarray) -> torch.Tensor:
        height, width = mask.shape
        target_width, target_height = scaled_size(width, height, resize_scale)
        resized = Image.fromarray(mask).resize(
            (target_width, target_height), Image.NEAREST
        )
        return torch.from_numpy(np.array(resized)).long()

    return (image_transform, mask_transform)


def build_semantic_dataset(dataset_name: str):
    """Build one registered semantic dataset and validate its label metadata.

    Static datasets read class names from ``config/segmentation_dataset``.
    PartImageNet derives object-qualified labels from the official COCO
    annotations, so its adapter owns both the names and parent-object metadata.

    Args:
        dataset_name: Key in :data:`DATASETS`.

    Returns:
        ``(spec, dataset, class_names, label_metadata)``. Metadata is ordered
        by contiguous evaluation label and always contains ``label`` and
        ``class_name``.
    """
    spec = DATASETS[dataset_name]
    image_transform, mask_transform = make_transforms(spec["resize_scale"])
    dataset = spec["builder"](
        root=spec["root"],
        image_transform=image_transform,
        mask_transform=mask_transform,
        **spec.get("builder_kwargs", {}),
    )
    if spec.get("classes_from_dataset", False):
        class_names = list(dataset.class_names)
        label_metadata = [dict(entry) for entry in dataset.label_metadata]
    else:
        class_names = [
            line
            for line in (
                PROJECT_ROOT
                / "config/segmentation_dataset/classes"
                / f"{dataset_name}.txt"
            )
            .read_text(encoding="utf-8")
            .splitlines()
            if line
        ]
        if len(class_names) != spec["num_classes"]:
            raise ValueError("Class-name count does not match the dataset labels")
        label_metadata = [
            {"label": label, "class_name": class_name}
            for label, class_name in enumerate(class_names)
        ]
    if not class_names:
        raise ValueError(f"Dataset has no semantic classes: {dataset_name}")
    if len(label_metadata) != len(class_names):
        raise ValueError("Label metadata and class names have different lengths")
    for label, (class_name, metadata) in enumerate(
        zip(class_names, label_metadata, strict=True)
    ):
        if metadata.get("label") != label:
            raise ValueError("Dataset labels must be contiguous and ordered")
        if metadata.get("class_name") != class_name:
            raise ValueError("Dataset class names disagree with label metadata")
    return (spec, dataset, class_names, label_metadata)


def window_offsets(length: int, window: int, stride: int) -> list[int]:
    """Return sliding-window start offsets covering one dimension."""
    if length <= window:
        return [0]
    count = -(-(length - window) // stride) + 1
    return [min(index * stride, length - window) for index in range(count)]


def stitch_active_attributions(
    attributer: NativeAttributer,
    processor,
    image: Image.Image,
    device: str,
    canvas_dtype: torch.dtype = torch.float16,
) -> tuple[dict[int, torch.Tensor], torch.Tensor]:
    """Run the sliding-window attribution pass for one image.

    Every ``WINDOW_SIZE`` crop (stride ``WINDOW_STRIDE``) is attributed with
    interpolated position embeddings; the maps of every concept that is
    active in any window are stitched into full-resolution
    canvases, averaging overlaps.

    Args:
        attributer: Native attributer over the full dictionary.
        processor: CLIP image processor (used for normalization only).
        image: Resized PIL image.
        device: Torch device string.
        canvas_dtype: Storage and overlap accumulation precision. IoU keeps
            float16 for the published IoU evaluation.

    Returns:
        ``(canvases, counts)``: a dict mapping each active concept index to
        its summed canvas ``[H, W]``, and the float window-coverage
        counts ``[H, W]`` (divide a canvas by the counts to average
        overlaps). Kept as a dict so the full active set is never stacked
        into one tensor - on Cityscapes-scale images that stack does not
        fit in GPU memory.
    """
    width, height = image.size
    image_tensor = processor(
        images=image, return_tensors="pt", do_resize=False, do_center_crop=False
    )["pixel_values"].to(device)
    counts = torch.zeros((height, width), device=device)
    canvases: dict[int, torch.Tensor] = {}
    for top in window_offsets(height, WINDOW_SIZE, WINDOW_STRIDE):
        for left in window_offsets(width, WINDOW_SIZE, WINDOW_STRIDE):
            crop = image_tensor[
                :, :, top : top + WINDOW_SIZE, left : left + WINDOW_SIZE
            ]
            attribution = attributer.attribute(crop, interpolate_pos_encoding=True)
            counts[top : top + WINDOW_SIZE, left : left + WINDOW_SIZE] += 1
            maps = attribution["attribution_maps"].to(dtype=canvas_dtype)
            for position, concept in enumerate(attribution["concept_indices"].tolist()):
                if concept not in canvases:
                    canvases[concept] = torch.zeros(
                        (height, width), dtype=canvas_dtype, device=device
                    )
                canvases[concept][
                    top : top + WINDOW_SIZE, left : left + WINDOW_SIZE
                ] += maps[position]
    return (canvases, counts)


def score_mask(prediction: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
    """Score one predicted binary mask against one target binary mask.

    Args:
        prediction: Boolean predicted mask ``[H, W]``.
        target: Boolean ground-truth mask ``[H, W]``.

    Returns:
        ``iou``, ``precision``, ``recall``, and ``f1`` (0 when degenerate).
    """
    intersection = float((prediction & target).sum())
    union = float((prediction | target).sum())
    predicted = float(prediction.sum())
    actual = float(target.sum())
    precision = intersection / predicted if predicted else 0.0
    recall = intersection / actual if actual else 0.0
    return {
        "iou": intersection / union if union else 0.0,
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0,
    }


def select_best_concept(
    concept_masks: torch.Tensor, label_mask: torch.Tensor
) -> tuple[int, float]:
    """Return the concept whose binary mask has maximum IoU with the label.

    Args:
        concept_masks: Boolean concept masks ``[C, H, W]`` (``C >= 1``).
        label_mask: Boolean ground-truth mask ``[H, W]``.

    Returns:
        ``(position, iou)`` of the winning mask within ``concept_masks``.
    """
    ious = compute_concept_ious(concept_masks, label_mask)
    position = int(ious.argmax())
    return (position, float(ious[position]))


def consistency_by_label(
    concept_iou_sums: torch.Tensor, label_counts: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute fixed-concept consistency from IoU sums per label.

    Args:
        concept_iou_sums: Sum of per-image IoU scores shaped
            ``[dictionary_size, num_labels]``. Inactive concepts contribute
            zero and therefore need no explicit update.
        label_counts: Number of images containing each label, shaped
            ``[num_labels]``.

    Returns:
        ``(scores, concept_indices)`` shaped ``[num_labels]``. Labels with no
        images receive score zero and concept index zero; callers should omit
        those labels from the final average.
    """
    if concept_iou_sums.ndim != 2:
        raise ValueError("concept_iou_sums must have shape [concept, label]")
    if label_counts.ndim != 1:
        raise ValueError("label_counts must have shape [label]")
    if concept_iou_sums.shape[1] != label_counts.shape[0]:
        raise ValueError("concept_iou_sums and label_counts disagree on labels")
    if torch.any(label_counts < 0):
        raise ValueError("label_counts must be non-negative")
    mean_scores = concept_iou_sums / label_counts.clamp_min(1).unsqueeze(0)
    return mean_scores.max(dim=0)


def evaluate_image(
    attributer: NativeAttributer,
    processor,
    image: Image.Image,
    semantic_mask: torch.Tensor,
    labels: list[int],
    boundaries: dict[str, int],
    device: str,
    keep_masks: bool = False,
    consistency_iou_sums: torch.Tensor | None = None,
    evaluation_prefixes: dict[str, int] | None = None,
) -> tuple[dict[int, dict], dict[int, torch.Tensor]]:
    """Score active concept masks against image labels. Return winner records and optional masks; accumulate per-concept IoUs when requested."""
    canvases, counts = stitch_active_attributions(
        attributer, processor, image, device, canvas_dtype=torch.float16
    )
    active_concepts = sorted(canvases)
    evaluation_prefixes = evaluation_prefixes or {}
    target_masks = {
        label: dilate_label_mask(semantic_mask == label) for label in labels
    }
    score_concepts = compute_concept_ious
    score_keys = SCORE_KEYS
    best = {label: (None, 0.0) for label in labels}
    prefix_best = {
        name: {label: (None, 0.0) for label in labels} for name in evaluation_prefixes
    }
    for start in range(0, len(active_concepts), CONCEPT_CHUNK):
        chunk_ids = active_concepts[start : start + CONCEPT_CHUNK]
        chunk = torch.stack([canvases[c] for c in chunk_ids]).float() / counts
        maps = binarize_concept_activation_maps(chunk, energy_fraction=ENERGY_FRACTION)
        del chunk
        chunk_indices = torch.tensor(chunk_ids, device=device)
        prefix_chunk_sizes = {
            name: bisect_left(chunk_ids, boundary)
            for name, boundary in evaluation_prefixes.items()
        }
        for label in labels:
            scores = score_concepts(maps, target_masks[label])
            if consistency_iou_sums is not None:
                consistency_iou_sums[chunk_indices, label] += scores
            position = int(scores.argmax())
            score = float(scores[position])
            if score > best[label][1]:
                best[label] = (chunk_ids[position], score)
            for name, prefix_size in prefix_chunk_sizes.items():
                if prefix_size == 0:
                    continue
                prefix_position = int(scores[:prefix_size].argmax())
                prefix_score = float(scores[prefix_position])
                if prefix_score > prefix_best[name][label][1]:
                    prefix_best[name][label] = (
                        chunk_ids[prefix_position],
                        prefix_score,
                    )
        del maps
    records = {}
    winner_masks = {}
    scored_masks: dict[int, torch.Tensor] = {}

    def scored_record(concept: int | None, active_count: int, label: int) -> dict:
        """Build one winner record and cache its binary mask or raw map."""
        if concept is None:
            return {
                "winner": None,
                "num_active_concepts": active_count,
                **{key: 0.0 for key in score_keys},
            }
        if concept not in scored_masks:
            raw_map = canvases[concept].float() / counts
            scored_masks[concept] = binarize_concept_activation_maps(
                raw_map[None], energy_fraction=ENERGY_FRACTION
            )[0]
        winner_map = scored_masks[concept]
        winner_scores = score_mask(winner_map, target_masks[label])
        return {"winner": concept, "num_active_concepts": active_count, **winner_scores}

    for label in labels:
        winner_concept, _ = best[label]
        record = scored_record(winner_concept, len(active_concepts), label)
        if winner_concept is not None:
            record["winner_in_prefix"] = {
                name: winner_concept < boundary for name, boundary in boundaries.items()
            }
            if keep_masks:
                winner_masks[label] = scored_masks[winner_concept]
        if evaluation_prefixes:
            record["by_prefix"] = {
                name: scored_record(
                    prefix_best[name][label][0],
                    bisect_left(active_concepts, boundary),
                    label,
                )
                for name, boundary in evaluation_prefixes.items()
            }
        records[label] = record
    canvases.clear()
    torch.cuda.empty_cache()
    return (records, winner_masks)


def image_labels(semantic_mask: torch.Tensor, num_classes: int) -> list[int]:
    """Return the valid ground-truth labels present in one mask."""
    labels = torch.unique(semantic_mask)
    labels = labels[(labels != IGNORE_LABEL) & (labels >= 0) & (labels < num_classes)]
    return labels.tolist()


def locality_evaluation(
    model_dir: Path, dataset_name: str, device: str, output_dir: Path
) -> dict:
    """Evaluate IoU locality and fixed-concept consistency for a saved SAE and dataset. Write selections and return aggregate and per-label scores."""
    score_keys = SCORE_KEYS
    auxiliary_keys = score_keys[1:]
    spec, dataset, class_names, label_metadata = build_semantic_dataset(dataset_name)
    num_classes = len(class_names)
    training_config = OmegaConf.load(model_dir / ".hydra/config.yaml")
    clip_name = str(training_config.image_encoder.model_name)
    use_spatial_loss = bool(training_config.sae.use_spatial_loss)
    sae = MatryoshkaBatchTopKSAE.from_pretrained(
        model_dir / "checkpoints/trainer_0/ae.pt", device=device
    ).eval()
    group_indices = [int(index) for index in sae.group_indices]
    dictionary_size = group_indices[-1]
    evaluation_prefixes = (
        {f"idx{index}": boundary for index, boundary in enumerate(group_indices[1:])}
        if spec.get("evaluate_all_prefixes", False)
        else {}
    )
    if use_spatial_loss:
        spatial_weighting = str(
            training_config.sae_training.get("spatial_weighting", "last_group_idx")
        )
        if spatial_weighting == "last_group_idx":
            trained_idx = int(
                training_config.sae.hyperparameters.spatial_last_group_idx
            )
        else:
            trained_idx = len(group_indices) - 3
        boundaries = {f"idx{trained_idx}": group_indices[trained_idx + 1]}
    else:
        boundaries = {
            f"idx{index}": boundary for index, boundary in enumerate(group_indices[1:3])
        }
    clip_revision = resolve_clip_revision(training_config)
    clip_model = CLIPVisionModelWithProjection.from_pretrained(
        clip_name, revision=clip_revision
    ).eval()
    processor = AutoImageProcessor.from_pretrained(
        clip_name, revision=clip_revision, use_fast=False
    )
    attributer = NativeAttributer(
        clip_model=clip_model,
        sae=sae,
        high_level_size=group_indices[-1],
        device=torch.device(device),
    )
    label_sums = {
        label: {key: 0.0 for key in score_keys} for label in range(num_classes)
    }
    label_counts = {label: 0 for label in range(num_classes)}
    consistency_iou_sums = torch.zeros((dictionary_size, num_classes), device=device)
    prefix_wins = {
        label: {name: 0 for name in boundaries} for label in range(num_classes)
    }
    prefix_label_sums = {
        name: {label: {key: 0.0 for key in score_keys} for label in range(num_classes)}
        for name in evaluation_prefixes
    }
    selections_file = (output_dir / "selections.jsonl").open("x", encoding="utf-8")
    with selections_file, torch.inference_mode():
        for image_index in tqdm(range(len(dataset)), desc="Evaluating", unit="image"):
            image, semantic_mask = dataset[image_index]
            semantic_mask = semantic_mask.to(device)
            labels = image_labels(semantic_mask, num_classes)
            if not labels:
                continue
            image_name = dataset.image_names[image_index]
            records, winner_masks = evaluate_image(
                attributer,
                processor,
                image,
                semantic_mask,
                labels,
                boundaries,
                device,
                keep_masks=False,
                consistency_iou_sums=consistency_iou_sums,
                evaluation_prefixes=evaluation_prefixes,
            )
            for label, record in records.items():
                label_counts[label] += 1
                for key in score_keys:
                    label_sums[label][key] += record[key]
                if record["winner"] is not None:
                    for name, inside in record["winner_in_prefix"].items():
                        if inside:
                            prefix_wins[label][name] += 1
                for name, prefix_record in record.get("by_prefix", {}).items():
                    for key in score_keys:
                        prefix_label_sums[name][label][key] += prefix_record[key]
            selections_file.write(
                json.dumps(
                    {
                        "image": image_name,
                        "labels": {str(l): r for l, r in records.items()},
                    }
                )
                + "\n"
            )
    count_tensor = torch.tensor(
        [label_counts[label] for label in range(num_classes)], device=device
    )
    consistency_scores, consistent_concepts = consistency_by_label(
        consistency_iou_sums, count_tensor
    )
    consistency_scores = consistency_scores.cpu()
    consistent_concepts = consistent_concepts.cpu()
    per_label = []
    for label, class_name in enumerate(class_names):
        if label_counts[label] == 0:
            continue
        entry = {
            "label": label,
            "class_name": class_name,
            **{
                key: value
                for key, value in label_metadata[label].items()
                if key not in {"label", "class_name"}
            },
            "num_images": label_counts[label],
            "locality": label_sums[label]["iou"] / label_counts[label],
            "consistency": float(consistency_scores[label]),
            "consistent_concept_index": int(consistent_concepts[label]),
        }
        for key in auxiliary_keys:
            entry[key] = label_sums[label][key] / label_counts[label]
        entry["prefix_win_share"] = {
            name: prefix_wins[label][name] / label_counts[label] for name in boundaries
        }
        per_label.append(entry)
    prefix_results = []
    for name, boundary in evaluation_prefixes.items():
        prefix_consistency, prefix_concepts = consistency_by_label(
            consistency_iou_sums[:boundary], count_tensor
        )
        prefix_consistency = prefix_consistency.cpu()
        prefix_concepts = prefix_concepts.cpu()
        prefix_per_label = []
        for label, class_name in enumerate(class_names):
            if label_counts[label] == 0:
                continue
            entry = {
                "label": label,
                "class_name": class_name,
                **{
                    key: value
                    for key, value in label_metadata[label].items()
                    if key not in {"label", "class_name"}
                },
                "num_images": label_counts[label],
                "locality": prefix_label_sums[name][label]["iou"] / label_counts[label],
                "consistency": float(prefix_consistency[label]),
                "consistent_concept_index": int(prefix_concepts[label]),
            }
            for key in auxiliary_keys:
                entry[key] = prefix_label_sums[name][label][key] / label_counts[label]
            prefix_per_label.append(entry)
        prefix_results.append(
            {
                "name": name,
                "num_concepts": boundary,
                "locality": sum((entry["locality"] for entry in prefix_per_label))
                / len(prefix_per_label),
                "consistency": sum((entry["consistency"] for entry in prefix_per_label))
                / len(prefix_per_label),
                **{
                    f"mean_{key}": sum((entry[key] for entry in prefix_per_label))
                    / len(prefix_per_label)
                    for key in auxiliary_keys
                },
                "per_label": prefix_per_label,
            }
        )
    results = {
        "metric": "locality",
        "dataset": dataset_name,
        "locality": sum((entry["locality"] for entry in per_label)) / len(per_label),
        "consistency": sum((entry["consistency"] for entry in per_label))
        / len(per_label),
        **{
            f"mean_{key}": sum((entry[key] for entry in per_label)) / len(per_label)
            for key in auxiliary_keys
        },
        "mean_prefix_win_share": {
            name: sum((entry["prefix_win_share"][name] for entry in per_label))
            / len(per_label)
            for name in boundaries
        },
        "window_size": WINDOW_SIZE,
        "window_stride": WINDOW_STRIDE,
        "resize_scale": list(spec["resize_scale"]),
        "num_evaluated_labels": len(per_label),
        "use_spatial_loss": use_spatial_loss,
        "prefix_boundaries": boundaries,
        "model_dir": str(model_dir),
        "per_label": per_label,
    }
    results["energy_fraction"] = ENERGY_FRACTION
    if prefix_results:
        results["prefixes"] = prefix_results
    if spec.get("classes_from_dataset", False):
        results.update(
            {
                "split": spec["builder_kwargs"]["split"],
                "label_level": spec["builder_kwargs"]["label_level"],
                "label_metadata": label_metadata,
            }
        )
    return results


def main() -> None:
    """Parse arguments, run the evaluation, and save the result artifacts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    model_dir = args.model_dir.resolve()
    metric_dir = "locality"
    output_dir = model_dir / "evaluation" / metric_dir / args.dataset
    if (output_dir / "metrics.json").exists():
        raise FileExistsError(f"Results already exist: {output_dir / 'metrics.json'}")
    output_dir.mkdir(parents=True, exist_ok=True)
    results = locality_evaluation(
        model_dir=model_dir,
        dataset_name=args.dataset,
        device=args.device,
        output_dir=output_dir,
    )
    with (output_dir / "metrics.json").open("x", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)
    print(
        f"{'iou'.upper()} Locality = {results['locality']:.4f}, Consistency = {results['consistency']:.4f} -> {output_dir / 'metrics.json'}"
    )


if __name__ == "__main__":
    main()
