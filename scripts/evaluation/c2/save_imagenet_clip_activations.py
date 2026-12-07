"""Save CLIP patch activations for an ImageNet training or validation split.

Run from the repository root with::

    python -m scripts.evaluation.c2.save_imagenet_clip_activations \
        +evaluation=imagenet_activations evaluation.dataset.split=train \
        evaluation.dataset.images_root=/path/to/imagenet/train

Use ``evaluation.dataset.split=val`` with the validation image root for C2.
Images must be organized into all 1000 synset folders. Each split produces
its own feature memmap, sample-order file and manifest under ``output_root``.
"""

import json
import logging
from pathlib import Path

import hydra
import numpy as np
import torch
from omegaconf import DictConfig
from torch import Tensor
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from torchvision.transforms import v2
from transformers import CLIPImageProcessor
from tqdm import tqdm

from spatial_sae.evaluation.storage import create_memmap
from spatial_sae.models import ImageEncoder
from spatial_sae.utils.utils import safe_path_name, set_seed


logger = logging.getLogger(__name__)


class ImageNetClipCollator:
    """Apply the configured CLIP geometry and normalization to ImageNet images.

    Args:
        processor: Hugging Face CLIP image processor that defines resize, crop,
            normalization mean, and normalization standard deviation.
    """

    def __init__(self, processor: CLIPImageProcessor) -> None:
        resize_size = int(processor.size["shortest_edge"])
        crop_size = (
            int(processor.crop_size["height"]),
            int(processor.crop_size["width"]),
        )
        self.transform = v2.Compose(
            [
                v2.Resize(
                    resize_size,
                    interpolation=v2.InterpolationMode.BICUBIC,
                    antialias=True,
                ),
                v2.CenterCrop(crop_size),
                v2.ToImage(),
                v2.ToDtype(torch.float32, scale=True),
                v2.Normalize(
                    mean=processor.image_mean,
                    std=processor.image_std,
                ),
            ]
        )

    def __call__(self, batch: list[tuple[object, int]]) -> tuple[Tensor, Tensor]:
        """Transform and stack one ImageFolder batch.

        Args:
            batch: ``(PIL image, class index)`` samples from ``ImageFolder``.

        Returns:
            Normalized CLIP inputs and ImageNet class indices.
        """
        images, labels = zip(*batch, strict=True)
        return (
            torch.stack([self.transform(image) for image in images]),
            torch.tensor(labels, dtype=torch.long),
        )


@hydra.main(
    version_base=None,
    config_path="../../../config",
    config_name="config",
)
def main(cfg: DictConfig) -> None:
    """Extract the ImageNet CLIP cache used by C2 and linear classifiers.

    Args:
        cfg: Hydra configuration composed with ``evaluation=imagenet_activations``
            or ``evaluation=c2``, with an explicit split and image root. Optional
            ``image_encoder.revision`` pins the model and processor to the
            training revision; omission preserves the existing ``main`` default.
    """
    logging.basicConfig(
        level=getattr(logging, cfg.logging.log_level.upper()),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    set_seed(int(cfg.seed))

    dataset_config = cfg.evaluation.dataset
    if dataset_config.name != "imagenet" or dataset_config.split not in {"train", "val"}:
        raise ValueError("Activation extraction requires ImageNet train or val")

    images_root = Path(dataset_config.images_root)
    if not images_root.is_dir():
        raise FileNotFoundError(
            f"ImageNet {dataset_config.split} directory not found: {images_root}"
        )

    dataset = ImageFolder(images_root)
    if len(dataset.classes) != 1_000:
        raise ValueError(
            f"Expected 1000 ImageNet classes, found {len(dataset.classes)}"
        )

    logger.info("Loading CLIP image encoder: %s", cfg.image_encoder.model_name)
    encoder = ImageEncoder(
        model_name=cfg.image_encoder.model_name,
        revision=cfg.image_encoder.get("revision", "main"),
    )
    encoder.model.eval()

    dataloader = DataLoader(
        dataset,
        batch_size=int(cfg.evaluation.clip_batch_size),
        shuffle=False,
        num_workers=int(cfg.evaluation.num_workers),
        collate_fn=ImageNetClipCollator(encoder.processor),
    )

    model_name = safe_path_name(cfg.image_encoder.model_name)
    output_dir = (
        Path(cfg.evaluation.output_root)
        / "clip_activations"
        / dataset_config.name
        / dataset_config.split
        / model_name
    )
    if output_dir.exists():
        raise FileExistsError(f"ImageNet CLIP output already exists: {output_dir}")
    output_dir.mkdir(parents=True)

    crop_height = int(encoder.processor.crop_size["height"])
    crop_width = int(encoder.processor.crop_size["width"])
    patch_size = int(encoder.model.config.patch_size)
    feature_dim = int(encoder.model.visual_projection.out_features)
    if crop_height % patch_size or crop_width % patch_size:
        raise ValueError("CLIP crop dimensions must be divisible by patch size")

    grid_size = (crop_height // patch_size, crop_width // patch_size)
    num_patches = grid_size[0] * grid_size[1]
    feature_dtype = np.dtype(cfg.evaluation.feature_dtype)
    features_shape = (len(dataset), num_patches, feature_dim)
    features_path = output_dir / "clip_features.dat"
    features_memmap = create_memmap(
        features_path,
        shape=features_shape,
        dtype=feature_dtype,
    )

    row = 0
    for pixel_values, labels in tqdm(
        dataloader,
        desc="Extracting ImageNet CLIP activations",
        unit="batch",
    ):
        features = encoder.get_features(pixel_values.to(cfg.device))
        batch_size = features.shape[0]
        end_row = row + batch_size

        if tuple(features.shape[1:]) != (num_patches, feature_dim):
            raise ValueError(f"Unexpected CLIP feature shape: {tuple(features.shape)}")
        expected_labels = torch.tensor(
            [target for _, target in dataset.samples[row:end_row]],
            dtype=torch.long,
        )
        if not torch.equal(labels, expected_labels):
            raise ValueError(
                "ImageNet dataloader order does not match ImageFolder.samples"
            )

        features_memmap[row:end_row] = (
            features.detach().cpu().numpy().astype(feature_dtype, copy=False)
        )
        features_memmap.flush()
        row = end_row

    if row != len(dataset):
        raise ValueError(f"Saved {row} images, expected {len(dataset)}")

    resolved_root = images_root.resolve()
    samples = [
        {
            "row": row_index,
            "relative_path": str(Path(path).resolve().relative_to(resolved_root)),
            "label": int(label),
        }
        for row_index, (path, label) in enumerate(dataset.samples)
    ]
    with (output_dir / "samples.json").open("x", encoding="utf-8") as samples_file:
        json.dump(samples, samples_file, indent=2)

    manifest = {
        "dataset": dataset_config.name,
        "split": dataset_config.split,
        "images_root": str(resolved_root),
        "num_images": len(dataset),
        "num_classes": len(dataset.classes),
        "class_names": dataset.classes,
        "model_name": cfg.image_encoder.model_name,
        "patch_size": patch_size,
        "grid_size": list(grid_size),
        "num_patches": num_patches,
        "feature_space": "clip_post_projection",
        "feature_dim": feature_dim,
        "l2_normalized": False,
        "preprocessing": {
            "resize_shortest_edge": int(encoder.processor.size["shortest_edge"]),
            "crop_size": [crop_height, crop_width],
            "interpolation": "bicubic",
            "image_mean": list(encoder.processor.image_mean),
            "image_std": list(encoder.processor.image_std),
        },
        "files": {
            "clip_features": features_path.name,
            "samples": "samples.json",
        },
        "features_shape": list(features_shape),
        "features_dtype": feature_dtype.name,
    }
    if "revision" in cfg.image_encoder:
        manifest["revision"] = cfg.image_encoder.revision
    with (output_dir / "manifest.json").open("x", encoding="utf-8") as manifest_file:
        json.dump(manifest, manifest_file, indent=2)

    logger.info("Saved ImageNet CLIP activations to %s", output_dir)


if __name__ == "__main__":
    main()
