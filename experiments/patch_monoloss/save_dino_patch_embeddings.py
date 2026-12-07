"""Save aligned DINOv3 patch embeddings for CC3M Patch-MonoLoss training.

Usage:
    uv run --no-sync python -m \
        experiments.patch_monoloss.save_dino_patch_embeddings \
        data.split=train data.batch_size=256

The script uses the same RGB conversion, shortest-edge resize, and center crop
as the existing CLIP activation cache. Only model-specific normalization
differs. Patch vectors are L2-normalized in float32 and stored as float16.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import hydra
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf
from torchvision.transforms import v2
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoModel

from spatial_sae.data import CC3MImg, CustomDataCollatorImg
from spatial_sae.data.cc3m import compute_total_images_num, get_selected_splits

from .data import (
    DINO_FEATURE_FILE,
    DINO_METADATA_FILE,
    default_dino_cache_root,
)


LOGGER = logging.getLogger(__name__)


def save_metadata(path: Path, shape: tuple[int, ...], dtype: np.dtype) -> None:
    """Write raw-memmap shape and dtype metadata."""
    with path.open("w", encoding="utf-8") as metadata_file:
        json.dump(
            {"shape": list(shape), "dtype": np.dtype(dtype).name},
            metadata_file,
            indent=2,
        )


class DinoPatchExtractor:
    """Extract final-layer DINOv3 patch tokens into one split cache.

    Args:
        config: Resolved project Hydra configuration.
        model: Frozen Hugging Face DINO model.
        processor: Matching image processor.
        dataloader: CC3M loader yielding transformed images and keys.
        output_dir: Destination directory for this dataset split.
    """

    def __init__(
        self,
        config: DictConfig,
        model: torch.nn.Module,
        processor,
        dataloader,
        output_dir: Path,
    ) -> None:
        self.config = config
        self.model = model
        self.processor = processor
        self.dataloader = dataloader
        self.output_dir = output_dir

    @torch.inference_mode()
    def save_split(self, split: str, shard_pattern: str) -> dict:
        """Extract and save one CC3M split, returning its manifest."""
        if self.output_dir.exists() and any(self.output_dir.iterdir()):
            raise FileExistsError(f"Output directory is not empty: {self.output_dir}")
        self.output_dir.mkdir(parents=True, exist_ok=True)

        total_images = compute_total_images_num(shard_pattern)
        image_size = int(self.config.data.preprocessing.image_size)
        patch_size = int(self.model.config.patch_size)
        if image_size % patch_size:
            raise ValueError("Image size must be divisible by DINO patch size")
        grid_size = image_size // patch_size
        expected_patches = grid_size * grid_size
        prefix_tokens = 1 + int(getattr(self.model.config, "num_register_tokens", 0))
        feature_dim = int(self.model.config.hidden_size)

        feature_path = self.output_dir / DINO_FEATURE_FILE
        keys_path = self.output_dir / "keys.json"
        shape = (total_images, expected_patches, feature_dim)
        features = np.memmap(
            feature_path,
            dtype=np.float16,
            mode="w+",
            shape=shape,
        )
        save_metadata(self.output_dir / DINO_METADATA_FILE, shape, np.float16)

        manifest = {
            "split": split,
            "shard_pattern": shard_pattern,
            "num_images_expected": total_images,
            "batch_size": int(self.config.data.batch_size),
            "preprocessing": {
                "geometry": self.config.data.preprocessing.geometry,
                "image_size": image_size,
            },
            "model_name": self.config.teacher_model.model_name,
            "model_revision": "main",
            "feature_source": "final_hidden_state_patch_tokens",
            "feature_dim": feature_dim,
            "prefix_tokens_removed": prefix_tokens,
            "patch_size": patch_size,
            "patch_grid": [grid_size, grid_size],
            "l2_normalized": True,
            "dtype": "float16",
            "features_file": DINO_FEATURE_FILE,
            "keys_file": keys_path.name,
            "features_shape": list(shape),
            "batches": [],
        }

        keys_all = []
        num_images = 0
        for batch_index, (images, keys) in enumerate(
            tqdm(self.dataloader, desc=f"DINOv3 {split}", unit="batch")
        ):
            inputs = self.processor(
                images=images,
                return_tensors="pt",
                do_resize=False,
                do_center_crop=False,
                do_rescale=False,
            )["pixel_values"].to(self.config.device)
            output = self.model(pixel_values=inputs)
            patch_tokens = output.last_hidden_state[:, prefix_tokens:, :]
            if patch_tokens.shape != (len(keys), expected_patches, feature_dim):
                raise ValueError(
                    "DINO output does not match the expected aligned patch grid"
                )
            patch_tokens = F.normalize(
                patch_tokens.float(),
                p=2,
                dim=-1,
            )

            start = num_images
            end = start + len(keys)
            if end > total_images:
                raise ValueError("Dataloader produced more images than counted")
            features[start:end] = patch_tokens.cpu().to(torch.float16).numpy()
            keys_all.extend(keys)
            num_images = end
            manifest["batches"].append(
                {
                    "batch_idx": batch_index,
                    "start_idx": start,
                    "end_idx": end,
                    "num_images": len(keys),
                }
            )
            if (batch_index + 1) % 5 == 0:
                features.flush()

        if num_images != total_images:
            raise ValueError(f"Saved {num_images} images, expected {total_images}")
        features.flush()
        with keys_path.open("w", encoding="utf-8") as keys_file:
            json.dump(keys_all, keys_file)
        manifest["num_images"] = num_images
        with (self.output_dir / "manifest.json").open(
            "w", encoding="utf-8"
        ) as manifest_file:
            json.dump(manifest, manifest_file, indent=2)
        return manifest


@hydra.main(
    version_base=None,
    config_path="../../config",
    config_name="config",
)
def main(config: DictConfig) -> None:
    """Extract the selected CC3M splits into the Patch-MonoLoss cache."""
    logging.basicConfig(
        level=getattr(logging, config.logging.log_level.upper()),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    model_name = str(config.teacher_model.model_name)
    if "dinov3" not in model_name.lower():
        raise ValueError("Patch-MonoLoss extraction requires a DINOv3 model")

    configured_root = OmegaConf.select(
        config,
        "patch_monoloss.dino_cache_root",
    )
    output_root = (
        Path(configured_root)
        if configured_root
        else default_dino_cache_root(
            config.activation_extraction.saving_dump_root,
            model_name,
        )
    )

    LOGGER.info("Loading DINO model: %s", model_name)
    model = AutoModel.from_pretrained(model_name).to(config.device).eval()
    processor = AutoImageProcessor.from_pretrained(model_name)
    for parameter in model.parameters():
        parameter.requires_grad = False

    shared_transform = v2.Compose(
        [
            v2.Lambda(lambda image: image.convert("RGB")),
            v2.Resize(
                config.data.preprocessing.image_size,
                interpolation=v2.InterpolationMode.BICUBIC,
            ),
            v2.CenterCrop(config.data.preprocessing.image_size),
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
        ]
    )

    for split, shard_pattern in get_selected_splits(config.data):
        dataset = CC3MImg(
            input_shards=shard_pattern,
            transform=shared_transform,
            batch_size=config.data.batch_size,
            collator=CustomDataCollatorImg(),
            num_workers=config.data.num_workers,
            partial=config.data.partial_batches,
        )
        dataloader = dataset.get_dataloader(dataset.get_wds_dataset())
        extractor = DinoPatchExtractor(
            config=config,
            model=model,
            processor=processor,
            dataloader=dataloader,
            output_dir=output_root / split,
        )
        extractor.save_split(split, shard_pattern)
        LOGGER.info("Saved %s to %s", split, output_root / split)


if __name__ == "__main__":
    main()
