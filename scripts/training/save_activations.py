import json
from pathlib import Path
import numpy as np
from tqdm import tqdm
import torch
from torchvision.transforms import v2
import hydra
from omegaconf import DictConfig
from spatial_sae.data import CC3MImg, CustomDataCollatorImg
from spatial_sae.data.cc3m import compute_total_images_num, get_selected_splits
from spatial_sae.models import ImageEncoder
from spatial_sae.utils.utils import activation_affinity_cache_name

import logging

logger = logging.getLogger(__name__)


class FeatureExtractor:
    """Save CC3M post-projection features and optional affinities.

    Args:
        config: Hydra config with model, data, device, and affinity settings.
        student: Image encoder used to produce patch features.
        teacher: Teacher image encoder used to produce patch affinities, or
            ``None`` when affinity saving is disabled.
        dataloader: Loader yielding preprocessed ``(images, keys)`` batches.
        output_dir: Directory where memmap files and metadata are saved.
    """

    def __init__(self, config, student, teacher, dataloader, output_dir):
        self.config = config
        self.student = student
        self.teacher = teacher
        self.dataloader = dataloader
        self.output_dir = output_dir

    @torch.inference_mode()
    def get_cc3m_out(self, split: str, shard_pattern: str) -> dict:
        """Process and save CC3M outputs for one split.

        Args:
            split: CC3M split being processed.
            shard_pattern: WebDataset shard pattern used for this split.

        Returns:
            A manifest dictionary with paths and shapes for saved chunks.
        """
        if self.output_dir.exists() and any(self.output_dir.iterdir()):
            raise FileExistsError(f"Output directory is not empty: {self.output_dir}")
        self.output_dir.mkdir(parents=True, exist_ok=True)

        total_images = compute_total_images_num(shard_pattern)
        save_affinity = bool(self.config.activation_extraction.save_affinity)
        if save_affinity and self.teacher is None:
            raise ValueError("teacher is required when save_affinity is true")
        affinity_threshold = self.config.activation_extraction.affinity_threshold
        affinity_threshold = (
            None if affinity_threshold is None else float(affinity_threshold)
        )
        features_path = self.output_dir / "features.dat"
        affinity_path = self.output_dir / "affinity.dat"
        keys_path = self.output_dir / "keys.json"

        manifest = {
            "split": split,
            "shard_pattern": shard_pattern,
            "num_images_expected": total_images,
            "batch_size": int(self.config.data.batch_size),
            "preprocessing": {
                "geometry": self.config.data.preprocessing.geometry,
                "image_size": int(self.config.data.preprocessing.image_size),
            },
            "student_model": self.config.image_encoder.model_name,
            "feature_space": "clip_post_projection",
            "feature_dim": int(self.student.model.visual_projection.out_features),
            "l2_normalized": False,
            "teacher_model": self.config.teacher_model.model_name,
            "affinity_source": self.config.activation_extraction.affinity_source,
            "affinity_threshold": affinity_threshold,
            "save_affinity": save_affinity,
            "dtype": "float16",
            "features_file": features_path.name,
            "keys_file": keys_path.name,
            "batches": [],
        }
        if save_affinity:
            manifest["affinity_file"] = affinity_path.name

        features_memmap = None
        affinity_memmap = None
        keys_all = []
        num_images = 0
        for batch_idx, (images, keys) in enumerate(
            tqdm(self.dataloader, desc=f"Processing {split}", unit="batch")
        ):
            student_inputs = self.student.processor(
                images=images,
                return_tensors="pt",
                do_resize=False,
                do_center_crop=False,
                do_rescale=False,
            )["pixel_values"].to(self.config.device)

            student_features = self.student.get_features(student_inputs)
            if student_features.shape[0] != len(keys):
                raise ValueError("Student feature batch size does not match keys")
            if student_features.shape[-1] != manifest["feature_dim"]:
                raise ValueError(
                    "Student feature dimension differs from the projection"
                )
            if manifest["feature_dim"] != 512:
                raise ValueError("CLIP post-projection feature dimension must be 512")
            features = student_features.detach().cpu().to(torch.float16).numpy()

            affinity = None
            teacher_grid_size = None
            if save_affinity:
                teacher_inputs = self.teacher.processor(
                    images=images,
                    return_tensors="pt",
                    do_resize=False,
                    do_center_crop=False,
                    do_rescale=False,
                )["pixel_values"].to(self.config.device)
                teacher_affinity, teacher_grid_size = self.teacher.get_affinity(
                    teacher_inputs,
                    threshold=affinity_threshold,
                )
                if teacher_affinity.shape[0] != len(keys):
                    raise ValueError("Teacher affinity batch size does not match keys")
                if student_features.shape[1] != teacher_affinity.shape[1]:
                    raise ValueError(
                        "Student patches do not match teacher affinity rows"
                    )
                if teacher_affinity.shape[1] != teacher_affinity.shape[2]:
                    raise ValueError("Teacher affinity must be square per image")
                affinity = teacher_affinity.detach().cpu().to(torch.float16).numpy()

            if features_memmap is None:
                features_shape = (total_images,) + features.shape[1:]
                features_memmap = np.memmap(
                    features_path,
                    dtype=np.float16,
                    mode="w+",
                    shape=features_shape,
                )
                self._save_memmap_metadata(features_path, features_shape, np.float16)
                manifest["features_shape"] = list(features_shape)
                if save_affinity:
                    affinity_shape = (total_images,) + affinity.shape[1:]
                    affinity_memmap = np.memmap(
                        affinity_path,
                        dtype=np.float16,
                        mode="w+",
                        shape=affinity_shape,
                    )
                    self._save_memmap_metadata(
                        affinity_path,
                        affinity_shape,
                        np.float16,
                    )
                    manifest["affinity_shape"] = list(affinity_shape)
                    manifest["teacher_grid_size"] = [
                        int(value) for value in teacher_grid_size
                    ]

            start_idx = num_images
            end_idx = start_idx + len(keys)
            if end_idx > total_images:
                raise ValueError(
                    "Dataloader produced more images than counted in shards"
                )

            features_memmap[start_idx:end_idx] = features
            if save_affinity:
                affinity_memmap[start_idx:end_idx] = affinity
            keys_all.extend(list(keys))

            num_images += len(keys)
            manifest["batches"].append(
                {
                    "batch_idx": batch_idx,
                    "start_idx": start_idx,
                    "end_idx": end_idx,
                    "num_images": len(keys),
                }
            )
            if (batch_idx + 1) % 5 == 0:
                features_memmap.flush()
                if save_affinity:
                    affinity_memmap.flush()
            print(f"total data points: {num_images}")

        if features_memmap is None:
            raise ValueError("Dataloader produced no batches")
        if save_affinity and affinity_memmap is None:
            raise ValueError("Dataloader produced no affinity batches")
        if num_images != total_images:
            raise ValueError(f"Saved {num_images} images, but counted {total_images}")

        features_memmap.flush()
        if save_affinity:
            affinity_memmap.flush()
        with keys_path.open("w", encoding="utf-8") as f:
            json.dump(keys_all, f)

        manifest["num_images"] = num_images
        with (self.output_dir / "manifest.json").open("w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

        return manifest

    def _save_memmap_metadata(
        self, data_path: Path, shape: tuple[int, ...], dtype
    ) -> None:
        """Save shape and dtype metadata for a raw memmap file.

        Args:
            data_path: Path to the raw ``.dat`` memmap file.
            shape: Full memmap shape.
            dtype: NumPy dtype used by the memmap.
        """
        metadata = {"shape": list(shape), "dtype": np.dtype(dtype).name}
        with Path(f"{data_path}.meta").open("w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)


@hydra.main(
    version_base=None,
    config_path="../../config",
    config_name="config",
)
def main(cfg: DictConfig) -> None:

    logging.basicConfig(
        level=getattr(logging, cfg.logging.log_level.upper()),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    shared_transform = v2.Compose(
        [
            v2.Lambda(lambda img: img.convert("RGB")),
            v2.Resize(
                cfg.data.preprocessing.image_size,
                interpolation=v2.InterpolationMode.BICUBIC,
            ),
            v2.CenterCrop(cfg.data.preprocessing.image_size),
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
        ]
    )

    logger.info("Loading student model: %s", cfg.image_encoder.model_name)
    student = ImageEncoder(model_name=cfg.image_encoder.model_name)
    teacher = None
    if cfg.activation_extraction.save_affinity:
        logger.info("Loading teacher model: %s", cfg.teacher_model.model_name)
        teacher = ImageEncoder(
            model_name=cfg.teacher_model.model_name,
            is_teacher=True,
            affinity_source=cfg.activation_extraction.affinity_source,
        )

    # TODO check if the activations exists or not
    output_root = (
        Path(cfg.activation_extraction.saving_dump_root)
        / "activations"
        / activation_affinity_cache_name(
            student_model=cfg.image_encoder.model_name,
            teacher_model=cfg.teacher_model.model_name,
            affinity_source=cfg.activation_extraction.affinity_source,
            affinity_threshold=cfg.activation_extraction.affinity_threshold,
        )
    )

    for split, shard_pattern in get_selected_splits(cfg.data):
        print(f"Processing split: {split} with shard pattern: {shard_pattern}")
        cc3mdataset = CC3MImg(
            input_shards=shard_pattern,
            transform=shared_transform,
            batch_size=cfg.data.batch_size,
            collator=CustomDataCollatorImg(),
            num_workers=cfg.data.num_workers,
            partial=cfg.data.partial_batches,
        )
        dataloader = cc3mdataset.get_dataloader(cc3mdataset.get_wds_dataset())
        output_dir = output_root / split
        feature_extractor = FeatureExtractor(
            cfg, student, teacher, dataloader, output_dir
        )
        feature_extractor.get_cc3m_out(split=split, shard_pattern=shard_pattern)
        print(f"Saved features for split: {split} to {output_dir}")


if __name__ == "__main__":
    main()
