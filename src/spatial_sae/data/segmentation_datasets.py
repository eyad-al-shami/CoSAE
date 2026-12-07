"""Loaders for VOC20 and Cityscapes semantic segmentation.

Both classes mirror :class:`spatial_sae.data.coco_stuff.CocoStuff164kDataset`:
items are ``(image, mask)`` tuples, the optional transforms receive a PIL RGB
image and a NumPy label mask, and masks use contiguous semantic labels
``0..num_classes-1`` with ``255`` as the ignore label. Both adapters support
their official training and validation splits.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Literal

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

IGNORE_LABEL = 255


class Voc20Dataset(Dataset):
    """PASCAL VOC 2012 segmentation data with the background as ignore.

    Ground-truth palette PNGs use ``0`` for background, ``1..20`` for the
    twenty classes, and ``255`` for void; both background and void are mapped
    to the ignore label so labels become ``0..19`` (the ``voc20`` protocol).

    Args:
        root: ``VOCdevkit/VOC2012`` directory.
        image_transform: Optional transform applied to each PIL RGB image.
        mask_transform: Optional transform applied to each NumPy label mask.
        split: Segmentation split, either ``"train"`` or ``"val"``.
    """

    def __init__(
        self,
        root: str | Path,
        image_transform: Callable[[Image.Image], Any] | None = None,
        mask_transform: Callable[[np.ndarray], Any] | None = None,
        split: Literal["train", "val"] = "val",
    ) -> None:
        if split not in {"train", "val"}:
            raise ValueError(f"VOC split must be 'train' or 'val', got {split!r}")
        self.root = Path(root)
        self.image_transform = image_transform
        self.mask_transform = mask_transform
        self.split = split

        split_path = self.root / f"ImageSets/Segmentation/{split}.txt"
        if not split_path.is_file():
            raise FileNotFoundError(f"VOC {split} split not found: {split_path}")
        image_ids = [
            line.strip() for line in split_path.read_text().splitlines() if line.strip()
        ]
        self.image_paths = [
            self.root / "JPEGImages" / f"{image_id}.jpg" for image_id in image_ids
        ]
        self.mask_paths = [
            self.root / "SegmentationClass" / f"{image_id}.png"
            for image_id in image_ids
        ]
        for path in (*self.image_paths, *self.mask_paths):
            if not path.is_file():
                raise FileNotFoundError(f"VOC file not found: {path}")
        self.image_names = image_ids

    def __len__(self) -> int:
        """Return the number of images in the selected split."""
        return len(self.image_paths)

    def __getitem__(self, index: int) -> tuple[Any, Any]:
        """Load one image and its remapped semantic mask."""
        with Image.open(self.image_paths[index]) as loaded_image:
            image = loaded_image.convert("RGB")
        with Image.open(self.mask_paths[index]) as loaded_mask:
            raw = np.array(loaded_mask)

        mask = np.full_like(raw, IGNORE_LABEL)
        class_pixels = (raw >= 1) & (raw <= 20)
        mask[class_pixels] = raw[class_pixels] - 1

        if self.image_transform is not None:
            image = self.image_transform(image)
        if self.mask_transform is not None:
            mask = self.mask_transform(mask)
        return image, mask


class CityscapesDataset(Dataset):
    """Cityscapes train or validation split using train-ID masks.

    ``*_gtFine_labelTrainIds.png`` masks already hold labels ``0..18`` with
    ``255`` as ignore.

    Args:
        root: Dataset directory containing ``leftImg8bit`` and ``gtFine``.
        image_transform: Optional transform applied to each PIL RGB image.
        mask_transform: Optional transform applied to each NumPy label mask.
        split: Official split, either ``"train"`` or ``"val"``.
    """

    def __init__(
        self,
        root: str | Path,
        image_transform: Callable[[Image.Image], Any] | None = None,
        mask_transform: Callable[[np.ndarray], Any] | None = None,
        split: Literal["train", "val"] = "val",
    ) -> None:
        if split not in {"train", "val"}:
            raise ValueError(
                f"Cityscapes split must be 'train' or 'val', got {split!r}"
            )
        self.root = Path(root)
        self.image_transform = image_transform
        self.mask_transform = mask_transform
        self.split = split

        image_dir = self.root / "leftImg8bit" / split
        self.image_paths = sorted(image_dir.glob("*/*_leftImg8bit.png"))
        if not self.image_paths:
            raise FileNotFoundError(f"No Cityscapes images found in {image_dir}")

        self.mask_paths = []
        for image_path in self.image_paths:
            base = image_path.name.replace("_leftImg8bit.png", "")
            mask_path = (
                self.root
                / "gtFine"
                / split
                / image_path.parent.name
                / f"{base}_gtFine_labelTrainIds.png"
            )
            if not mask_path.is_file():
                raise FileNotFoundError(f"Cityscapes mask not found: {mask_path}")
            self.mask_paths.append(mask_path)

        self.image_names = [
            path.name.replace("_leftImg8bit.png", "") for path in self.image_paths
        ]

    def __len__(self) -> int:
        """Return the number of validation images."""
        return len(self.image_paths)

    def __getitem__(self, index: int) -> tuple[Any, Any]:
        """Load one validation image and its train-ID semantic mask."""
        with Image.open(self.image_paths[index]) as loaded_image:
            image = loaded_image.convert("RGB")
        with Image.open(self.mask_paths[index]) as loaded_mask:
            mask = np.array(loaded_mask)

        if self.image_transform is not None:
            image = self.image_transform(image)
        if self.mask_transform is not None:
            mask = self.mask_transform(mask)
        return image, mask
