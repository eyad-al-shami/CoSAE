"""Dataset adapters for the COCO-Stuff 10K and 164K variants."""

from pathlib import Path
from typing import Any, Callable, Literal

import numpy as np
from PIL import Image
from scipy.io import loadmat
from torch.utils.data import Dataset


class CocoStuff10kDataset(Dataset):
    """Load images and semantic masks from COCO-Stuff 10K.

    Args:
        root: Dataset directory containing ``images``, ``annotations``, and
            ``imageLists``.
        split: Official image list to load: ``train``, ``test``, or ``all``.
        image_transform: Optional transform applied to each PIL RGB image.
        mask_transform: Optional transform applied to each NumPy label mask.

    Returns:
        Each item is an ``(image, mask)`` tuple. Without transforms, ``image``
        is a PIL RGB image and ``mask`` is a NumPy array shaped ``[H, W]``.

    Note:
        Image and mask transforms are applied separately. When using random
        geometric transforms, callers must ensure that both transforms apply
        the same operation so the image and mask remain aligned.
    """

    def __init__(
        self,
        root: str | Path,
        split: Literal["train", "test", "all"],
        image_transform: Callable[[Image.Image], Any] | None = None,
        mask_transform: Callable[[np.ndarray], Any] | None = None,
    ) -> None:
        self.root = Path(root)
        self.image_transform = image_transform
        self.mask_transform = mask_transform

        if split not in {"train", "test", "all"}:
            raise ValueError("split must be 'train', 'test', or 'all'")

        split_path = self.root / "imageLists" / f"{split}.txt"
        self.image_names = split_path.read_text(encoding="utf-8").splitlines()

    def __len__(self) -> int:
        """Return the number of images in the selected split."""
        return len(self.image_names)

    def __getitem__(self, index: int) -> tuple[Any, Any]:
        """Load one image and its matching semantic segmentation mask."""
        image_name = self.image_names[index]
        image_path = self.root / "images" / f"{image_name}.jpg"
        mask_path = self.root / "annotations" / f"{image_name}.mat"

        with Image.open(image_path) as loaded_image:
            image = loaded_image.convert("RGB")
        mask = loadmat(mask_path, variable_names=["S"])["S"]

        if self.image_transform is not None:
            image = self.image_transform(image)
        if self.mask_transform is not None:
            mask = self.mask_transform(mask)

        return image, mask


class CocoStuff164kDataset(Dataset):
    """Load a prepared COCO-Stuff 164K train or validation split.

    Args:
        root: Dataset directory containing ``images/{split}2017`` and
            ``annotations/{split}2017``.
        image_transform: Optional transform applied to each PIL RGB image.
        mask_transform: Optional transform applied to each NumPy label mask.
        split: Official split to load: ``train`` or ``val``. The default
            remains ``val`` for backward compatibility with existing
            evaluation scripts.

    Returns:
        Each item is an ``(image, mask)`` tuple. Masks use semantic labels
        ``0`` through ``170`` and the ignore label ``255``.
    """

    def __init__(
        self,
        root: str | Path,
        image_transform: Callable[[Image.Image], Any] | None = None,
        mask_transform: Callable[[np.ndarray], Any] | None = None,
        split: Literal["train", "val"] = "val",
    ) -> None:
        self.root = Path(root)
        self.split = split
        self.image_transform = image_transform
        self.mask_transform = mask_transform

        if split not in {"train", "val"}:
            raise ValueError("split must be 'train' or 'val'")

        split_directory = f"{split}2017"
        image_dir = self.root / "images" / split_directory
        mask_dir = self.root / "annotations" / split_directory
        self.image_paths = sorted(image_dir.glob("*.jpg"))
        if not self.image_paths:
            raise FileNotFoundError(f"No COCO-Stuff images found in {image_dir}")

        self.mask_paths = [
            mask_dir / f"{image_path.stem}_labelTrainIds.png"
            for image_path in self.image_paths
        ]
        for mask_path in self.mask_paths:
            if not mask_path.is_file():
                raise FileNotFoundError(f"COCO-Stuff mask not found: {mask_path}")

        self.image_names = [image_path.stem for image_path in self.image_paths]

    def __len__(self) -> int:
        """Return the number of images in the selected split."""
        return len(self.image_paths)

    def __getitem__(self, index: int) -> tuple[Any, Any]:
        """Load one image and its semantic mask."""
        with Image.open(self.image_paths[index]) as loaded_image:
            image = loaded_image.convert("RGB")
        with Image.open(self.mask_paths[index]) as loaded_mask:
            mask = np.array(loaded_mask)

        if self.image_transform is not None:
            image = self.image_transform(image)
        if self.mask_transform is not None:
            mask = self.mask_transform(mask)

        return image, mask
