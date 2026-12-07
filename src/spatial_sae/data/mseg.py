"""MSeg relabeled samples, aligned transforms, and CLIP patch labels."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import importlib.util
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import Tensor
from torch.utils.data import Dataset
from torchvision import tv_tensors
from torchvision.transforms import v2


MSEG_IGNORE_INDEX = 255
PATCH_IGNORE_INDEX = -1
UNIFIED_TAXONOMY_DATASETS = (
    "ade20k-150-relabeled",
    "bdd-relabeled",
    "coco-panoptic-133-relabeled",
    "idd-39-relabeled",
    "mapillary-public65-relabeled",
    "sunrgbd-37-relabeled",
)
ACTIVE_RELABELLED_DATASETS = (
    "ade20k-150-relabeled",
    "coco-panoptic-133-relabeled",
    "sunrgbd-37-relabeled",
)


@dataclass(frozen=True)
class MsegSample:
    """One image-mask pair from an official MSeg split list."""

    dataset_name: str
    image_path: Path
    mask_path: Path
    key: str


def find_mseg_package_root() -> Path:
    """Return the importable official MSeg package directory.

    Raises:
        ModuleNotFoundError: If the ``mseg-api`` checkout is not importable.
    """
    specification = importlib.util.find_spec("mseg")
    if specification is None or not specification.submodule_search_locations:
        raise ModuleNotFoundError(
            "The official mseg-api checkout is required for MSeg extraction. "
            "Add its repository root to PYTHONPATH."
        )
    return Path(next(iter(specification.submodule_search_locations)))


def create_unified_label_mapper(
    taxonomy_dataset_names: Sequence[str],
) -> Callable[[Tensor, str], Tensor]:
    """Create the official relabeled-to-unified MSeg mapping function.

    Args:
        taxonomy_dataset_names: Relabeled sources defining the unified taxonomy.

    Returns:
        Callable mapping a dataset-specific integer mask to unified MSeg IDs.
    """
    find_mseg_package_root()
    from mseg.taxonomy.taxonomy_converter import TaxonomyConverter

    converter = TaxonomyConverter(
        train_datasets=list(taxonomy_dataset_names),
        test_datasets=[],
    )
    return converter.transform_label


def validate_dataset_selection(
    taxonomy_dataset_names: Sequence[str],
    active_dataset_names: Sequence[str],
) -> None:
    """Require the agreed taxonomy and currently available source datasets."""
    if tuple(taxonomy_dataset_names) != UNIFIED_TAXONOMY_DATASETS:
        raise ValueError(
            "The MSeg taxonomy requires the six agreed relabeled datasets in "
            "canonical order, excluding Cityscapes"
        )
    if tuple(active_dataset_names) != ACTIVE_RELABELLED_DATASETS:
        raise ValueError(
            "The first-stage MSeg extraction requires ADE20K, COCO Panoptic, "
            "and SUN RGB-D in canonical order"
        )


def official_mseg_split_list(dataset_name: str, split: str) -> Path:
    """Return an official MSeg package split-list path."""
    if split not in {"train", "val"}:
        raise ValueError("MSeg split must be 'train' or 'val'")
    return (
        find_mseg_package_root()
        / "dataset_lists"
        / dataset_name
        / "list"
        / f"{split}.txt"
    )


class JointMsegTransform:
    """Resize and center-crop an image and semantic mask together.

    Images use bicubic interpolation. ``tv_tensors.Mask`` makes torchvision use
    nearest-neighbor interpolation for masks, preserving discrete class IDs.
    """

    def __init__(
        self,
        image_size: int = 224,
        patch_size: int = 16,
        majority_fraction: float = 0.5,
    ) -> None:
        if image_size <= 0:
            raise ValueError("image_size must be positive")
        if patch_size <= 0:
            raise ValueError("patch_size must be positive")
        if image_size % patch_size:
            raise ValueError("image_size must be divisible by patch_size")
        self.image_size = image_size
        self.patch_size = patch_size
        self.majority_fraction = majority_fraction
        self.geometry = v2.Compose(
            [
                v2.Resize(
                    image_size,
                    interpolation=v2.InterpolationMode.BICUBIC,
                    antialias=True,
                ),
                v2.CenterCrop(image_size),
            ]
        )

    def __call__(self, image: Image.Image, mask: Tensor) -> tuple[Tensor, Tensor]:
        """Return aligned ``[0, 1]`` RGB pixels and integer mask values."""
        rgb = tv_tensors.Image(
            torch.from_numpy(np.array(image.convert("RGB"), copy=True)).permute(2, 0, 1)
        )
        semantic_mask = tv_tensors.Mask(mask)
        rgb, semantic_mask = self.geometry(rgb, semantic_mask)
        return rgb.to(torch.float32).div_(255), semantic_mask.to(torch.long)

    def patch_labels(self, mask: Tensor) -> Tensor:
        """Convert one transformed mask with this transform's patch settings."""
        return compute_patch_labels(
            mask,
            patch_size=self.patch_size,
            majority_fraction=self.majority_fraction,
        )


def compute_patch_labels(
    mask: Tensor,
    patch_size: int = 16,
    majority_fraction: float = 0.5,
) -> Tensor:
    """Convert a transformed semantic mask into one label per image patch.

    A patch receives its most frequent valid MSeg label only when that label
    covers strictly more than ``majority_fraction`` of all patch pixels.
    MSeg's ``255`` value and patches without a strict majority become ``-1``.

    Args:
        mask: Integer semantic mask shaped ``[height, width]``.
        patch_size: Square CLIP patch size in pixels.
        majority_fraction: Required fraction of all patch pixels. The comparison
            is strict, so ``0.5`` rejects an exact 50/50 split.

    Returns:
        Flattened row-major patch labels shaped ``[num_patches]``.

    Raises:
        ValueError: If the mask or threshold cannot define a regular patch grid.
    """
    if mask.ndim != 2:
        raise ValueError("mask must have shape [height, width]")
    if mask.dtype == torch.bool or mask.is_floating_point():
        raise ValueError("mask must use an integer dtype")
    if patch_size <= 0:
        raise ValueError("patch_size must be positive")
    if not 0.0 < majority_fraction < 1.0:
        raise ValueError("majority_fraction must be between 0 and 1")
    height, width = mask.shape
    if height % patch_size or width % patch_size:
        raise ValueError("mask dimensions must be divisible by patch_size")

    patches = (
        mask.unfold(0, patch_size, patch_size)
        .unfold(1, patch_size, patch_size)
        .reshape(-1, patch_size * patch_size)
    )
    labels = patches.mode(dim=-1).values
    counts = (patches == labels.unsqueeze(-1)).sum(dim=-1)
    required_pixels = majority_fraction * patch_size * patch_size
    has_majority = (counts > required_pixels) & (labels != MSEG_IGNORE_INDEX)
    return torch.where(
        has_majority,
        labels,
        torch.full_like(labels, PATCH_IGNORE_INDEX),
    )


def read_mseg_split(
    dataset_root: str | Path,
    split_list: str | Path,
    dataset_name: str,
) -> list[MsegSample]:
    """Read one official MSeg image-mask split list.

    Args:
        dataset_root: Root against which list entries are resolved.
        split_list: Text file containing one relative image and mask path per line.
        dataset_name: MSeg taxonomy name, used to prefix stable sample keys.

    Returns:
        Ordered image-mask records from the split list.
    """
    root = Path(dataset_root)
    list_path = Path(split_list)
    if not list_path.is_file():
        raise FileNotFoundError(f"MSeg split list not found: {list_path}")

    samples = []
    with list_path.open("r", encoding="utf-8") as split_file:
        for line_number, line in enumerate(split_file, start=1):
            fields = line.strip().split()
            if len(fields) != 2:
                raise ValueError(
                    f"{list_path}:{line_number} must contain image and mask paths"
                )
            image_relative, mask_relative = fields
            samples.append(
                MsegSample(
                    dataset_name=dataset_name,
                    image_path=root / image_relative,
                    mask_path=root / mask_relative,
                    key=f"{dataset_name}:{image_relative}",
                )
            )
    return samples


class MsegRelabeledDataset(Dataset):
    """Load relabeled MSeg pairs and map masks to the unified taxonomy.

    Args:
        samples: Ordered samples from one or more relabeled MSeg sources.
        label_mapper: Callable accepting ``(mask, dataset_name)`` and returning
            the mask in the unified MSeg taxonomy.
        transform: Joint deterministic image-mask transform.
    """

    def __init__(
        self,
        samples: Sequence[MsegSample],
        label_mapper: Callable[[Tensor, str], Tensor],
        transform: JointMsegTransform,
    ) -> None:
        if not samples:
            raise ValueError("samples must not be empty")
        self.samples = list(samples)
        self.label_mapper = label_mapper
        self.transform = transform

    def __len__(self) -> int:
        """Return the number of image-mask pairs."""
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Tensor | str]:
        """Return a transformed image and its aligned semantic patch labels."""
        sample = self.samples[index]
        with Image.open(sample.image_path) as image:
            rgb = image.convert("RGB")
        with Image.open(sample.mask_path) as mask_image:
            mask = torch.from_numpy(np.array(mask_image, dtype=np.int64, copy=True))
        if mask.ndim != 2:
            raise ValueError(f"Semantic mask must be grayscale: {sample.mask_path}")

        unified_mask = self.label_mapper(mask, sample.dataset_name)
        image_tensor, mask_tensor = self.transform(rgb, unified_mask)
        patch_labels = self.transform.patch_labels(mask_tensor)
        return {
            "image": image_tensor,
            "patch_labels": patch_labels,
            "key": sample.key,
            "dataset_name": sample.dataset_name,
        }
