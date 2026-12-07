"""PartImageNet object- and part-level semantic segmentation adapter.

The adapter expects the layout distributed by ``PartImageNet_Seg``::

    <root>/images/<split>/*
    <root>/annotations/<split>/<split>.json

The annotation file is COCO-style. Its categories describe generic parts such
as ``Quadruped Head``. Exact object identities come from ImageNet synsets in
the image filenames and human names come from ``imagenet_class_index.json``.

PartImageNet contains a small number of degenerate two-point polygons and
minor overlaps between different part masks. Polygons with fewer than three
vertices are skipped because they cannot define an area. Pixels claimed by
multiple output part labels are assigned :data:`IGNORE_LABEL`; all remaining
pixels are preserved. Object masks are unaffected because their parts are
merged before overlap handling.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Literal

import numpy as np
from PIL import Image
from pycocotools.coco import COCO
from torch import Tensor
from torch.utils.data import Dataset

IGNORE_LABEL = -1
LabelLevel = Literal["object", "part"]


def _parse_category_name(category: dict[str, Any]) -> tuple[str, str]:
    """Return the broad object family and part encoded by a raw category.

    Keeping the archive-specific naming rule here makes it straightforward to
    update after a future dataset release without changing mask construction.

    Args:
        category: COCO category with ``name`` and ``supercategory`` fields.

    Returns:
        The broad object family and part name.

    Raises:
        ValueError: If either name is missing or the category name does not
            follow ``"<supercategory> <part>"``.
    """
    category_name = category.get("name")
    object_family = category.get("supercategory")
    if not isinstance(category_name, str) or not category_name:
        raise ValueError("PartImageNet category 'name' must be a non-empty string")
    if not isinstance(object_family, str) or not object_family:
        raise ValueError(
            "PartImageNet category 'supercategory' must be a non-empty string"
        )

    prefix = f"{object_family} "
    if not category_name.startswith(prefix):
        raise ValueError(
            f"PartImageNet category name {category_name!r} must start with "
            f"its supercategory {prefix!r}"
        )
    part_name = category_name[len(prefix) :]
    if not part_name or part_name != part_name.strip():
        raise ValueError(
            f"PartImageNet category {category_name!r} has an invalid part name"
        )
    return object_family, part_name


def _load_imagenet_names(path: Path) -> dict[str, str]:
    """Load and validate a standard ImageNet class-index JSON file.

    Args:
        path: JSON mapping numeric string indices to ``[synset, human_name]``.

    Returns:
        A mapping from ImageNet synset to its human-readable class name.

    Raises:
        FileNotFoundError: If the required mapping file is absent.
        ValueError: If the JSON does not follow the standard structure.
    """
    if not path.is_file():
        raise FileNotFoundError(f"ImageNet class-index file not found: {path}")
    with path.open(encoding="utf-8") as class_file:
        class_index = json.load(class_file)
    if not isinstance(class_index, dict) or not class_index:
        raise ValueError("ImageNet class index must be a non-empty JSON object")

    synset_to_name: dict[str, str] = {}
    for index, entry in class_index.items():
        if not isinstance(index, str) or not index.isdigit():
            raise ValueError("ImageNet class-index keys must be numeric strings")
        if (
            not isinstance(entry, list)
            or len(entry) != 2
            or not all(isinstance(value, str) and value for value in entry)
        ):
            raise ValueError("ImageNet class-index values must be [synset, human_name]")
        synset, human_name = entry
        if synset in synset_to_name:
            raise ValueError(f"Duplicate ImageNet synset: {synset}")
        synset_to_name[synset] = human_name
    return synset_to_name


def _parse_object_class(file_name: str) -> str:
    """Return the exact ImageNet synset encoded by an official image name."""
    stem = Path(file_name).stem
    object_class, separator, image_number = stem.partition("_")
    if not separator or not object_class or not image_number:
        raise ValueError(
            f"PartImageNet image name {file_name!r} must be "
            "'<object-class>_<image-number>.<extension>'"
        )
    return object_class


def _integer_id(record: dict[str, Any], field: str, record_type: str) -> int:
    """Read one required integer identifier from COCO metadata."""
    value = record.get(field)
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"Every {record_type} must have an integer {field!r}")
    return value


def _without_degenerate_polygons(
    annotation: dict[str, Any],
) -> dict[str, Any] | None:
    """Remove polygon fragments that cannot define a two-dimensional mask.

    COCO polygons need at least three ``(x, y)`` vertices. PartImageNet has a
    few two-point fragments alongside valid annotations of the same part, so
    those fragments are ignored rather than converted into invented regions.
    RLE segmentations pass through unchanged.
    """
    segmentation = annotation["segmentation"]
    if not isinstance(segmentation, list):
        return annotation

    valid_polygons = []
    for polygon in segmentation:
        if not isinstance(polygon, list):
            raise ValueError("PartImageNet polygon coordinates must be a list")
        if len(polygon) < 6:
            continue
        if len(polygon) % 2:
            raise ValueError("PartImageNet polygons need paired coordinates")
        valid_polygons.append(polygon)

    if not valid_polygons:
        return None
    if len(valid_polygons) == len(segmentation):
        return annotation
    return {**annotation, "segmentation": valid_polygons}


def _spatial_shape(value: Any, *, image: bool) -> tuple[int, int] | None:
    """Return ``(height, width)`` for common transform outputs when known."""
    if isinstance(value, Image.Image):
        return value.height, value.width
    if isinstance(value, np.ndarray) and value.ndim >= 2:
        dimensions = value.shape[:2] if image else value.shape[-2:]
        return int(dimensions[0]), int(dimensions[1])
    if isinstance(value, Tensor) and value.ndim >= 2:
        return int(value.shape[-2]), int(value.shape[-1])
    return None


class PartImageNetDataset(Dataset):
    """Load a PartImageNet split as object- or part-level semantic masks.

    Object masks union every annotated part for the exact ImageNet class
    encoded by the image filename. Part masks use contiguous labels for the
    exact ``(synset, generic category)`` combinations observed in the split,
    such as ``n02422699/Head``. Repeated or disconnected annotations of the
    same output label are merged. Pixels shared by different part labels and
    unannotated pixels use :data:`IGNORE_LABEL`.

    Args:
        root: Extracted ``PartImageNet`` directory.
        split: Official dataset split: ``train``, ``val``, or ``test``.
        label_level: Return exact-object masks or exact-object/part masks.
        image_transform: Optional transform applied to each PIL RGB image.
        mask_transform: Optional transform applied to each NumPy label mask.

    Attributes:
        image_names: Image filename stems in dataset order.
        class_names: Output class names in contiguous-label order.
        label_metadata: JSON-compatible metadata aligned with ``class_names``.

    Returns:
        Each item is an ``(image, mask)`` tuple. Without transforms, ``image``
        is a PIL RGB image and ``mask`` is a signed ``int32`` NumPy array
        ``[H, W]``.
    """

    def __init__(
        self,
        root: str | Path,
        split: Literal["train", "val", "test"] = "val",
        label_level: LabelLevel = "object",
        image_transform: Callable[[Image.Image], Any] | None = None,
        mask_transform: Callable[[np.ndarray], Any] | None = None,
    ) -> None:
        if split not in {"train", "val", "test"}:
            raise ValueError("split must be 'train', 'val', or 'test'")
        if label_level not in {"object", "part"}:
            raise ValueError("label_level must be 'object' or 'part'")

        self.root = Path(root)
        self.split = split
        self.label_level = label_level
        self.image_transform = image_transform
        self.mask_transform = mask_transform
        self.images_root = self.root / "images" / split
        self.annotation_path = self.root / "annotations" / split / f"{split}.json"
        self.class_index_path = self.root / "imagenet_class_index.json"

        if not self.annotation_path.is_file():
            raise FileNotFoundError(
                f"PartImageNet annotation file not found: {self.annotation_path}"
            )
        if not self.images_root.is_dir():
            raise FileNotFoundError(
                f"PartImageNet image directory not found: {self.images_root}"
            )

        with self.annotation_path.open(encoding="utf-8") as annotation_file:
            metadata = json.load(annotation_file)
        self._validate_metadata(metadata)
        self.synset_to_name = _load_imagenet_names(self.class_index_path)

        self.coco = COCO()
        self.coco.dataset = metadata
        self.coco.createIndex()

        categories = sorted(metadata["categories"], key=lambda item: item["id"])
        image_ids = sorted(self.coco.getImgIds())
        self.image_infos = self.coco.loadImgs(image_ids)
        self.image_paths = [
            self.images_root / image_info["file_name"]
            for image_info in self.image_infos
        ]
        missing_paths = [path for path in self.image_paths if not path.is_file()]
        if missing_paths:
            raise FileNotFoundError(f"PartImageNet image not found: {missing_paths[0]}")

        self.image_names = [path.stem for path in self.image_paths]
        if len(set(self.image_names)) != len(self.image_names):
            raise ValueError("PartImageNet image filename stems must be unique")

        parsed_categories = {
            category["id"]: _parse_category_name(category) for category in categories
        }
        self.image_id_to_object_class = {
            image_info["id"]: _parse_object_class(image_info["file_name"])
            for image_info in self.image_infos
        }
        unknown_synsets = sorted(
            set(self.image_id_to_object_class.values()) - self.synset_to_name.keys()
        )
        if unknown_synsets:
            raise ValueError(
                f"ImageNet class index has no entry for synset {unknown_synsets[0]!r}"
            )

        self.object_category_to_label: dict[tuple[str, int], int] = {}
        self.image_id_to_label: dict[int, int] = {}
        self.class_names, self.label_metadata = self._build_labels(
            parsed_categories, metadata["annotations"]
        )

    @staticmethod
    def _validate_metadata(metadata: Any) -> None:
        """Validate fields needed to construct masks before indexing with COCO."""
        if not isinstance(metadata, dict):
            raise ValueError("PartImageNet annotations must be a JSON object")
        for collection_name in ("images", "annotations", "categories"):
            collection = metadata.get(collection_name)
            if not isinstance(collection, list):
                raise ValueError(f"PartImageNet {collection_name!r} must be a list")

        images = metadata["images"]
        categories = metadata["categories"]
        annotations = metadata["annotations"]
        if not images:
            raise ValueError("PartImageNet annotations contain no images")
        if not categories:
            raise ValueError("PartImageNet annotations contain no categories")

        image_ids: set[int] = set()
        for image in images:
            if not isinstance(image, dict):
                raise ValueError("Every PartImageNet image entry must be an object")
            image_id = _integer_id(image, "id", "image")
            if image_id in image_ids:
                raise ValueError(f"Duplicate PartImageNet image id: {image_id}")
            image_ids.add(image_id)

            file_name = image.get("file_name")
            if not isinstance(file_name, str) or not file_name:
                raise ValueError(
                    "Every PartImageNet image must have a non-empty 'file_name'"
                )
            relative_path = Path(file_name)
            if relative_path.is_absolute() or ".." in relative_path.parts:
                raise ValueError(
                    f"PartImageNet image path must be relative: {file_name!r}"
                )
            _parse_object_class(file_name)
            for dimension in ("width", "height"):
                value = image.get(dimension)
                if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                    raise ValueError(
                        f"PartImageNet image {image_id} has invalid {dimension!r}"
                    )

        category_ids: set[int] = set()
        parsed_names: set[tuple[str, str]] = set()
        for category in categories:
            if not isinstance(category, dict):
                raise ValueError("Every PartImageNet category entry must be an object")
            category_id = _integer_id(category, "id", "category")
            if category_id in category_ids:
                raise ValueError(f"Duplicate PartImageNet category id: {category_id}")
            category_ids.add(category_id)
            parsed_name = _parse_category_name(category)
            if parsed_name in parsed_names:
                raise ValueError(
                    f"Duplicate PartImageNet semantic category: {parsed_name}"
                )
            parsed_names.add(parsed_name)

        annotation_ids: set[int] = set()
        for annotation in annotations:
            if not isinstance(annotation, dict):
                raise ValueError(
                    "Every PartImageNet annotation entry must be an object"
                )
            annotation_id = _integer_id(annotation, "id", "annotation")
            if annotation_id in annotation_ids:
                raise ValueError(
                    f"Duplicate PartImageNet annotation id: {annotation_id}"
                )
            annotation_ids.add(annotation_id)

            image_id = _integer_id(annotation, "image_id", "annotation")
            category_id = _integer_id(annotation, "category_id", "annotation")
            if image_id not in image_ids:
                raise ValueError(
                    f"Annotation {annotation_id} references unknown image {image_id}"
                )
            if category_id not in category_ids:
                raise ValueError(
                    f"Annotation {annotation_id} references unknown category "
                    f"{category_id}"
                )
            if "segmentation" not in annotation:
                raise ValueError(
                    f"PartImageNet annotation {annotation_id} has no segmentation"
                )
            iscrowd = annotation.get("iscrowd")
            if (
                not isinstance(iscrowd, int)
                or isinstance(iscrowd, bool)
                or iscrowd not in {0, 1}
            ):
                raise ValueError(
                    f"PartImageNet annotation {annotation_id} has invalid iscrowd"
                )

    def _build_labels(
        self,
        parsed_categories: dict[int, tuple[str, str]],
        annotations: list[dict[str, Any]],
    ) -> tuple[tuple[str, ...], list[dict[str, object]]]:
        """Build deterministic labels and their analysis metadata.

        Args:
            parsed_categories: Parent family and part name by category ID.
            annotations: Validated COCO part annotations.

        Returns:
            Class names and aligned, JSON-compatible label metadata.
        """
        class_names: list[str] = []
        label_metadata: list[dict[str, object]] = []

        object_families: dict[str, set[str]] = {}
        object_category_ids: dict[str, set[int]] = {}
        observed_pairs: set[tuple[str, int]] = set()
        for annotation in annotations:
            if _without_degenerate_polygons(annotation) is None:
                continue
            object_id = self.image_id_to_object_class[annotation["image_id"]]
            category_id = annotation["category_id"]
            object_family, _ = parsed_categories[category_id]
            object_families.setdefault(object_id, set()).add(object_family)
            object_category_ids.setdefault(object_id, set()).add(category_id)
            observed_pairs.add((object_id, category_id))

        for object_id, families in object_families.items():
            if len(families) != 1:
                raise ValueError(
                    f"PartImageNet object {object_id!r} maps to multiple "
                    f"families: {sorted(families)}"
                )

        if self.label_level == "part":
            for label, (object_id, category_id) in enumerate(sorted(observed_pairs)):
                object_family, part_name = parsed_categories[category_id]
                class_name = f"{object_id}/{part_name}"
                self.object_category_to_label[(object_id, category_id)] = label
                class_names.append(class_name)
                label_metadata.append(
                    {
                        "label": label,
                        "class_name": class_name,
                        "object_id": object_id,
                        "object_name": self.synset_to_name[object_id],
                        "object_family": object_family,
                        "part_name": part_name,
                        "category_id": category_id,
                    }
                )
        else:
            object_ids = sorted(set(self.image_id_to_object_class.values()))
            object_id_to_label: dict[str, int] = {}
            for label, object_id in enumerate(object_ids):
                families = object_families.get(object_id, set())
                metadata_entry: dict[str, object] = {
                    "label": label,
                    "class_name": object_id,
                    "object_id": object_id,
                    "object_name": self.synset_to_name[object_id],
                    "part_name": None,
                    "category_ids": sorted(object_category_ids.get(object_id, set())),
                }
                if families:
                    metadata_entry["object_family"] = next(iter(families))
                object_id_to_label[object_id] = label
                class_names.append(object_id)
                label_metadata.append(metadata_entry)
            self.image_id_to_label = {
                image_id: object_id_to_label[object_id]
                for image_id, object_id in self.image_id_to_object_class.items()
            }

        return tuple(class_names), label_metadata

    def __len__(self) -> int:
        """Return the number of images in the selected split."""
        return len(self.image_infos)

    def __getitem__(self, index: int) -> tuple[Any, Any]:
        """Load one RGB image and construct its semantic label mask.

        Args:
            index: Position in the selected split.

        Returns:
            The transformed or raw ``(image, mask)`` pair.

        Raises:
            ValueError: If image dimensions disagree with metadata, a decoded
                annotation has the wrong shape, or transformed image and mask
                sizes disagree.
        """
        image_info = self.image_infos[index]
        image_path = self.image_paths[index]
        with Image.open(image_path) as loaded_image:
            image = loaded_image.convert("RGB")

        expected_size = (image_info["width"], image_info["height"])
        if image.size != expected_size:
            raise ValueError(
                f"PartImageNet image {image_info['id']} has size {image.size}, "
                f"expected {expected_size}"
            )

        expected_shape = (image_info["height"], image_info["width"])
        mask = np.full(expected_shape, IGNORE_LABEL, dtype=np.int32)
        label_masks: dict[int, np.ndarray] = {}
        annotation_ids = self.coco.getAnnIds(imgIds=[image_info["id"]])
        annotations = sorted(
            self.coco.loadAnns(annotation_ids), key=lambda item: item["id"]
        )
        for annotation in annotations:
            annotation = _without_degenerate_polygons(annotation)
            if annotation is None:
                continue
            annotation_mask = self.coco.annToMask(annotation)
            if annotation_mask.shape != expected_shape:
                raise ValueError(
                    f"PartImageNet annotation {annotation['id']} has shape "
                    f"{annotation_mask.shape}, expected {expected_shape}"
                )
            annotation_mask = annotation_mask.astype(bool)
            if self.label_level == "object":
                label = self.image_id_to_label[image_info["id"]]
            else:
                object_id = self.image_id_to_object_class[image_info["id"]]
                label = self.object_category_to_label[
                    (object_id, annotation["category_id"])
                ]
            if label not in label_masks:
                label_masks[label] = np.zeros(expected_shape, dtype=bool)
            label_masks[label] |= annotation_mask

        occupancy = np.zeros(expected_shape, dtype=np.uint16)
        for label_mask in label_masks.values():
            occupancy += label_mask
        for label, label_mask in label_masks.items():
            mask[label_mask & (occupancy == 1)] = label

        if self.image_transform is not None:
            image = self.image_transform(image)
        if self.mask_transform is not None:
            mask = self.mask_transform(mask)

        image_shape = _spatial_shape(image, image=True)
        mask_shape = _spatial_shape(mask, image=False)
        if image_shape is not None and mask_shape is not None:
            if image_shape != mask_shape:
                raise ValueError(
                    f"Transformed PartImageNet image and mask shapes differ: "
                    f"{image_shape} != {mask_shape}"
                )
        return image, mask


__all__ = ["IGNORE_LABEL", "PartImageNetDataset"]
