"""Prepare official archives downloaded by ``download_datasets.sh``.

Usage: python scripts/prepare_datasets.py DATASET DIRECTORY

DIRECTORY must contain only a ``downloads`` directory with the official
archives. VOC retains its segmentation splits. COCO-Stuff prepares validation
images and contiguous 171-class masks. PartImageNet retains all three Seg
splits and obtains class names from the official ImageNet devkit, not images.
Archives are retained. Existing outputs, unsafe archive paths, missing inputs,
and invalid masks cause an error. Every prepared image/mask pair is checked
through the same loaders used by evaluation.
"""

from __future__ import annotations

import argparse
import json
import shutil
import stat
import tarfile
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
from PIL import Image
from scipy.io import loadmat
from torch.utils.data import Dataset

from spatial_sae.data.coco_stuff import CocoStuff164kDataset
from spatial_sae.data.part_imagenet import PartImageNetDataset
from spatial_sae.data.segmentation_datasets import Voc20Dataset

# Official stuffthingmaps use 0..181, with these eleven thing IDs unused.
# https://github.com/nightrome/cocostuff#label-names--indices
UNUSED_COCO_IDS = {11, 25, 28, 29, 44, 65, 67, 68, 70, 82, 90}
COCO_CLASS_IDS = tuple(label for label in range(182) if label not in UNUSED_COCO_IDS)
IGNORE_LABEL = 255


def archive_target(destination: Path, relative_name: str) -> Path:
    """Resolve an archive member under destination, rejecting escaping paths."""
    relative = PurePosixPath(relative_name)
    if relative.is_absolute() or ".." in relative.parts or "\\" in relative_name:
        raise ValueError(f"Unsafe archive member: {relative_name}")
    target = destination.joinpath(*relative.parts)
    if not target.resolve().is_relative_to(destination.resolve()):
        raise ValueError(f"Archive member escapes destination: {relative_name}")
    return target


def extract_zip(archive_path: Path, destination: Path, prefix: str) -> None:
    """Extract regular files below prefix, stripping it and refusing overwrites."""
    with ZipFile(archive_path) as archive:
        for member in archive.infolist():
            archive_target(destination, member.filename)
            if not member.filename.startswith(prefix) or member.is_dir():
                continue
            relative_name = member.filename.removeprefix(prefix)
            if any(part.startswith(".") for part in PurePosixPath(relative_name).parts):
                continue
            if stat.S_ISLNK(member.external_attr >> 16):
                raise ValueError(f"Archive links are not supported: {member.filename}")
            target = archive_target(destination, relative_name)
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as source, target.open("xb") as output:
                shutil.copyfileobj(source, output)


def prepare_voc(root: Path) -> None:
    """Extract VOC2012 and verify both official segmentation splits."""
    archive_path = root / "downloads/VOCtrainval_11-May-2012.tar"
    prefix = "VOCdevkit/VOC2012/"
    with tarfile.open(archive_path) as archive:
        for member in archive:
            archive_target(root, member.name)
            if not member.name.startswith(prefix) or member.isdir():
                continue
            if not member.isfile():
                raise ValueError(f"Expected a regular VOC file: {member.name}")
            target = archive_target(root, member.name.removeprefix(prefix))
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(member) as source, target.open("xb") as output:
                shutil.copyfileobj(source, output)
    for split in ("train", "val"):
        verify_dataset(Voc20Dataset(root, split=split))


def coco_train_ids(mask: np.ndarray) -> np.ndarray:
    """Map official PNG IDs to 0..170, preserving 255 and rejecting unknown IDs."""
    if mask.ndim != 2 or not np.isin(mask, (*COCO_CLASS_IDS, IGNORE_LABEL)).all():
        raise ValueError("Expected a 2D COCO-Stuff mask with official label IDs")
    lookup = np.full(256, IGNORE_LABEL, dtype=np.uint8)
    lookup[list(COCO_CLASS_IDS)] = np.arange(len(COCO_CLASS_IDS), dtype=np.uint8)
    return lookup[mask]


def prepare_coco(root: Path) -> None:
    """Prepare COCO-Stuff validation images and convert their PNG annotations."""
    downloads = root / "downloads"
    extract_zip(downloads / "val2017.zip", root / "images/val2017", "val2017/")
    mask_directory = root / "annotations/val2017"
    mask_directory.mkdir(parents=True)
    with ZipFile(downloads / "stuffthingmaps_trainval2017.zip") as archive:
        for image_path in sorted((root / "images/val2017").glob("*.jpg")):
            with archive.open(f"val2017/{image_path.stem}.png") as source:
                with Image.open(source) as image:
                    labels = coco_train_ids(np.asarray(image))
            target = mask_directory / f"{image_path.stem}_labelTrainIds.png"
            Image.fromarray(labels).save(target)
    verify_dataset(CocoStuff164kDataset(root))


def write_imagenet_names(root: Path) -> None:
    """Build the synset/name index from the 1,000 leaf classes in the devkit."""
    archive_path = root / "downloads/ILSVRC2012_devkit_t12.tar.gz"
    with tarfile.open(archive_path) as archive:
        with archive.extractfile("ILSVRC2012_devkit_t12/data/meta.mat") as source:
            metadata = loadmat(source, squeeze_me=True, struct_as_record=False)
    classes = sorted(
        (str(entry.WNID), str(entry.words).split(", ")[0])
        for entry in metadata["synsets"]
        if entry.num_children == 0
    )
    if len(classes) != 1000 or len({synset for synset, _ in classes}) != 1000:
        raise ValueError("ImageNet devkit must contain 1,000 distinct leaf synsets")
    class_index = {str(index): list(entry) for index, entry in enumerate(classes)}
    with (root / "imagenet_class_index.json").open("x", encoding="utf-8") as output:
        json.dump(class_index, output, indent=2)
        output.write("\n")


def prepare_partimagenet(root: Path) -> None:
    """Prepare the Seg archive and verify object and part masks on all splits."""
    write_imagenet_names(root)
    extract_zip(root / "downloads/PartImageNet_Seg.zip", root, "PartImageNet/")
    for split in ("train", "val", "test"):
        for label_level in ("object", "part"):
            verify_dataset(PartImageNetDataset(root, split=split, label_level=label_level))


def verify_dataset(dataset: Dataset) -> None:
    """Decode every pair through the evaluation loader and check spatial alignment."""
    if not len(dataset):
        raise ValueError(f"Empty dataset: {dataset.root}")
    for index in range(len(dataset)):
        image, mask = dataset[index]
        if mask.shape != (image.height, image.width):
            raise ValueError(f"Image/mask size mismatch at {dataset.root}, index {index}")
    print(f"Verified {type(dataset).__name__} {dataset.split}: {len(dataset)} images")


def main() -> None:
    """Prepare a downloaded dataset without replacing any existing data."""
    preparation = {
        "voc2012": prepare_voc,
        "coco-stuff": prepare_coco,
        "partimagenet": prepare_partimagenet,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=preparation, help="Official archive format")
    parser.add_argument("directory", type=Path, help="Directory containing downloads/")
    args = parser.parse_args()
    if {entry.name for entry in args.directory.iterdir()} != {"downloads"}:
        raise ValueError("Preparation requires a directory containing only downloads/")
    preparation[args.dataset](args.directory)
    print(f"Ready for evaluation: {args.directory.resolve()}")


if __name__ == "__main__":
    main()
