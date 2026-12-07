import tarfile
from pathlib import Path

from braceexpand import braceexpand
import webdataset as wds
import torch
from tqdm import tqdm


IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")


def expand_shard_paths(shard_pattern: str) -> list[Path]:
    """Expand a WebDataset brace pattern and verify every tar shard."""
    shard_paths = [Path(path) for path in braceexpand(shard_pattern)]
    missing_paths = [str(path) for path in shard_paths if not path.exists()]
    if missing_paths:
        raise FileNotFoundError(f"Missing shard paths: {missing_paths[:5]}")
    return shard_paths


def compute_total_images_num(shard_pattern: str) -> int:
    """Count image members in tar shards without decoding them."""
    num_images = 0
    for shard_path in tqdm(
        expand_shard_paths(shard_pattern),
        desc="Counting images",
        unit="shard",
    ):
        with tarfile.open(shard_path) as shard:
            num_images += sum(
                member.isfile() and member.name.lower().endswith(IMAGE_EXTENSIONS)
                for member in shard
            )
    if num_images == 0:
        raise ValueError(f"No images found in shard pattern: {shard_pattern}")
    return num_images


def get_selected_splits(data_cfg) -> list[tuple[str, str]]:
    """Resolve a configured CC3M split into shard patterns."""
    shards = dict(data_cfg.shards)
    if data_cfg.split == "all":
        return list(shards.items())
    if data_cfg.split not in shards:
        raise ValueError(f"Unknown CC3M split: {data_cfg.split}")
    return [(data_cfg.split, shards[data_cfg.split])]


class CustomDataCollatorImg:
    """Collate CC3M samples into raw image and key batches.

    Args:
        batch: WebDataset samples containing a decoded PIL ``image`` and
            ``__key__`` sample identifier.

    Returns:
        A tuple ``(images, keys)``. ``images`` is a tensor shaped
        ``[B, C, H, W]``, and ``keys`` is the matching list of WebDataset
        sample ids.
    """

    def __init__(self) -> None:
        pass

    def __call__(self, batch):
        images = torch.stack([sample["image"] for sample in batch])
        keys = [sample["__key__"] for sample in batch]
        return images, keys


class CC3MImg:
    """Build a CC3M WebDataset dataloader from explicit shard patterns.

    Args:
        input_shards: WebDataset shard pattern or list of shard paths.
        transform: Optional image transform. Leave ``None`` when model-specific
            processors should run later in the feature saving script.
        batch_size: Number of images per WebDataset batch.
        collator: Function used by WebDataset to collate samples into batches.
        num_workers: Number of PyTorch dataloader workers.
        partial: Whether to keep the final incomplete WebDataset batch.
    """

    def __init__(
        self,
        input_shards,
        transform=None,
        batch_size=None,
        collator=None,
        num_workers=8,
        partial=True,
    ) -> None:
        self.input_shards = input_shards
        self.transform = transform
        self.batch_size = batch_size
        self.collator = collator
        self.num_workers = num_workers
        self.partial = partial

    def get_wds_dataset(self):
        """Return a WebDataset pipeline over decoded CC3M images.

        Returns:
            A WebDataset ``DataPipeline`` yielding batched ``(images, keys)``
            tuples when used with ``CustomDataCollatorImg``.
        """

        # TODO: Check these shard ranges against the local CC3M tar layout before running.
        # Different WebDataset exports can use different train/validation shard counts.
        pipeline = [
            wds.SimpleShardList(self.input_shards),
            # at this point we have an iterator over all the shards
        ]

        pipeline.extend(
            [
                wds.split_by_worker,
                # at this point, we have an iterator over the shards assigned to each worker
                wds.tarfile_to_samples(),
                # wds.select(filter_no_caption_or_no_image),
                wds.decode("pilrgb"),
                wds.rename(image="jpg;png;jpeg"),
            ]
        )

        if self.transform is not None:
            pipeline.append(wds.map_dict(image=self.transform))

        pipeline.extend(
            [
                wds.batched(
                    self.batch_size, partial=self.partial, collation_fn=self.collator
                )
            ]
        )

        dataset = wds.DataPipeline(*pipeline)
        return dataset

    def get_dataloader(self, dataset):
        """Return a PyTorch dataloader for an already-batched WebDataset."""
        loader = torch.utils.data.DataLoader(
            dataset, batch_size=None, shuffle=False, num_workers=self.num_workers
        )
        return loader
