from .activations import (
    ActivationsAndAffinity,
    ActivationsAndLabels,
    SpatialSupervisionSampling,
    collate_fn,
)
from .cc3m import CC3MImg, CustomDataCollatorImg


def __getattr__(name: str) -> object:
    """Load COCO dataset classes only when requested."""
    if name in {"CocoStuff10kDataset", "CocoStuff164kDataset"}:
        from .coco_stuff import CocoStuff10kDataset, CocoStuff164kDataset

        return {
            "CocoStuff10kDataset": CocoStuff10kDataset,
            "CocoStuff164kDataset": CocoStuff164kDataset,
        }[name]
    raise AttributeError(name)


__all__ = [
    "ActivationsAndAffinity",
    "ActivationsAndLabels",
    "CC3MImg",
    "CocoStuff10kDataset",
    "CocoStuff164kDataset",
    "CustomDataCollatorImg",
    "SpatialSupervisionSampling",
    "collate_fn",
]
