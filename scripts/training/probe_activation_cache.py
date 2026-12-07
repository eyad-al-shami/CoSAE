"""Check that an activation-and-affinity cache is readable.

The probe opens each requested split with the production training dataset and
reads representative records from the beginning, middle, and end. It exits
with an error if metadata, features, or affinities cannot be read or contain
non-finite values.

Usage:
    python scripts/training/probe_activation_cache.py CACHE_ROOT
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from spatial_sae.data.activations import ActivationsAndAffinity


DEFAULT_SPLITS = ("train", "train_val", "val")


def parse_args() -> argparse.Namespace:
    """Parse the cache root and optional split names."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "cache_root",
        type=Path,
        help="Directory containing the activation-cache split directories.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=DEFAULT_SPLITS,
        help="Cache splits to probe (default: train train_val val).",
    )
    return parser.parse_args()


def representative_indices(dataset_size: int) -> tuple[int, ...]:
    """Return distinct indices at the beginning, middle, and end."""
    if dataset_size < 1:
        raise ValueError("Activation-cache splits must contain at least one image")
    return tuple(sorted({0, dataset_size // 2, dataset_size - 1}))


def require_finite(tensor: torch.Tensor, field: str, split: str) -> None:
    """Raise when a sampled cache tensor contains a non-finite value."""
    if not torch.isfinite(tensor).all():
        raise ValueError(f"Non-finite {field} values found in split {split!r}")


def probe_split(cache_root: Path, split: str) -> None:
    """Open one split through the production loader and sample its tensors."""
    dataset = ActivationsAndAffinity(
        root=cache_root,
        split=split,
        load_affinity=True,
    )
    indices = representative_indices(len(dataset))

    for index in indices:
        sample = dataset[index]
        require_finite(sample["activation"], "activation", split)
        require_finite(sample["affinity"], "affinity", split)

    print(
        f"PASS split={split} images={len(dataset)} indices={indices} "
        f"features={tuple(dataset.activations.shape)} "
        f"affinities={tuple(dataset.affinity.shape)}",
        flush=True,
    )


def main() -> None:
    """Probe all requested activation-cache splits."""
    args = parse_args()
    for split in args.splits:
        probe_split(args.cache_root, split)
    print(f"PASS cache_root={args.cache_root}", flush=True)


if __name__ == "__main__":
    main()
