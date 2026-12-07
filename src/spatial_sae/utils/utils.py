import random
import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Set random seeds for Python, NumPy, and PyTorch.

    Args:
        seed: Integer seed to use for reproducible runs.

    Usage:
        set_seed(42)
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def safe_path_name(name: str) -> str:
    """Return a filesystem-safe model name."""
    return name.replace("/", "__")


def activation_affinity_cache_name(
    student_model: str,
    teacher_model: str,
    affinity_source: str,
    affinity_threshold: float | None,
) -> str:
    """Build the cache name for paired activations and affinities.

    Args:
        student_model: Model used to generate patch activations.
        teacher_model: Model used to generate patch affinities.
        affinity_source: Teacher projection used for affinity computation.
        affinity_threshold: Affinity threshold, or ``None`` for raw affinities.

    Returns:
        Filesystem-safe cache directory name containing the affinity settings.

    Usage:
        activation_affinity_cache_name(
            "openai/clip-vit-base-patch16",
            "facebook/dinov3-vitb16-pretrain-lvd1689m",
            "v",
            None,
        )
    """
    threshold_name = (
        "raw"
        if affinity_threshold is None
        else f"threshold_{float(affinity_threshold)}"
    )
    return (
        f"{safe_path_name(student_model)}"
        f"__teacher_{safe_path_name(teacher_model)}"
        f"__{affinity_source}"
        f"__{threshold_name}"
    )
