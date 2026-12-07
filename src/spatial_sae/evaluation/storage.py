import json
import math
from pathlib import Path

import numpy as np
from numpy.typing import DTypeLike


def create_memmap(
    path: str | Path,
    shape: tuple[int, ...],
    dtype: DTypeLike,
) -> np.memmap:
    """Create a writable memmap and save its shape and dtype metadata.

    Args:
        path: Destination path for the raw memmap file.
        shape: Full array shape.
        dtype: NumPy-compatible dtype for the stored values.

    Returns:
        A writable memmap opened in ``w+`` mode.

    Raises:
        FileNotFoundError: If the destination directory does not exist.
        FileExistsError: If the data or metadata file already exists.
    """
    data_path = Path(path)
    metadata_path = Path(f"{data_path}.meta")

    if not data_path.parent.is_dir():
        raise FileNotFoundError(f"Memmap directory not found: {data_path.parent}")
    if data_path.exists():
        raise FileExistsError(f"Memmap already exists: {data_path}")
    if metadata_path.exists():
        raise FileExistsError(f"Memmap metadata already exists: {metadata_path}")

    normalized_dtype = np.dtype(dtype)
    memmap = np.memmap(
        data_path,
        dtype=normalized_dtype,
        mode="w+",
        shape=shape,
    )
    with metadata_path.open("x", encoding="utf-8") as metadata_file:
        json.dump(
            {"shape": list(shape), "dtype": normalized_dtype.name},
            metadata_file,
            indent=2,
        )

    return memmap


def open_memmap(path: str | Path) -> np.memmap:
    """Open an existing memmap in read-only mode using its metadata.

    Args:
        path: Path to the raw memmap file. Its metadata must exist at
            ``<path>.meta``.

    Returns:
        A read-only memmap with the stored shape and dtype.

    Raises:
        FileNotFoundError: If the data or metadata file is missing.
        ValueError: If the data file size does not match its metadata.
    """
    data_path = Path(path)
    metadata_path = Path(f"{data_path}.meta")

    if not data_path.is_file():
        raise FileNotFoundError(f"Memmap not found: {data_path}")
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Memmap metadata not found: {metadata_path}")

    with metadata_path.open("r", encoding="utf-8") as metadata_file:
        metadata = json.load(metadata_file)

    shape = tuple(metadata["shape"])
    dtype = np.dtype(metadata["dtype"])
    expected_size = math.prod(shape) * dtype.itemsize
    actual_size = data_path.stat().st_size
    if actual_size != expected_size:
        raise ValueError(
            f"Memmap size mismatch for {data_path}: "
            f"expected {expected_size} bytes, found {actual_size}"
        )

    return np.memmap(data_path, dtype=dtype, mode="r", shape=shape)
