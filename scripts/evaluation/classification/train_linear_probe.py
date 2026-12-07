"""ImageNet linear probes on thresholded sparse SAE codes.

Mean, max, and concatenated max-then-mean pooling share one SAE inference
pass. Cache mode saves pooled arrays for independent classifier jobs.
See CONCEPT_PROBE.md for input formats, output paths and commands.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from dictionary_learning.trainers.matryoshka_batch_top_k import (
    MatryoshkaBatchTopKSAE,
)
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset, TensorDataset
from tqdm import tqdm

from spatial_sae.evaluation.storage import open_memmap

NUM_CLASSES = 1_000
SPARSE_POOLINGS = ("mean", "max", "mean_max")


class ImageNetActivationDataset(Dataset[tuple[Tensor, Tensor]]):
    """Read labeled ImageNet patch activations from one cache directory.

    Args:
        root: Directory containing ``manifest.json``, ``samples.json``, and
            the activation memmap.
        split: Expected ImageNet split, either ``train`` or ``val``.
    """

    def __init__(self, root: str | Path, split: str) -> None:
        self.root = Path(root)
        manifest_path = self.root / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Activation manifest not found: {manifest_path}")

        with manifest_path.open("r", encoding="utf-8") as manifest_file:
            self.manifest = json.load(manifest_file)

        if self.manifest["dataset"] != "imagenet":
            raise ValueError(f"Activation cache is not ImageNet: {self.root}")
        if self.manifest["split"] != split:
            raise ValueError(
                f"Expected ImageNet {split} activations, found {self.manifest['split']}"
            )
        if self.manifest["feature_space"] != "clip_post_projection":
            raise ValueError("Linear probing requires CLIP post-projection features")
        if self.manifest["l2_normalized"] is not False:
            raise ValueError("Linear probing requires non-normalized CLIP features")
        if int(self.manifest["num_classes"]) != NUM_CLASSES:
            raise ValueError("ImageNet activation cache must contain 1000 classes")

        samples_path = self.root / self.manifest["files"]["samples"]
        if not samples_path.is_file():
            raise FileNotFoundError(f"Activation samples not found: {samples_path}")
        with samples_path.open("r", encoding="utf-8") as samples_file:
            samples = json.load(samples_file)

        features_path = self.root / self.manifest["files"]["clip_features"]
        self.features = open_memmap(features_path)
        if tuple(self.features.shape) != tuple(self.manifest["features_shape"]):
            raise ValueError("Activation memmap shape differs from its manifest")
        if len(samples) != len(self.features):
            raise ValueError("ImageNet samples and activations have different lengths")

        labels = np.empty(len(samples), dtype=np.int64)
        for row, sample in enumerate(samples):
            if int(sample["row"]) != row:
                raise ValueError(f"ImageNet sample row mismatch at row {row}")
            labels[row] = int(sample["label"])
        if np.any(labels < 0) or np.any(labels >= NUM_CLASSES):
            raise ValueError("ImageNet labels must be in [0, 999]")
        self.labels = labels

    def __len__(self) -> int:
        """Return the number of cached images."""
        return len(self.features)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        """Return one patch-activation tensor (float16) and its label.

        The cached dtype is kept so loader workers and the host-to-device
        copy move half as many bytes; the cast happens on the GPU.
        """
        features = torch.from_numpy(np.array(self.features[index], copy=True))
        label = torch.tensor(self.labels[index], dtype=torch.long)
        return features, label


def mean_max_pool(concept_scores: Tensor) -> Tensor:
    """Concatenate per-concept maximum and mean scores across image patches."""
    maximum = concept_scores.amax(dim=1)
    mean = concept_scores.mean(dim=1)
    return torch.cat((maximum, mean), dim=1)


def encode_sparse_concepts(
    sae: MatryoshkaBatchTopKSAE, patch_features: Tensor
) -> Tensor:
    """Return [images, patches, concepts] using the saved inference threshold.

    All dictionary groups are used. No BatchTopK is recomputed on the batch,
    and neither the input features nor the resulting codes are normalized.
    """
    if not torch.isfinite(sae.threshold).all() or sae.threshold.item() < 0:
        raise ValueError("Sparse probing requires a finite, nonnegative SAE threshold")
    if sae.active_groups != len(sae.group_sizes):
        raise ValueError("Sparse probing requires the full dictionary")
    batch_size, num_patches, activation_dim = patch_features.shape
    if activation_dim != sae.activation_dim:
        raise ValueError("Patch feature dimension does not match the SAE")
    with torch.no_grad():
        codes = sae.encode(
            patch_features.reshape(-1, activation_dim), use_threshold=True
        )
    return codes.reshape(batch_size, num_patches, sae.dict_size).float()


def select_pooled_scores(pooled: Tensor, pooling: str) -> Tensor:
    """Select a view of [images, max concepts followed by mean concepts]."""
    if pooled.shape[1] % 2:
        raise ValueError("Expected equal-sized maximum and mean blocks")
    num_concepts = pooled.shape[1] // 2
    if pooling == "mean":
        return pooled[:, num_concepts:]
    if pooling == "max":
        return pooled[:, :num_concepts]
    if pooling == "mean_max":
        return pooled
    raise ValueError(f"Unknown sparse pooling: {pooling}")


def precompute_sparse_scores(
    sae: MatryoshkaBatchTopKSAE,
    dataset: ImageNetActivationDataset,
    device: torch.device,
) -> Tensor:
    """Encode once, returning max-then-mean scores as CPU float16 [N, 2M].

    Float32 encoding and pooling precede float16 storage. The two blocks
    support all three heads without another pass over the CLIP cache.
    """
    pooled = torch.empty((len(dataset), 2 * sae.dict_size), dtype=torch.float16)
    with torch.no_grad():
        for start in tqdm(
            range(0, len(dataset), POOL_CHUNK_IMAGES),
            desc=f"Sparse pooling {dataset.manifest['split']}",
            file=sys.stdout,
        ):
            end = min(start + POOL_CHUNK_IMAGES, len(dataset))
            features = torch.from_numpy(np.array(dataset.features[start:end]))
            scores = encode_sparse_concepts(
                sae, features.to(device=device, dtype=torch.float32)
            )
            batch = mean_max_pool(scores).to(device="cpu", dtype=torch.float16)
            if not torch.isfinite(batch).all():
                raise ValueError(f"Nonfinite pooled scores at image {start}")
            pooled[start:end] = batch
    return pooled


class PooledConceptProbe(nn.Module):
    """Bias-free linear head taking already pooled float32 concept vectors."""

    def __init__(self, num_features: int, num_classes: int) -> None:
        super().__init__()
        self.classifier = nn.Linear(num_features, num_classes, bias=False)

    def forward_pooled(self, pooled_scores: Tensor) -> Tensor:
        """Return class logits for [images, pooled features]."""
        return self.classifier(pooled_scores)


# ~100 MB of float16 per read: matches the chunked-read pattern that
# sustains ~140 MB/s from scratch on the cluster nodes.
POOL_CHUNK_IMAGES = 512


def run_epoch(
    probe: PooledConceptProbe,
    sae: MatryoshkaBatchTopKSAE | None,
    dataloader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    description: str,
) -> tuple[float, float]:
    """Train or evaluate one epoch on pooled concept vectors.

    The loader yields [batch, pooled_concepts] vectors and integer labels.
    The SAE must be None: sparse encoding is completed before head training.
    Return image-weighted cross-entropy and top-1 accuracy.
    """
    if sae is not None:
        raise ValueError("The probe requires precomputed sparse concept vectors")
    training = optimizer is not None
    probe.train(training)
    total_loss, total_correct, total_examples = 0.0, 0, 0
    for features, labels in tqdm(dataloader, desc=description):
        features = features.to(device=device, non_blocking=True).float()
        labels = labels.to(device=device, non_blocking=True)
        with torch.set_grad_enabled(training):
            logits = probe.forward_pooled(features)
            loss = nn.functional.cross_entropy(logits, labels)
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        total_loss += float(loss.detach()) * len(labels)
        total_correct += int((logits.argmax(dim=1) == labels).sum())
        total_examples += len(labels)
    return total_loss / total_examples, total_correct / total_examples


def save_training_checkpoint(
    path: Path,
    probe: nn.Module,
    optimizer: torch.optim.Optimizer,
    pooling: str,
    num_concepts: int,
    completed_epoch: int,
    history: list[dict[str, float | int]],
) -> None:
    """Atomically save the state required to resume probe training.

    Args:
        path: Destination for the current training checkpoint.
        probe: Probe whose parameters are being trained.
        optimizer: Probe optimizer whose state must be restored on resume.
        pooling: Pooling method used by the probe.
        num_concepts: Size of the SAE dictionary used by the probe.
        completed_epoch: Most recently completed training epoch.
        history: Train and validation metrics through ``completed_epoch``.
    """
    temporary_path = path.with_suffix(".tmp")
    torch.save(
        {
            "pooling": pooling,
            "num_concepts": num_concepts,
            "num_classes": NUM_CLASSES,
            "completed_epoch": completed_epoch,
            "model_state_dict": probe.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "history": history,
        },
        temporary_path,
    )
    temporary_path.replace(path)


def save_metrics(path: Path, history: list[dict[str, float | int]]) -> None:
    """Atomically write the probe's epoch metric history as JSON.

    Args:
        path: Destination metrics file.
        history: Train and validation metrics for completed epochs.
    """
    temporary_path = path.with_suffix(".tmp")
    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(history, file, indent=2)
    temporary_path.replace(path)


def sparse_protocol(args: argparse.Namespace, sae: MatryoshkaBatchTopKSAE) -> dict:
    """Record frozen inputs and training settings for strict resume checks."""
    files = [
        Path(__file__).resolve(),
        Path(inspect.getfile(MatryoshkaBatchTopKSAE)).resolve(),
        args.sae_run_dir / "checkpoints/trainer_0/ae.pt",
        args.sae_run_dir / "checkpoints/trainer_0/config.json",
    ]
    for root in (args.train_activations_dir, args.val_activations_dir):
        manifest = json.loads((root / "manifest.json").read_text())
        files.extend((root / "manifest.json", root / manifest["files"]["samples"]))
    hashes = {}
    for path in files:
        with path.open("rb") as stream:
            hashes[str(path.resolve())] = hashlib.file_digest(
                stream, "sha256"
            ).hexdigest()
    return {
        "concept_mode": "sparse",
        "use_threshold": True,
        "threshold": sae.threshold.item(),
        "num_concepts": sae.dict_size,
        "full_dictionary": True,
        "reconstruction": False,
        "normalization": "none",
        "pooled_storage_dtype": "float16",
        "compute_dtype": "float32",
        "tf32": False,
        "concatenation_order": ["max", "mean"],
        "optimizer": "Adam",
        "learning_rate": args.learning_rate,
        "weight_decay": 0,
        "head_bias": False,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "probe_seed": args.seed,
        "shuffle_seed": "probe_seed + epoch",
        "checkpoint_selection": "final_epoch",
        "train_cache": str(args.train_activations_dir.resolve()),
        "val_cache": str(args.val_activations_dir.resolve()),
        "input_and_source_sha256": hashes,
        "torch_version": str(torch.__version__),
    }


def check_sparse_protocol(output_dir: Path, protocol: dict) -> None:
    """Create provenance once, refusing incompatible or unidentified outputs."""
    path = output_dir / "protocol.json"
    if path.exists():
        if json.loads(path.read_text()) != protocol:
            raise ValueError(f"Sparse probe protocol changed: {path}")
        return
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Sparse probe output has no protocol: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(protocol, indent=2) + "\n")


def save_pooled_split(root: Path, pooled: Tensor, labels: np.ndarray) -> dict:
    """Write separate float16 mean/max NPY arrays and aligned int64 labels.

    ``pooled`` has shape [images, 2 * concepts], with maximums first. Return
    shapes, dtypes, and file sizes for the cache completion manifest.
    """
    root.mkdir()
    arrays = {
        "mean": select_pooled_scores(pooled, "mean").numpy(),
        "max": select_pooled_scores(pooled, "max").numpy(),
        "labels": labels,
    }
    metadata = {}
    for name, array in arrays.items():
        path = root / f"{name}.npy"
        np.save(path, array, allow_pickle=False)
        metadata[name] = {
            "shape": list(array.shape),
            "dtype": str(array.dtype),
            "bytes": path.stat().st_size,
        }
    return metadata


def build_sparse_cache(
    sae: MatryoshkaBatchTopKSAE,
    datasets: tuple[ImageNetActivationDataset, ImageNetActivationDataset],
    args: argparse.Namespace,
) -> None:
    """Save frozen pooled codes once, publishing manifest.json only on success.

    Existing directories are never overwritten. Incomplete extraction output
    must be inspected and moved aside explicitly before another attempt.
    """
    train, val = datasets
    if train.manifest["preprocessing"] != val.manifest["preprocessing"]:
        raise ValueError("Training and validation preprocessing differs")
    root = args.pooled_cache_dir
    root.parent.mkdir(parents=True, exist_ok=True)
    required_bytes = sum(len(dataset) for dataset in datasets) * (4 * sae.dict_size + 8)
    if shutil.disk_usage(root.parent).free < required_bytes + 1024**3:
        raise OSError(f"Insufficient space for pooled cache: {root}")
    root.mkdir(exist_ok=False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    sae.float()
    protocol = sparse_protocol(args, sae)
    splits = {}
    for split, dataset in zip(("train", "val"), datasets, strict=True):
        pooled = precompute_sparse_scores(sae, dataset, torch.device(args.device))
        print(f"Writing pooled {split} vectors to {root / split}", flush=True)
        splits[split] = save_pooled_split(root / split, pooled, dataset.labels)
        del pooled
    manifest = {
        "format_version": 1,
        "complete": True,
        "protocol": protocol,
        "splits": splits,
    }
    temporary = root / "manifest.tmp"
    temporary.write_text(json.dumps(manifest, indent=2) + "\n")
    temporary.replace(root / "manifest.json")
    print(f"Pooled cache complete: {root}", flush=True)


def validate_pooled_cache(args: argparse.Namespace) -> dict:
    """Require a complete cache from the requested checkpoint and exact code."""
    manifest = json.loads((args.pooled_cache_dir / "manifest.json").read_text())
    if manifest["format_version"] != 1 or manifest["complete"] is not True:
        raise ValueError("Expected a complete version-1 pooled cache")
    protocol = manifest["protocol"]
    if protocol["concept_mode"] != "sparse" or protocol["use_threshold"] is not True:
        raise ValueError("Expected saved-threshold sparse concept codes")
    for split in ("train", "val"):
        if protocol[f"{split}_cache"] != str(
            getattr(args, f"{split}_activations_dir").resolve()
        ):
            raise ValueError(f"Pooled {split} cache uses different source activations")
    hashes = protocol["input_and_source_sha256"]
    expected_paths = (
        Path(__file__).resolve(),
        (args.sae_run_dir / "checkpoints/trainer_0/ae.pt").resolve(),
        (args.sae_run_dir / "checkpoints/trainer_0/config.json").resolve(),
    )
    if any(str(path) not in hashes for path in expected_paths):
        raise ValueError("Pooled cache belongs to a different checkpoint or script")
    for name, expected in hashes.items():
        with Path(name).open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"Pooled cache input/source changed: {name}")
    return manifest


def load_pooled_split(root: Path, metadata: dict, pooling: str) -> TensorDataset:
    """Load one split into CPU RAM, without retaining filesystem-backed tensors.

    Read only the requested blocks. For concatenation, preserve max-then-mean
    ordering. Features are float16 [images, concepts or twice concepts], with
    int64 labels. Copies and finite checks use bounded sequential chunks.
    """
    modes = ("max", "mean") if pooling == "mean_max" else (pooling,)
    if any(mode not in ("mean", "max") for mode in modes):
        raise ValueError(f"Unknown cached pooling: {pooling}")
    count, concepts = metadata["max"]["shape"]
    arrays = {}
    for name in (*modes, "labels"):
        path = root / f"{name}.npy"
        info = metadata[name]
        if path.stat().st_size != info["bytes"]:
            raise ValueError(f"Pooled cache file size differs: {path}")
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        shape = (count,) if name == "labels" else (count, concepts)
        dtype = np.dtype("int64" if name == "labels" else "float16")
        if (
            array.shape != shape
            or array.dtype != dtype
            or list(array.shape) != info["shape"]
            or str(array.dtype) != info["dtype"]
        ):
            raise ValueError(f"Pooled cache shape or dtype differs: {path}")
        arrays[name] = array
    features = torch.empty((count, concepts * len(modes)), dtype=torch.float16)
    for block, mode in enumerate(modes):
        for start in range(0, count, POOL_CHUNK_IMAGES):
            end = min(start + POOL_CHUNK_IMAGES, count)
            chunk = np.array(arrays[mode][start:end], copy=True)
            if not np.isfinite(chunk).all():
                raise ValueError(f"Nonfinite cached values in {root}/{mode} at {start}")
            features[start:end, block * concepts : (block + 1) * concepts] = (
                torch.from_numpy(chunk)
            )
    labels = np.array(arrays["labels"], copy=True)
    if np.any(labels < 0) or np.any(labels >= NUM_CLASSES):
        raise ValueError("Cached labels must be in [0, 999]")
    return TensorDataset(features, torch.from_numpy(labels))


def train_from_sparse_cache(args: argparse.Namespace) -> None:
    """Train one independent head without loading or evaluating the SAE."""
    manifest = validate_pooled_cache(args)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    protocol = {
        **manifest["protocol"],
        "pooling": args.pooling,
        "pooled_cache": str(args.pooled_cache_dir.resolve()),
        "learning_rate": args.learning_rate,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "probe_seed": args.seed,
    }
    with (args.pooled_cache_dir / "manifest.json").open("rb") as stream:
        protocol["pooled_manifest_sha256"] = hashlib.file_digest(
            stream, "sha256"
        ).hexdigest()
    output_dir = (
        args.sae_run_dir / "evaluation/classification/sparse_threshold" / args.pooling
    )
    check_sparse_protocol(output_dir, protocol)
    datasets = tuple(
        load_pooled_split(
            args.pooled_cache_dir / split, manifest["splits"][split], args.pooling
        )
        for split in ("train", "val")
    )
    print(
        f"Loaded {args.pooling} pooled scores into RAM; training head only", flush=True
    )
    train_sparse_head(args, datasets, output_dir)


def train_sparse_head(
    args: argparse.Namespace,
    datasets: tuple[TensorDataset, TensorDataset],
    output_dir: Path,
) -> None:
    """Fit or resume one pooled head, saving final-epoch top-1 and weights.

    Each epoch uses an explicit shuffle seed, making epoch-boundary resume
    independent of previously trained pooling heads. Only the head is trained.
    """
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    num_features = datasets[0].tensors[0].shape[1]
    probe = PooledConceptProbe(num_features, NUM_CLASSES).to(device)
    optimizer = torch.optim.Adam(probe.parameters(), lr=args.learning_rate)
    checkpoint_path = output_dir / "checkpoint.pt"
    history = []
    if checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
        if checkpoint["pooling"] != output_dir.name:
            raise ValueError(
                "Sparse checkpoint pooling does not match output directory"
            )
        probe.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        history = checkpoint["history"]
        if len(history) != checkpoint["completed_epoch"]:
            raise ValueError("Sparse checkpoint history does not match its epoch")
    train_loader = DataLoader(
        datasets[0],
        batch_size=args.batch_size,
        shuffle=True,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        datasets[1],
        batch_size=args.batch_size,
        shuffle=False,
        pin_memory=device.type == "cuda",
    )
    for epoch in range(len(history) + 1, args.epochs + 1):
        torch.manual_seed(args.seed + epoch)
        train_loss, train_accuracy = run_epoch(
            probe,
            None,
            train_loader,
            device,
            optimizer,
            f"{output_dir.name} epoch {epoch}/{args.epochs} train",
        )
        val_loss, val_accuracy = run_epoch(
            probe,
            None,
            val_loader,
            device,
            None,
            f"{output_dir.name} epoch {epoch}/{args.epochs} val",
        )
        metrics = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
        }
        history.append(metrics)
        print(json.dumps({"pooling": output_dir.name, **metrics}), flush=True)
        num_concepts = (
            num_features // 2 if output_dir.name == "mean_max" else num_features
        )
        save_training_checkpoint(
            checkpoint_path,
            probe,
            optimizer,
            output_dir.name,
            num_concepts,
            epoch,
            history,
        )
        save_metrics(output_dir / "metrics.json", history)
    save_metrics(output_dir / "metrics.json", history)
    torch.save(
        {
            "pooling": output_dir.name,
            "concept_mode": "sparse",
            "num_features": num_features,
            "num_classes": NUM_CLASSES,
            "model_state_dict": probe.state_dict(),
            "completed_epoch": len(history),
        },
        output_dir / "probe.pt",
    )


def run_sparse_probes(
    sae: MatryoshkaBatchTopKSAE,
    datasets: tuple[ImageNetActivationDataset, ImageNetActivationDataset],
    args: argparse.Namespace,
) -> None:
    """Share one frozen-code extraction across the requested pooling heads."""
    train_dataset, val_dataset = datasets
    if train_dataset.manifest["preprocessing"] != val_dataset.manifest["preprocessing"]:
        raise ValueError("Training and validation preprocessing differs")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    sae.float()
    poolings = SPARSE_POOLINGS if args.pooling == "all" else (args.pooling,)
    output_root = args.sae_run_dir / "evaluation/classification/sparse_threshold"
    protocol = sparse_protocol(args, sae)
    for pooling in poolings:
        check_sparse_protocol(output_root / pooling, {**protocol, "pooling": pooling})
    device = torch.device(args.device)
    train_pooled = precompute_sparse_scores(sae, train_dataset, device)
    val_pooled = precompute_sparse_scores(sae, val_dataset, device)
    for pooling in poolings:
        pooled_datasets = (
            TensorDataset(
                select_pooled_scores(train_pooled, pooling),
                torch.from_numpy(train_dataset.labels),
            ),
            TensorDataset(
                select_pooled_scores(val_pooled, pooling),
                torch.from_numpy(val_dataset.labels),
            ),
        )
        train_sparse_head(args, pooled_datasets, output_root / pooling)


def parse_args() -> argparse.Namespace:
    """Parse the minimal paths and training hyperparameters."""
    parser = argparse.ArgumentParser(
        description="Train an ImageNet probe on frozen SAE concept scores."
    )
    parser.add_argument("--sae-run-dir", type=Path, required=True)
    parser.add_argument("--train-activations-dir", type=Path, required=True)
    parser.add_argument("--val-activations-dir", type=Path, required=True)
    parser.add_argument("--concept-mode", choices=("sparse",), default="sparse")
    parser.add_argument("--stage", choices=("run", "cache", "train"), default="run")
    parser.add_argument("--pooled-cache-dir", type=Path)
    parser.add_argument(
        "--pooling",
        choices=(*SPARSE_POOLINGS, "all"),
        default="all",
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    allowed = (*SPARSE_POOLINGS, "all")
    if args.pooling not in allowed:
        parser.error(f"{args.concept_mode} mode requires --pooling in {allowed}")
    if (
        args.batch_size < 1
        or not math.isfinite(args.learning_rate)
        or args.learning_rate <= 0
    ):
        parser.error("batch-size and learning-rate must be positive")
    if args.stage != "run":
        if args.concept_mode != "sparse" or args.pooled_cache_dir is None:
            parser.error(
                "cache/train stages require sparse mode and --pooled-cache-dir"
            )
        if args.stage == "cache" and args.pooling != "all":
            parser.error("cache stage requires --pooling all")
        if args.stage == "train" and args.pooling not in SPARSE_POOLINGS:
            parser.error("train stage requires one pooling: mean, max, or mean_max")
    elif args.pooled_cache_dir is not None:
        parser.error("--pooled-cache-dir is only used with cache/train stages")
    return args


def main() -> None:
    """Load ImageNet activations and an SAE, then train and save the probe."""
    args = parse_args()
    if args.epochs < 1:
        raise ValueError("epochs must be positive")
    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    if args.stage == "train":
        train_from_sparse_cache(args)
        return

    train_dataset = ImageNetActivationDataset(args.train_activations_dir, "train")
    val_dataset = ImageNetActivationDataset(args.val_activations_dir, "val")
    if train_dataset.manifest["model_name"] != val_dataset.manifest["model_name"]:
        raise ValueError("Training and validation caches use different image encoders")
    if train_dataset.manifest["class_names"] != val_dataset.manifest["class_names"]:
        raise ValueError("Training and validation caches use different class ordering")

    sae_checkpoint_path = args.sae_run_dir / "checkpoints/trainer_0/ae.pt"
    trainer_config_path = args.sae_run_dir / "checkpoints/trainer_0/config.json"
    if not sae_checkpoint_path.is_file():
        raise FileNotFoundError(f"SAE checkpoint not found: {sae_checkpoint_path}")
    if not trainer_config_path.is_file():
        raise FileNotFoundError(f"SAE trainer config not found: {trainer_config_path}")
    with trainer_config_path.open("r", encoding="utf-8") as config_file:
        trainer_config = json.load(config_file)["trainer"]
    if trainer_config["lm_name"] != train_dataset.manifest["model_name"]:
        raise ValueError("ImageNet activations use a different encoder than the SAE")

    sae = MatryoshkaBatchTopKSAE.from_pretrained(
        sae_checkpoint_path,
        device=str(device),
    ).eval()
    sae.requires_grad_(False)
    if train_dataset.features.shape[-1] != sae.activation_dim:
        raise ValueError("ImageNet activation dimension does not match the SAE")

    if args.concept_mode == "sparse":
        if args.stage == "cache":
            build_sparse_cache(sae, (train_dataset, val_dataset), args)
        else:
            run_sparse_probes(sae, (train_dataset, val_dataset), args)
        return


if __name__ == "__main__":
    main()
