"""Train matched ImageNet linear heads on original and reconstructed patches.

``prepare`` freezes the twelve paper checkpoints and cache metadata. ``run``
trains the original head (index 0) or one reconstruction head (indices 1-12).
Each SAE run also evaluates the frozen original head on its reconstructions.
``summarize`` aggregates complete four-seed groups. See RECONSTRUCTION_PROBE.md.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import inspect
from pathlib import Path
import shutil
from statistics import mean, stdev

import numpy as np
import torch
from torch import Tensor, nn
from tqdm import tqdm

from scripts.evaluation.classification import probe_utils as shared
from scripts.evaluation.classification.train_linear_probe import (
    ImageNetActivationDataset,
)

TRAIN_IMAGES = 1_281_167
FEATURE_DIM = 512
PROTOCOLS = ("shared_head", "separate_head")


@dataclass(frozen=True)
class TrainingSettings:
    """One fixed training recipe shared by all thirteen classifiers."""

    epochs: int = 50
    learning_rate: float = 1e-3
    batch_size: int = 4096
    seed: int = 42

    def __post_init__(self) -> None:
        if self.epochs < 1 or self.batch_size < 1 or self.learning_rate <= 0:
            raise ValueError("Epochs, batch size, and learning rate must be positive")


@dataclass(frozen=True)
class PooledSplit:
    """Float32 unit image vectors [N,D] and int64 ImageNet labels [N]."""

    features: Tensor
    labels: Tensor

    def to(self, device: str) -> PooledSplit:
        """Move the compact split to one device for repeated head training."""
        return PooledSplit(self.features.to(device), self.labels.to(device))


@torch.no_grad()
def pool_split(
    cache: ImageNetActivationDataset, sae: nn.Module | None, device: str
) -> PooledSplit:
    """Read patches sequentially once, reconstruct if requested, then mean/L2 pool.

    BatchTopK sees fixed batches of 1024 images in cache order, including the
    final short batch. Pooling never occurs before the SAE. Only the resulting
    [N,512] float32 vectors are retained in RAM, not patch tensors or latents.
    """
    pooled = torch.empty((len(cache), cache.features.shape[-1]), dtype=torch.float32)
    for start in tqdm(range(0, len(cache), shared.SAE_BATCH_SIZE), desc="Pooling"):
        stop = min(start + shared.SAE_BATCH_SIZE, len(cache))
        patches = (
            torch.from_numpy(np.array(cache.features[start:stop])).to(device).float()
        )
        if sae is not None:
            patches = shared.reconstruct(sae, patches)
        pooled[start:stop] = shared.normalized_rows(patches.mean(dim=1)).cpu()
    return PooledSplit(pooled, torch.from_numpy(cache.labels.copy()))


def initialize_head(dimension: int, seed: int, device: str) -> nn.Linear:
    """Create a single affine classifier, with identical initialization per run."""
    torch.manual_seed(seed)
    return nn.Linear(dimension, shared.CLASS_COUNT, bias=True).to(device)


@torch.no_grad()
def predict(head: nn.Linear, split: PooledSplit, batch_size: int) -> dict:
    """Evaluate every image, weighting loss by image count rather than batches."""
    head.eval()
    predictions = []
    loss_sum = 0.0
    for start in range(0, len(split.labels), batch_size):
        stop = start + batch_size
        logits = head(split.features[start:stop])
        if not torch.isfinite(logits).all():
            raise ValueError("Classifier produced nonfinite logits")
        loss_sum += nn.functional.cross_entropy(
            logits, split.labels[start:stop], reduction="sum"
        ).item()
        predictions.append(logits.topk(5, dim=1).indices.cpu().numpy())
    top5 = np.concatenate(predictions)
    labels = split.labels.cpu().numpy()
    return {
        "top5_indices": top5,
        "metrics": {
            **shared.classification_scores(top5, labels),
            "cross_entropy": loss_sum / len(labels),
        },
    }


def fit_head(
    splits: dict[str, PooledSplit], settings: TrainingSettings, output: Path
) -> nn.Linear:
    """Fit only the head and save each epoch plus the final, not best-val, head.

    The same initialization and shuffle seed isolate variation in SAE seeds.
    Validation is read-only and is never used for early stopping or selection.
    Epoch checkpoints permit inspection, not automatic partial-run recovery.
    """
    train = splits["train"]
    device = str(train.features.device)
    head = initialize_head(train.features.shape[1], settings.seed, device)
    optimizer = torch.optim.Adam(head.parameters(), lr=settings.learning_rate)
    generator = torch.Generator(device=device).manual_seed(settings.seed)
    history = []
    for epoch in range(1, settings.epochs + 1):
        head.train()
        order = torch.randperm(len(train.labels), generator=generator, device=device)
        loss_sum, correct = 0.0, 0
        for start in range(0, len(order), settings.batch_size):
            indices = order[start : start + settings.batch_size]
            logits = head(train.features[indices])
            labels = train.labels[indices]
            loss = nn.functional.cross_entropy(logits, labels)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(indices)
            correct += (logits.argmax(dim=1) == labels).sum().item()
        validation = predict(head, splits["val"], settings.batch_size)["metrics"]
        row = {
            "epoch": epoch,
            "train_loss": loss_sum / len(order),
            "train_top1": correct / len(order),
            "val_loss": validation["cross_entropy"],
            "val_top1": validation["top1"],
            "val_top5": validation["top5"],
        }
        history.append(row)
        print(row, flush=True)
        shared.write_json(output / f"epoch_{epoch:03d}.json", row)
        temporary = output / "checkpoint.tmp"
        torch.save(
            {
                "epoch": epoch,
                "head": head.state_dict(),
                "optimizer": optimizer.state_dict(),
                "history": history,
                "settings": asdict(settings),
            },
            temporary,
        )
        temporary.replace(output / "checkpoint_latest.pt")
    shared.write_json(output / "history.json", {"epochs": history})
    torch.save(
        {
            "head": {k: v.cpu() for k, v in head.state_dict().items()},
            "settings": asdict(settings),
        },
        output / "head.pt",
    )
    return head.eval().requires_grad_(False)


def validate_train_cache(cache: ImageNetActivationDataset, classes: list[str]) -> None:
    """Check full training coverage, feature geometry, and canonical label order."""
    if cache.features.shape != (TRAIN_IMAGES, 196, FEATURE_DIM):
        raise ValueError("Expected all 1,281,167 ImageNet training images")
    if (
        cache.manifest["model_name"] != shared.MODEL_NAME
        or cache.manifest["class_names"] != classes
    ):
        raise ValueError("Training model or class ordering differs from validation")
    if len(np.unique(cache.labels)) != shared.CLASS_COUNT:
        raise ValueError("Training cache is missing ImageNet classes")
    samples = shared.read_json(cache.root / cache.manifest["files"]["samples"])
    if any(Path(s["relative_path"]).parts[0] != classes[s["label"]] for s in samples):
        raise ValueError("Training labels disagree with their synset directories")


def prepare(args: argparse.Namespace) -> None:
    """Validate existing caches and freeze settings, checkpoints, and code hashes."""
    root = args.study_dir.resolve()
    if root.exists():
        raise FileExistsError(root)
    settings = TrainingSettings(
        args.epochs, args.learning_rate, args.batch_size, args.probe_seed
    )
    caches = {
        split: ImageNetActivationDataset(getattr(args, f"{split}_cache"), split)
        for split in ("train", "val")
    }
    shared.validate_cache(caches["val"], shared.read_json(args.class_index))
    validate_train_cache(caches["train"], caches["val"].manifest["class_names"])
    if (
        caches["train"].manifest["preprocessing"]
        != caches["val"].manifest["preprocessing"]
    ):
        raise ValueError("Train and validation preprocessing differs")
    models = [
        shared.validate_model(row)
        for row in shared.read_json(args.paper_snapshot)["models"]
    ]
    expected = {(family, seed) for family in shared.FAMILIES for seed in shared.SEEDS}
    if len(models) != 12 or {(r["family"], r["seed"]) for r in models} != expected:
        raise ValueError("Expected all twelve paper models, seeds 42-45")
    sources = {
        "probe": Path(__file__),
        "helpers": Path(shared.__file__),
        "cache_loader": Path(inspect.getfile(ImageNetActivationDataset)),
        "sae": Path(inspect.getfile(shared.MatryoshkaBatchTopKSAE)),
    }
    study = {
        "models": models,
        "training": asdict(settings),
        "caches": {
            split: {
                "path": str(cache.root.resolve()),
                "shape": list(cache.features.shape),
                "manifest_sha256": shared.sha256(cache.root / "manifest.json"),
                "samples_sha256": shared.sha256(
                    cache.root / cache.manifest["files"]["samples"]
                ),
            }
            for split, cache in caches.items()
        },
        "sources": {
            name: {"path": str(path.resolve()), "sha256": shared.sha256(path)}
            for name, path in sources.items()
        },
        "paper_snapshot_sha256": shared.sha256(args.paper_snapshot),
        "pooling": "reconstruct_patches_then_mean_then_l2",
        "sae_batch_size": shared.SAE_BATCH_SIZE,
        "use_threshold": False,
        "patch_order": "cache_order",
        "full_dictionary": True,
        "residual_addback": False,
        "dtype": "float32",
        "augmentation": "none_cached_center_crop",
        "optimizer": "Adam",
        "weight_decay": 0,
        "head_bias": True,
        "checkpoint_selection": "final_epoch",
        "torch_version": torch.__version__,
    }
    root.mkdir(parents=True)
    for name, source in sources.items():
        shutil.copy2(source, root / f"source_{name}.py")
    shutil.copy2(args.paper_snapshot, root / "paper_snapshot.json")
    shared.write_json(root / "study.json", study)
    print(f"Prepared 13 matched probes: {root}", flush=True)


def load_caches(study: dict) -> dict[str, ImageNetActivationDataset]:
    """Reject edited code or cache metadata before running the frozen study."""
    for source in study["sources"].values():
        if shared.sha256(Path(source["path"])) != source["sha256"]:
            raise ValueError(f"Code changed since preparation: {source['path']}")
    caches = {}
    for split, metadata in study["caches"].items():
        root = Path(metadata["path"])
        for filename, key in (
            ("manifest.json", "manifest_sha256"),
            ("samples.json", "samples_sha256"),
        ):
            if shared.sha256(root / filename) != metadata[key]:
                raise ValueError(f"Cache metadata changed: {root / filename}")
        caches[split] = ImageNetActivationDataset(root, split)
    return caches


def load_original_head(root: Path, device: str) -> nn.Linear:
    """Load the completed original-feature head, never retrain it on SAE inputs."""
    report = shared.read_json(root / "original/metrics.json")
    path = root / "original/head.pt"
    if (
        report["study_sha256"] != shared.sha256(root / "study.json")
        or shared.sha256(path) != report["head_sha256"]
    ):
        raise ValueError("Original head does not match the frozen study")
    head = nn.Linear(FEATURE_DIM, shared.CLASS_COUNT, bias=True).to(device)
    head.load_state_dict(
        torch.load(path, map_location=device, weights_only=True)["head"]
    )
    return head.eval().requires_grad_(False)


def run(args: argparse.Namespace) -> None:
    """Train one head and score shared/separate readouts on the same val vectors."""
    root = args.study_dir.resolve()
    study = shared.read_json(root / "study.json")
    record = None if args.index == 0 else study["models"][args.index - 1]
    name = "original" if record is None else f"{record['family']}_seed{record['seed']}"
    output = root / name
    if output.exists():
        raise FileExistsError(output)
    original_head = None if record is None else load_original_head(root, args.device)
    caches = load_caches(study)
    sae = None if record is None else shared.load_sae(record, args.device)
    threshold = None if sae is None else sae.threshold.clone()
    output.mkdir()
    pooled = {
        split: pool_split(cache, sae, args.device) for split, cache in caches.items()
    }
    if sae is not None:
        torch.testing.assert_close(sae.threshold, threshold, rtol=0, atol=0)
    del sae, caches
    pooled = {split: values.to(args.device) for split, values in pooled.items()}
    settings = TrainingSettings(**study["training"])
    head = fit_head(pooled, settings, output)
    results = {"separate_head": predict(head, pooled["val"], settings.batch_size)}
    results["shared_head"] = (
        results["separate_head"]
        if original_head is None
        else predict(original_head, pooled["val"], settings.batch_size)
    )
    report = {
        "study_sha256": shared.sha256(root / "study.json"),
        "head_sha256": shared.sha256(output / "head.pt"),
        "family": "original" if record is None else record["family"],
        "seed": None if record is None else record["seed"],
        "checkpoint_sha256": None if record is None else record["checkpoint_sha256"],
        "shared_head_sha256": shared.sha256(root / "original/head.pt"),
        "training": asdict(settings),
        **{key: result["metrics"] for key, result in results.items()},
    }
    np.savez_compressed(
        output / "predictions.npz",
        labels=pooled["val"].labels.cpu().numpy(),
        **{key: result["top5_indices"] for key, result in results.items()},
    )
    shared.write_json(output / "metrics.json", report)
    print(
        f"Completed {name}: "
        + str(
            {
                k: (v["metrics"]["top1"], v["metrics"]["top5"])
                for k, v in results.items()
            }
        ),
        flush=True,
    )


def aggregate(reports: list[dict]) -> dict:
    """Report mean/sample SD only when all four SAE seeds are complete."""
    if len(reports) != 4 or {r["seed"] for r in reports} != shared.SEEDS:
        return {"status": "BEING COMPUTED", "seeds": sorted(r["seed"] for r in reports)}
    return {
        "status": "complete",
        **{
            protocol: {
                metric: {
                    "mean": mean(r[protocol][metric] for r in reports),
                    "sample_std": stdev(r[protocol][metric] for r in reports),
                }
                for metric in ("top1", "top5")
            }
            for protocol in PROTOCOLS
        },
    }


def summarize(args: argparse.Namespace) -> None:
    """Write both protocol tables, rejecting mixed study or checkpoint results."""
    root = args.study_dir.resolve()
    study = shared.read_json(root / "study.json")
    original = shared.read_json(root / "original/metrics.json")
    study_hash = shared.sha256(root / "study.json")
    if original["study_sha256"] != study_hash:
        raise ValueError("Original head belongs to a different study")
    summary = {"study_sha256": study_hash, "original": original, "families": {}}
    lines = [
        "# ImageNet Reconstruction Probes",
        "",
        "Top-1 and Top-5 percentages. SAE results: mean +/- sample SD over four SAE seeds.",
        "All heads use the same classifier seed. Final-epoch scores, not best-validation scores.",
        "",
        "| Representation | Shared head Top-1 | Shared head Top-5 | Separate head Top-1 | Separate head Top-5 |",
        "| --- | --- | --- | --- | --- |",
    ]
    cells = [f"{100 * original[p][m]:.2f}" for p in PROTOCOLS for m in ("top1", "top5")]
    lines.append(f"| Original CLIP patches | {' | '.join(cells)} |")
    for family, label in shared.FAMILIES.items():
        reports = []
        for record in study["models"]:
            if record["family"] != family:
                continue
            path = root / f"{family}_seed{record['seed']}" / "metrics.json"
            if not path.exists():
                continue
            report = shared.read_json(path)
            if (
                report["study_sha256"] != study_hash
                or report["family"] != family
                or report["seed"] != record["seed"]
                or report["checkpoint_sha256"] != record["checkpoint_sha256"]
                or report["shared_head_sha256"] != original["head_sha256"]
                or any(report[p]["num_images"] != shared.IMAGE_COUNT for p in PROTOCOLS)
            ):
                raise ValueError(f"Result protocol mismatch: {path}")
            reports.append(report)
        summary["families"][family] = result = aggregate(reports)
        cells = ["BEING COMPUTED"] * 4
        if result["status"] == "complete":
            cells = [
                f"{100 * result[p][m]['mean']:.2f} +/- {100 * result[p][m]['sample_std']:.2f}"
                for p in PROTOCOLS
                for m in ("top1", "top5")
            ]
        lines.append(f"| {label} | {' | '.join(cells)} |")
    shared.write_json(root / args.summary_name, summary)
    with (root / Path(args.summary_name).with_suffix(".md")).open("x") as stream:
        stream.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    """Dispatch preparation, one training run, or CPU-only aggregation."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    for name, action in (("prepare", prepare), ("run", run), ("summarize", summarize)):
        command = commands.add_parser(name)
        command.add_argument("--study-dir", type=Path, required=True)
        command.set_defaults(action=action)
        if name == "prepare":
            for flag in ("paper-snapshot", "train-cache", "val-cache", "class-index"):
                command.add_argument(f"--{flag}", type=Path, required=True)
            command.add_argument("--epochs", type=int, default=50)
            command.add_argument("--learning-rate", type=float, default=1e-3)
            command.add_argument("--batch-size", type=int, default=4096)
            command.add_argument("--probe-seed", type=int, default=42)
        elif name == "run":
            command.add_argument("--index", type=int, choices=range(13), required=True)
            command.add_argument("--device", default="cuda")
        else:
            command.add_argument("--summary-name", default="summary.json")
    args = parser.parse_args()
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    args.action(args)


if __name__ == "__main__":
    main()
