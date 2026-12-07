"""Train visual-only linear segmentation heads on COCO-Stuff.

Use ``prepare``, ``run --index 0``, then ``run --index 1`` through ``12``.
The original-feature head is frozen and transferred to every SAE, alongside
separately trained reconstruction heads. ``summarize`` requires all four
seeds before reporting a family mean. See DEVELOPMENT.md for commands.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean, stdev

import torch
from mmengine.config import ConfigDict
from mmengine.device import get_device
from mmengine.evaluator import Evaluator
from mmengine.optim import OptimWrapper
from mmengine.registry import init_default_scope
from mmengine.runner import Runner
from mmseg.models import EncoderDecoder
from omegaconf import OmegaConf
from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

from scripts.evaluation.classification import probe_utils as shared
from scripts.evaluation.segmentation.dataset_config import build_dataset_config
from spatial_sae.evaluation.segmentation import linear_probe as components

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CLASS_COUNT = 171
FEATURE_DIM = 512
SPLIT_COUNTS = {"train2017": 118_287, "val2017": 5_000}
DEFAULT_DATA = Path("datasets/coco_stuff164k")
DEFAULT_MODELS = (
    PROJECT_ROOT / "outputs/imagenet_concept_probe/paper_sparse_seeds/models.json"
)
PROTOCOLS = ("shared_head", "separate_head")
METRICS = ("mean_iou", "mean_boundary_iou")


@dataclass(frozen=True)
class ProbeSettings:
    """Matched head-training settings, not SAE training hyperparameters."""

    epochs: int = 20
    batch_size: int = 8
    learning_rate: float = 0.001
    seed: int = 42
    crop_size: int = 448
    stride: int = 224

    def __post_init__(self) -> None:
        if self.epochs < 1 or self.batch_size < 1 or self.learning_rate <= 0:
            raise ValueError("Positive epochs, batch size, and learning rate required")
        if (
            self.crop_size % 16
            or not 0 < self.stride <= self.crop_size
            or self.stride % 16
        ):
            raise ValueError(
                "Crop/stride must align to CLIP patches and cover the image"
            )


def paper_models(snapshot: Path) -> list[dict]:
    """Select and validate exactly the twelve main-paper SAE checkpoints."""
    records = [
        row
        for row in shared.read_json(snapshot)["models"]
        if row["family"] in shared.FAMILIES
    ]
    shared.validate_study_models(records)
    models = []
    for record in sorted(
        records,
        key=lambda row: (list(shared.FAMILIES).index(row["family"]), row["seed"]),
    ):
        validated = shared.validate_model(record)
        if validated["checkpoint_sha256"] != record["checkpoint_sha256"]:
            raise ValueError(
                f"Checkpoint differs from paper snapshot: {record['checkpoint']}"
            )
        models.append(validated)
    return models


def split_names(root: Path, split: str) -> list[str]:
    """Check complete mapped-mask/image pairing without accepting raw label IDs."""
    masks = root / "annotations" / split
    images = root / "images" / split
    names = sorted(
        path.name.removesuffix("_labelTrainIds.png")
        for path in masks.glob("*_labelTrainIds.png")
    )
    if len(names) != SPLIT_COUNTS[split] or any(
        len(name) != 12 or not name.isdigit() for name in names
    ):
        raise ValueError(f"Expected {SPLIT_COUNTS[split]} canonical masks in {masks}")
    image_names = {path.stem for path in images.glob("*.jpg")}
    if set(names) != image_names:
        raise ValueError(f"Image/mask split mismatch: {split}")
    return names


def source_paths() -> list[Path]:
    """List source and dataset-contract files frozen into each study."""
    return [
        Path(__file__),
        Path(components.__file__),
        Path(shared.__file__),
        Path(__file__).with_name("dataset_config.py"),
        PROJECT_ROOT / "config/segmentation_dataset/coco_stuff164k.yaml",
    ]


def prepare(args: argparse.Namespace) -> None:
    """Validate data/models and save an immutable study without training."""
    root = args.study_dir.resolve()
    if root.exists():
        raise FileExistsError(root)
    settings = ProbeSettings(args.epochs, args.batch_size, args.learning_rate)
    names = {split: split_names(args.dataset_root, split) for split in SPLIT_COUNTS}
    if set(names["train2017"]) & set(names["val2017"]):
        raise ValueError("Training and validation image IDs overlap")
    if args.smoke_images < 0:
        raise ValueError("smoke-images must be nonnegative")
    if args.smoke_images:
        names = {split: values[: args.smoke_images] for split, values in names.items()}
    models = paper_models(args.paper_snapshot)
    processor = CLIPImageProcessor.from_pretrained(
        shared.MODEL_NAME, revision=shared.CLIP_REVISION
    )
    classes = (
        (PROJECT_ROOT / "config/segmentation_dataset/classes/coco_stuff164k.txt")
        .read_text()
        .splitlines()
    )
    if len(classes) != CLASS_COUNT:
        raise ValueError("Expected the existing 171-class COCO-Stuff vocabulary")
    study = {
        "purpose": "smoke_test" if args.smoke_images else "full_evaluation",
        "models": models,
        "training": asdict(settings),
        "dataset_root": str(args.dataset_root.resolve()),
        "classes": classes,
        "clip_model": shared.MODEL_NAME,
        "clip_revision": shared.CLIP_REVISION,
        "image_mean": processor.image_mean,
        "image_std": processor.image_std,
        "text_encoder_used": False,
        "teacher_used": False,
        "use_threshold": True,
        "full_dictionary": True,
        "residual_addback": False,
        "feature_normalization": "none_after_visual_projection_or_reconstruction",
        "head": "affine_1x1_conv_with_bias_no_hidden_layers",
        "optimizer": "Adam",
        "checkpoint_selection": "final_epoch",
        "boundary_ratio": components.BOUNDARY_RATIO,
        "boundary_ignore_policy": "exclude_ignore_pixels_and_their_boundary_width_neighborhood",
        "sources": {
            str(path.resolve()): shared.sha256(path) for path in source_paths()
        },
        "paper_snapshot_sha256": shared.sha256(args.paper_snapshot),
        "torch_version": str(torch.__version__),
    }
    root.mkdir(parents=True)
    study["splits"] = {}
    for split, values in names.items():
        path = root / f"{split}.txt"
        path.write_text("\n".join(values) + "\n")
        study["splits"][split] = {
            "path": str(path),
            "sha256": shared.sha256(path),
            "count": len(values),
        }
    shared.write_json(root / "study.json", study)
    print(
        f"Prepared {study['purpose']}: original CLIP + {len(models)} SAE probes at {root}"
    )


def load_study(root: Path) -> dict:
    """Reject source or split changes rather than silently mixing protocols."""
    study = shared.read_json(root / "study.json")
    for path, digest in study["sources"].items():
        if shared.sha256(Path(path)) != digest:
            raise ValueError(f"Study source changed: {path}")
    for split in study["splits"].values():
        if shared.sha256(Path(split["path"])) != split["sha256"]:
            raise ValueError("Study split list changed")
    return study


def dataset_config(study: dict, split: str) -> dict:
    """Reuse the existing COCO mapping and validation geometry, with train crops."""
    cfg = OmegaConf.load(
        PROJECT_ROOT / "config/segmentation_dataset/coco_stuff164k.yaml"
    )
    cfg.data_root = study["dataset_root"]
    cfg.image_path = f"images/{split}"
    cfg.mask_path = f"annotations/{split}"
    cfg.annotation_file = study["splits"][split]["path"]
    config = build_dataset_config(cfg)
    if split == "train2017":
        size = study["training"]["crop_size"]
        config["pipeline"] = [
            {"type": "LoadImageFromFile"},
            {"type": "LoadAnnotations"},
            {"type": "Resize", "scale": tuple(cfg.resize_scale), "keep_ratio": True},
            {"type": "RandomCrop", "crop_size": (size, size)},
            {"type": "RandomFlip", "prob": 0.5, "direction": "horizontal"},
            {"type": "PackSegInputs"},
        ]
    return config


def build_model(study: dict, record: dict | None) -> EncoderDecoder:
    """Build only the CLIP vision tower, optional frozen SAE, and affine head."""
    init_default_scope("mmseg")
    torch.manual_seed(study["training"]["seed"])
    encoder = CLIPVisionModelWithProjection.from_pretrained(
        study["clip_model"],
        revision=study["clip_revision"],
    )
    sae = None if record is None else shared.load_sae(record, "cpu")
    settings = study["training"]
    size = settings["crop_size"]
    model = EncoderDecoder(
        backbone={"type": "FrozenClipPatchBackbone", "encoder": encoder, "sae": sae},
        decode_head={
            "type": "FCNHead",
            "in_channels": FEATURE_DIM,
            "channels": FEATURE_DIM,
            "num_classes": CLASS_COUNT,
            "num_convs": 0,
            "concat_input": False,
            "dropout_ratio": 0,
            "norm_cfg": None,
            "align_corners": False,
            "loss_decode": {
                "type": "CrossEntropyLoss",
                "use_sigmoid": False,
                "avg_non_ignore": True,
                "loss_weight": 1.0,
            },
        },
        data_preprocessor={
            "type": "SegDataPreProcessor",
            "bgr_to_rgb": True,
            "mean": [255 * value for value in study["image_mean"]],
            "std": [255 * value for value in study["image_std"]],
            "size": (size, size),
            "pad_val": 0,
            "seg_pad_val": components.IGNORE_LABEL,
            "test_cfg": {"size_divisor": 16},
        },
        train_cfg=ConfigDict(),
        test_cfg=ConfigDict(
            mode="slide",
            crop_size=(size, size),
            stride=(settings["stride"], settings["stride"]),
        ),
    )
    trainable = {
        name for name, parameter in model.named_parameters() if parameter.requires_grad
    }
    if trainable != {"decode_head.conv_seg.weight", "decode_head.conv_seg.bias"}:
        raise ValueError(f"Expected only an affine head to train, got {trainable}")
    return model


def build_runner(
    model: EncoderDecoder, study: dict, options: argparse.Namespace
) -> Runner:
    """Configure MMSeg training and original-resolution final evaluation."""
    training = study["training"]
    common = {"num_workers": options.workers, "persistent_workers": False}
    metric = components.SemanticProbeMetric(CLASS_COUNT, study["boundary_ratio"])
    model = model.to(get_device())
    # Avoid MMEngine's signature inspection of PyTorch 2.9's wrapped Adam.
    optimizer = torch.optim.Adam(
        model.decode_head.parameters(), lr=training["learning_rate"], weight_decay=0
    )
    return Runner(
        model=model,
        work_dir=str(options.output),
        train_dataloader={
            **common,
            "batch_size": training["batch_size"],
            "sampler": {"type": "DefaultSampler", "shuffle": True},
            "dataset": dataset_config(study, "train2017"),
        },
        test_dataloader={
            **common,
            "batch_size": 1,
            "sampler": {"type": "DefaultSampler", "shuffle": False},
            "dataset": dataset_config(study, "val2017"),
        },
        train_cfg={"type": "EpochBasedTrainLoop", "max_epochs": training["epochs"]},
        optim_wrapper=OptimWrapper(optimizer),
        test_cfg={"type": "TestLoop"},
        test_evaluator=Evaluator(metric),
        default_scope="mmseg",
        randomness={"seed": training["seed"], "diff_rank_seed": False},
        default_hooks={
            "checkpoint": None,
            "logger": {"type": "LoggerHook", "interval": 50},
        },
        env_cfg={"mp_cfg": {"mp_start_method": "fork", "opencv_num_threads": 0}},
    )


def original_head(root: Path) -> tuple[dict, str]:
    """Load the completed original head with matching study and weight hashes."""
    report = shared.read_json(root / "original/metrics.json")
    path = root / "original/head.pt"
    digest = shared.sha256(path)
    if (
        report["study_sha256"] != shared.sha256(root / "study.json")
        or digest != report["head_sha256"]
    ):
        raise ValueError("Original head does not belong to this study")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    return saved["head"], digest


def run(args: argparse.Namespace) -> None:
    """Train one final-epoch head, then evaluate separate and transferred heads."""
    root = args.study_dir.resolve()
    study = load_study(root)
    if not 0 <= args.index <= len(study["models"]) or args.workers < 0:
        raise ValueError("Index must be 0..12 and workers nonnegative")
    record = None if args.index == 0 else study["models"][args.index - 1]
    name = "original" if record is None else f"{record['family']}_seed{record['seed']}"
    output = root / name
    if output.exists():
        raise FileExistsError(output)
    reference = None if record is None else original_head(root)
    model = build_model(study, record)
    output.mkdir()
    options = argparse.Namespace(output=output, workers=args.workers)
    runner = build_runner(model, study, options)
    runner.train()
    model = runner.model
    head_path = output / "head.pt"
    torch.save(
        {
            "head": {
                key: value.cpu()
                for key, value in model.decode_head.state_dict().items()
            },
            "epoch": runner.epoch,
            "study_sha256": shared.sha256(root / "study.json"),
        },
        head_path,
    )
    runner.test()
    separate = runner.test_evaluator.metrics[0].report
    shared_scores = separate
    if reference is not None:
        model.decode_head.load_state_dict(reference[0], strict=True)
        runner.test()
        shared_scores = runner.test_evaluator.metrics[0].report
    report = {
        "purpose": study["purpose"],
        "family": "original" if record is None else record["family"],
        "seed": None if record is None else record["seed"],
        "training": study["training"],
        "epoch": runner.epoch,
        "study_sha256": shared.sha256(root / "study.json"),
        "head_sha256": shared.sha256(head_path),
        "original_head_sha256": shared.sha256(head_path)
        if reference is None
        else reference[1],
        "checkpoint_sha256": None if record is None else record["checkpoint_sha256"],
        "separate_head": separate,
        "shared_head": shared_scores,
    }
    shared.write_json(output / "metrics.json", report)
    print(
        f"Completed {name}: "
        + str({p: {m: report[p][m] for m in METRICS} for p in PROTOCOLS})
    )


def summarize(args: argparse.Namespace) -> None:
    """Save complete four-seed means/SDs or explicit missing-seed lists."""
    root = args.study_dir.resolve()
    study = load_study(root)
    if study["purpose"] != "full_evaluation":
        raise ValueError("Smoke runs are not full-dataset scientific results")
    _, head_hash = original_head(root)
    summary = {
        "original": shared.read_json(root / "original/metrics.json"),
        "families": {},
    }
    for family in shared.FAMILIES:
        reports = []
        for record in study["models"]:
            if record["family"] != family:
                continue
            path = root / f"{family}_seed{record['seed']}" / "metrics.json"
            if not path.is_file():
                continue
            report = shared.read_json(path)
            if (
                report["study_sha256"] != shared.sha256(root / "study.json")
                or report["checkpoint_sha256"] != record["checkpoint_sha256"]
                or report["original_head_sha256"] != head_hash
                or report["family"] != family
                or report["seed"] != record["seed"]
                or report["epoch"] != study["training"]["epochs"]
                or any(
                    report[p]["num_images"] != SPLIT_COUNTS["val2017"]
                    for p in PROTOCOLS
                )
            ):
                raise ValueError(f"Mismatched or partial result: {path}")
            reports.append(report)
        missing = sorted(shared.SEEDS - {row["seed"] for row in reports})
        summary["families"][family] = {
            "status": "BEING COMPUTED",
            "missing_seeds": missing,
        }
        if not missing:
            summary["families"][family] = {
                "status": "complete",
                **{
                    p: {
                        m: {
                            "mean": mean(row[p][m] for row in reports),
                            "sample_std": stdev(row[p][m] for row in reports),
                        }
                        for m in METRICS
                    }
                    for p in PROTOCOLS
                },
            }
    shared.write_json(root / args.output_name, summary)
    print(summary)


def main() -> None:
    """Parse the explicit prepare/run/summarize workflow."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    for name, action in (("prepare", prepare), ("run", run), ("summarize", summarize)):
        command = commands.add_parser(name)
        command.add_argument("--study-dir", required=True, type=Path)
        command.set_defaults(action=action)
        if name == "prepare":
            command.add_argument("--dataset-root", type=Path, default=DEFAULT_DATA)
            command.add_argument("--paper-snapshot", type=Path, default=DEFAULT_MODELS)
            command.add_argument("--epochs", type=int, default=20)
            command.add_argument("--batch-size", type=int, default=8)
            command.add_argument("--learning-rate", type=float, default=0.001)
            command.add_argument("--smoke-images", type=int, default=0)
        elif name == "run":
            command.add_argument("--index", type=int, required=True)
            command.add_argument("--workers", type=int, default=4)
        else:
            command.add_argument("--output-name", default="summary.json")
    args = parser.parse_args()
    args.action(args)


if __name__ == "__main__":
    main()
