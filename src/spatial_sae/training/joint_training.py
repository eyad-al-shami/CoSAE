"""Ordered CC3M and MSeg training for one spatial SAE."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from enum import Enum
import json
from pathlib import Path

import torch as t
import torch.multiprocessing as mp
from tqdm import tqdm

from spatial_sae.training.sae_training import (
    log_stats,
    new_wandb_process,
    write_metrics_jsonl,
)


class TrainingPhaseName(str, Enum):
    """Names of the two supported joint-training phases."""

    CC3M = "cc3m"
    MSEG = "mseg"


@dataclass(frozen=True)
class TrainingPhase:
    """One named optimizer phase and its batches."""

    name: TrainingPhaseName
    loader: Iterable[dict[str, object]]


@dataclass(frozen=True)
class JointTrainingRun:
    """Complete inputs and outputs for one ordered joint-training run."""

    phases: tuple[TrainingPhase, TrainingPhase]
    validation_loader: Iterable[dict[str, object]]
    calibration_loader: Iterable[dict[str, object]]
    trainer_config: dict[str, object]
    output_dir: Path
    epochs: int
    log_steps: int
    device: str
    run_config: dict[str, object]
    use_wandb: bool
    wandb_entity: str
    wandb_project: str


def validate_phase_order(
    phase_order: Sequence[str],
) -> tuple[TrainingPhaseName, TrainingPhaseName]:
    """Return a strict permutation of the CC3M and MSeg phase names.

    Args:
        phase_order: Configured phase names in execution order.

    Returns:
        The validated two-phase order.

    Raises:
        ValueError: If a phase is unknown, missing, or repeated.
    """
    try:
        normalized = tuple(TrainingPhaseName(name) for name in phase_order)
    except ValueError as error:
        raise ValueError(
            "joint_training.phase_order only accepts 'cc3m' and 'mseg'"
        ) from error

    expected = set(TrainingPhaseName)
    if len(normalized) != len(expected) or set(normalized) != expected:
        raise ValueError(
            "joint_training.phase_order must contain 'cc3m' and 'mseg' exactly once"
        )
    return normalized


def build_training_phases(
    phase_order: Sequence[str],
    loaders: Mapping[TrainingPhaseName, Iterable[dict[str, object]]],
) -> tuple[TrainingPhase, TrainingPhase]:
    """Pair each configured phase name with its prepared data loader.

    Args:
        phase_order: Configured phase names in execution order.
        loaders: One loader for each supported phase.

    Returns:
        Two phases in their configured execution order.
    """
    order = validate_phase_order(phase_order)
    return tuple(TrainingPhase(name, loaders[name]) for name in order)


def move_batch_to_device(
    batch: dict[str, object],
    device: str,
) -> dict[str, object]:
    """Copy one cache batch to the training device.

    Args:
        batch: Collated activation batch.
        device: Torch device receiving tensor data.

    Returns:
        A shallow batch copy with tensors on ``device``.
    """
    moved = dict(batch)
    activation = batch["activation"]
    if not isinstance(activation, t.Tensor):
        raise TypeError("batch['activation'] must be a tensor")
    moved["activation"] = activation.to(
        device,
        dtype=t.float32,
        non_blocking=True,
    )
    for field in ("affinity", "patch_labels", "spatial_supervised"):
        value = batch.get(field)
        if isinstance(value, t.Tensor):
            moved[field] = value.to(device, non_blocking=True)
    return moved


class JointTrainingRunner:
    """Execute an ordered two-source run behind one small interface."""

    def __init__(self, run: JointTrainingRun) -> None:
        self.run = run
        self._validate_run()
        self.step = -1
        self.metrics_path = run.output_dir / "metrics.jsonl"
        self.trainer_dir = run.output_dir / "checkpoints" / "trainer_0"
        self.epoch_checkpoint_dir = self.trainer_dir / "epochs"
        self.log_queue = None
        self.wandb_process = None

        trainer_config = run.trainer_config.copy()
        trainer_class = trainer_config.pop("trainer")
        self.trainer = trainer_class(**trainer_config)

        device_type = "cuda" if "cuda" in run.device else "cpu"
        self.autocast_context = (
            nullcontext()
            if device_type == "cpu"
            else t.autocast(device_type=device_type, dtype=t.float32)
        )

    def _validate_run(self) -> None:
        phase_names = tuple(phase.name.value for phase in self.run.phases)
        validate_phase_order(phase_names)
        if self.run.epochs < 1:
            raise ValueError("Joint training requires at least one epoch")
        if self.run.log_steps < 1:
            raise ValueError("Joint training log_steps must be positive")

    def run_training(self) -> None:
        """Train, validate, calibrate, and save the configured SAE."""
        self._prepare_output()
        self._start_wandb()
        try:
            for epoch in range(1, self.run.epochs + 1):
                for phase in self.run.phases:
                    self._train_phase(phase, epoch)
                self._validate_cc3m(epoch)
                self._save_epoch_checkpoint(epoch)

            self._calibrate_cc3m_threshold()
            self._save_checkpoint(self.trainer_dir / "ae.pt")
        finally:
            self._stop_wandb()

    def _prepare_output(self) -> None:
        self.epoch_checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path.write_text("", encoding="utf-8")
        saved_config = {
            "trainer": self.trainer.config,
            "joint_training": {
                "phase_order": [phase.name.value for phase in self.run.phases],
                "epochs": self.run.epochs,
            },
        }
        with (self.trainer_dir / "config.json").open(
            "w",
            encoding="utf-8",
        ) as config_file:
            json.dump(saved_config, config_file, indent=4)

    def _start_wandb(self) -> None:
        if not self.run.use_wandb:
            return
        self.log_queue = mp.Queue()
        wandb_config = self.trainer.config | self.run.run_config
        wandb_config = {
            name: value.cpu().item() if isinstance(value, t.Tensor) else value
            for name, value in wandb_config.items()
        }
        self.wandb_process = mp.Process(
            target=new_wandb_process,
            args=(
                wandb_config,
                self.log_queue,
                self.run.wandb_entity,
                self.run.wandb_project,
            ),
        )
        self.wandb_process.start()

    def _stop_wandb(self) -> None:
        if self.log_queue is None or self.wandb_process is None:
            return
        self.log_queue.put("DONE")
        self.wandb_process.join()
        if self.wandb_process.exitcode != 0:
            raise RuntimeError(
                f"W&B logging process exited with code {self.wandb_process.exitcode}"
            )

    def _train_phase(self, phase: TrainingPhase, epoch: int) -> None:
        description = f"Epoch {epoch} {phase.name.value}"
        for raw_batch in tqdm(phase.loader, desc=description):
            self.step += 1
            batch = move_batch_to_device(raw_batch, self.run.device)
            if self.step % self.run.log_steps == 0:
                logs = log_stats(
                    [self.trainer],
                    self.step,
                    batch,
                    False,
                    False,
                    dataset_type=f"train/{phase.name.value}",
                )
                logs[0]["epoch"] = epoch
                self._record(logs)

            with self.autocast_context:
                self.trainer.update(self.step, batch)

    def _validate_cc3m(self, epoch: int) -> None:
        weighted_logs = []
        for raw_batch in tqdm(
            self.run.validation_loader,
            desc=f"Epoch {epoch} cc3m validation",
        ):
            batch = move_batch_to_device(raw_batch, self.run.device)
            batch_logs = log_stats(
                [self.trainer],
                self.step,
                batch,
                False,
                False,
                dataset_type="val/cc3m",
            )
            activations = batch["activation"]
            weighted_logs.append((batch_logs[0], len(activations)))

        validation_log = self._mean_log(weighted_logs)
        r2_name = "val/cc3m/r2"
        validation_log[r2_name] = sum(
            float(batch_log[r2_name]) for batch_log, _ in weighted_logs
        ) / len(weighted_logs)
        validation_log["step"] = self.step
        validation_log["epoch"] = epoch
        self._record([validation_log])

    @staticmethod
    def _mean_log(
        weighted_logs: list[tuple[dict[str, object], int]],
    ) -> dict[str, float]:
        if not weighted_logs:
            raise ValueError("CC3M validation loader produced no batches")

        totals: defaultdict[str, float] = defaultdict(float)
        total_weight = 0
        for log, weight in weighted_logs:
            total_weight += weight
            for name, value in log.items():
                if name != "step":
                    totals[name] += float(value) * weight
        return {name: value / total_weight for name, value in totals.items()}

    def _calibrate_cc3m_threshold(self) -> None:
        with t.no_grad():
            self.trainer.ae.threshold.fill_(-1)
            for raw_batch in tqdm(
                self.run.calibration_loader,
                desc="Calibrating threshold on CC3M",
            ):
                raw_activations = raw_batch["activation"]
                if not isinstance(raw_activations, t.Tensor):
                    raise TypeError("batch['activation'] must be a tensor")
                activations = raw_activations.to(
                    self.run.device,
                    dtype=t.float32,
                    non_blocking=True,
                )
                flattened = activations.reshape(-1, activations.shape[-1])
                features, _, _ = self.trainer.ae.encode(
                    flattened,
                    return_active=True,
                    use_threshold=False,
                )
                self.trainer.update_threshold(features)

        calibration_log = {
            "calibration/cc3m_threshold": self.trainer.ae.threshold.item(),
            "step": self.step,
        }
        self._record([calibration_log])

    def _record(self, logs: list[dict[str, object]]) -> None:
        write_metrics_jsonl(self.metrics_path, logs)
        if self.log_queue is not None:
            for log in logs:
                self.log_queue.put(log)

    def _save_epoch_checkpoint(self, epoch: int) -> None:
        path = self.epoch_checkpoint_dir / f"ae_epoch_{epoch}.pt"
        self._save_checkpoint(path)

    def _save_checkpoint(self, path: Path) -> None:
        state = {
            name: value.cpu() for name, value in self.trainer.ae.state_dict().items()
        }
        t.save(state, path)


def train_joint_sae(run: JointTrainingRun) -> None:
    """Execute one prepared joint-training run.

    Args:
        run: Complete ordered training definition and output configuration.
    """
    JointTrainingRunner(run).run_training()
