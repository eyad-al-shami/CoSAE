"""Spatial-loss weight schedules used during SAE training."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass


SCHEDULE_TYPES = frozenset({"constant", "smoothstep"})


@dataclass(frozen=True)
class SpatialWeightSchedule:
    """Map global training progress to an effective spatial-loss weight.

    ``start`` and ``end`` are normalized positions in training, where ``0`` is
    the first optimizer step and ``1`` is the end of training. A constant
    schedule preserves the configured final weight at every step.

    Attributes:
        schedule_type: ``constant`` or ``smoothstep``.
        start: Progress at which a smooth ramp begins.
        end: Progress at which a smooth ramp reaches the final weight.
        initial_weight: Spatial-loss weight used before ``start``.
    """

    schedule_type: str = "constant"
    start: float = 0.05
    end: float = 0.40
    initial_weight: float = 0.0

    def __post_init__(self) -> None:
        if self.schedule_type not in SCHEDULE_TYPES:
            supported = ", ".join(sorted(SCHEDULE_TYPES))
            raise ValueError(
                f"spatial weight schedule type must be one of: {supported}"
            )
        if not 0.0 <= self.start <= 1.0:
            raise ValueError("spatial weight schedule start must be in [0, 1]")
        if not 0.0 <= self.end <= 1.0:
            raise ValueError("spatial weight schedule end must be in [0, 1]")
        if self.start >= self.end:
            raise ValueError("spatial weight schedule start must be smaller than end")
        if self.initial_weight < 0.0:
            raise ValueError(
                "spatial weight schedule initial_weight must be non-negative"
            )

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, object] | None,
    ) -> SpatialWeightSchedule:
        """Build a schedule from the serialized trainer configuration.

        Args:
            config: Mapping with ``type``, ``start``, ``end``, and
                ``initial_weight``. ``None`` selects fixed-weight behavior.

        Returns:
            A validated spatial-weight schedule.
        """
        if config is None:
            return cls()

        supported_fields = {"type", "start", "end", "initial_weight"}
        unknown_fields = set(config) - supported_fields
        if unknown_fields:
            names = ", ".join(sorted(unknown_fields))
            raise ValueError(f"unknown spatial weight schedule fields: {names}")

        return cls(
            schedule_type=str(config.get("type", "constant")),
            start=float(config.get("start", 0.05)),
            end=float(config.get("end", 0.40)),
            initial_weight=float(config.get("initial_weight", 0.0)),
        )

    def validate_final_weight(self, final_weight: float) -> None:
        """Validate the configured final spatial-loss weight.

        Args:
            final_weight: Weight reached at the end of the ramp.
        """
        if final_weight < 0.0:
            raise ValueError("lambda_spatial must be non-negative")
        if self.initial_weight > final_weight:
            raise ValueError(
                "spatial weight schedule initial_weight must not exceed lambda_spatial"
            )

    def weight(
        self,
        step: int,
        total_steps: int,
        final_weight: float,
    ) -> float:
        """Return the spatial-loss weight for one global optimizer step.

        Args:
            step: Zero-based global optimizer step.
            total_steps: Number of optimizer steps in the complete run.
            final_weight: Weight used after the ramp.

        Returns:
            The effective spatial-loss weight at ``step``.
        """
        if total_steps <= 0:
            raise ValueError("total_steps must be positive")
        self.validate_final_weight(final_weight)
        if self.schedule_type == "constant":
            return float(final_weight)

        progress = min(max(step / total_steps, 0.0), 1.0)
        ramp_progress = min(
            max((progress - self.start) / (self.end - self.start), 0.0),
            1.0,
        )
        smooth_progress = ramp_progress**2 * (3.0 - 2.0 * ramp_progress)
        return (
            self.initial_weight + (final_weight - self.initial_weight) * smooth_progress
        )

    def to_config(self) -> dict[str, float | str]:
        """Return a JSON-serializable schedule configuration."""
        return {
            "type": self.schedule_type,
            "start": self.start,
            "end": self.end,
            "initial_weight": self.initial_weight,
        }
