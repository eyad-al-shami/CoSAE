"""Curated compatibility rules for Spatial SAE students and teachers."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

import yaml

_REVISION_PATTERN = re.compile(r"^[0-9a-f]{40}$")
_STUDENT_FIELDS = {
    "model_id",
    "revision",
    "adapter",
    "input_size",
    "patch_size",
    "feature_dim",
    "token_order",
    "normalization",
    "allowed_teachers",
}
_STUDENT_OPTIONAL_FIELDS = {
    "feature_space",
    "transformer_block_index",
    "consumer_model_id",
    "consumer_revision",
}
_TEACHER_FIELDS = {
    "model_id",
    "revision",
    "family",
    "adapter",
    "patch_size",
    "supported_input_sizes",
    "token_order",
    "normalization",
    "supported_signals",
    "trust_remote_code",
}

DINO_AFFINITY_SIGNALS = frozenset(
    {"raw_last_q_cosine", "raw_last_k_cosine", "raw_last_v_cosine"}
)
TIPS_V2_AFFINITY_SIGNALS = frozenset(
    {"raw_last_v_cosine", "maskclip_value_path_cosine"}
)
_TEACHER_CAPABILITIES = {
    ("dinov2", "dino_qkv"): (DINO_AFFINITY_SIGNALS, "image_processor", False),
    ("dinov3", "dino_qkv"): (DINO_AFFINITY_SIGNALS, "image_processor", False),
    ("tipsv2", "tipsv2"): (TIPS_V2_AFFINITY_SIGNALS, "none", True),
}


class ModelRegistryError(ValueError):
    """Raised when the registry schema or a requested model pair is invalid."""


class _UniqueKeyLoader(yaml.SafeLoader):
    """Safe YAML loader which refuses duplicate mapping keys."""


def _construct_unique_mapping(
    loader: _UniqueKeyLoader,
    node: yaml.MappingNode,
    deep: bool = False,
) -> dict[Any, Any]:
    loader.flatten_mapping(node)
    result: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in result:
            raise ModelRegistryError(f"Duplicate registry key: {key!r}")
        result[key] = loader.construct_object(value_node, deep=deep)
    return result


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_unique_mapping,
)


@dataclass(frozen=True)
class StudentSpec:
    """One allow-listed CLIP feature source."""

    key: str
    model_id: str
    revision: str
    adapter: str
    input_size: int
    patch_size: int
    feature_dim: int
    token_order: str
    allowed_teachers: tuple[str, ...]
    normalization: str = "image_processor"
    feature_space: str = "clip_post_projection"
    transformer_block_index: int | None = None
    consumer_model_id: str | None = None
    consumer_revision: str | None = None

    @property
    def grid_size(self) -> tuple[int, int]:
        """Return the square patch grid for the registered input size."""
        side = self.input_size // self.patch_size
        return side, side


@dataclass(frozen=True)
class TeacherSpec:
    """One allow-listed spatial teacher and its supported signals."""

    key: str
    model_id: str
    revision: str
    family: str
    adapter: str
    patch_size: int
    supported_input_sizes: tuple[int, ...]
    token_order: str
    normalization: str
    supported_signals: tuple[str, ...]
    trust_remote_code: bool


@dataclass(frozen=True)
class ValidatedModelPair:
    """A registry pair after all static spatial-alignment checks pass."""

    student: StudentSpec
    teacher: TeacherSpec
    affinity_signal: str
    input_size: tuple[int, int]
    grid_size: tuple[int, int]

    @property
    def num_patches(self) -> int:
        """Return the number of spatial tokens produced by either model."""
        return self.grid_size[0] * self.grid_size[1]


@dataclass(frozen=True)
class ModelRegistry:
    """Typed student and teacher profiles loaded from the curated YAML file."""

    version: int
    students: Mapping[str, StudentSpec]
    teachers: Mapping[str, TeacherSpec]

    def validate_student(
        self,
        student_key: str,
        input_size: int | tuple[int, int] | list[int] | None = None,
    ) -> StudentSpec:
        """Validate one student and its shared input without requiring a teacher."""
        student = self._student(student_key)
        height, width = _normalize_input_size(
            student.input_size if input_size is None else input_size
        )
        expected_size = (student.input_size, student.input_size)
        if (height, width) != expected_size:
            raise ModelRegistryError(
                f"Rejected input size {height}x{width} for {student_key!r}; "
                f"the registered shared input is "
                f"{student.input_size}x{student.input_size}"
            )
        if height % student.patch_size or width % student.patch_size:
            raise ModelRegistryError(
                f"Rejected shared input {height}x{width}: it is not divisible by "
                f"the {student.patch_size}-pixel patches of {student_key!r}"
            )
        return student

    def validate_pair(
        self,
        student_key: str,
        teacher_key: str,
        affinity_signal: str,
        input_size: int | tuple[int, int] | list[int] | None = None,
    ) -> ValidatedModelPair:
        """Validate one requested student, teacher, signal, and shared raster."""
        student = self.validate_student(
            student_key,
            input_size=input_size,
        )
        teacher = self._teacher(teacher_key)

        if teacher_key not in student.allowed_teachers:
            allowed = ", ".join(student.allowed_teachers)
            raise ModelRegistryError(
                f"Rejected student/teacher pair {student_key!r} + {teacher_key!r}. "
                f"Allowed teachers for {student_key!r}: {allowed}"
            )

        height, width = _normalize_input_size(
            student.input_size if input_size is None else input_size
        )
        if (
            height not in teacher.supported_input_sizes
            or width not in teacher.supported_input_sizes
        ):
            supported = ", ".join(str(value) for value in teacher.supported_input_sizes)
            raise ModelRegistryError(
                f"Rejected shared input {height}x{width}: {teacher_key!r} supports "
                f"registered side lengths [{supported}]"
            )

        for model_key, patch_size in (
            (student_key, student.patch_size),
            (teacher_key, teacher.patch_size),
        ):
            if height % patch_size or width % patch_size:
                raise ModelRegistryError(
                    f"Rejected shared input {height}x{width}: it is not divisible by "
                    f"the {patch_size}-pixel patches of {model_key!r}"
                )

        student_grid = (height // student.patch_size, width // student.patch_size)
        teacher_grid = (height // teacher.patch_size, width // teacher.patch_size)
        if student.patch_size != teacher.patch_size or student_grid != teacher_grid:
            raise ModelRegistryError(
                f"Rejected unaligned pair: {student_key!r} produces a "
                f"{student_grid[0]}x{student_grid[1]} grid with patch size "
                f"{student.patch_size}, while {teacher_key!r} produces a "
                f"{teacher_grid[0]}x{teacher_grid[1]} grid with patch size "
                f"{teacher.patch_size}"
            )
        if student.token_order != teacher.token_order:
            raise ModelRegistryError(
                f"Rejected unaligned token order: {student_key!r} uses "
                f"{student.token_order!r}, while {teacher_key!r} uses "
                f"{teacher.token_order!r}"
            )
        if affinity_signal not in teacher.supported_signals:
            supported = ", ".join(teacher.supported_signals)
            raise ModelRegistryError(
                f"Rejected affinity signal {affinity_signal!r} for {teacher_key!r}. "
                f"Supported signals: {supported}"
            )

        return ValidatedModelPair(
            student=student,
            teacher=teacher,
            affinity_signal=affinity_signal,
            input_size=(height, width),
            grid_size=student_grid,
        )

    def _student(self, key: str) -> StudentSpec:
        try:
            return self.students[key]
        except KeyError as error:
            known = ", ".join(sorted(self.students))
            raise ModelRegistryError(
                f"Unknown student {key!r}. Registered students: {known}"
            ) from error

    def _teacher(self, key: str) -> TeacherSpec:
        try:
            return self.teachers[key]
        except KeyError as error:
            known = ", ".join(sorted(self.teachers))
            raise ModelRegistryError(
                f"Unknown teacher {key!r}. Registered teachers: {known}"
            ) from error


def load_model_registry(path: str | Path | None = None) -> ModelRegistry:
    """Load and strictly validate the curated model registry."""
    registry_path = (
        Path(path)
        if path is not None
        else Path(__file__).resolve().parents[3] / "config" / "model_registry.yaml"
    )
    try:
        raw = yaml.load(
            registry_path.read_text(encoding="utf-8"), Loader=_UniqueKeyLoader
        )
    except (OSError, yaml.YAMLError) as error:
        raise ModelRegistryError(
            f"Could not load model registry {registry_path}: {error}"
        ) from error

    root = _require_mapping(raw, "registry")
    _require_exact_fields(root, {"version", "students", "teachers"}, "registry")
    version = _require_int(root["version"], "registry.version")
    if version != 1:
        raise ModelRegistryError(f"Unsupported registry version {version}; expected 1")

    student_rows = _require_mapping(root["students"], "registry.students")
    teacher_rows = _require_mapping(root["teachers"], "registry.teachers")
    if not student_rows or not teacher_rows:
        raise ModelRegistryError(
            "Registry must define at least one student and teacher"
        )

    students = {key: _parse_student(key, row) for key, row in student_rows.items()}
    teachers = {key: _parse_teacher(key, row) for key, row in teacher_rows.items()}

    for student in students.values():
        missing = [key for key in student.allowed_teachers if key not in teachers]
        if missing:
            raise ModelRegistryError(
                f"Student {student.key!r} references unknown teachers: "
                f"{', '.join(missing)}"
            )
        if student.input_size % student.patch_size:
            raise ModelRegistryError(
                f"Student {student.key!r} input size {student.input_size} is not "
                f"divisible by patch size {student.patch_size}"
            )

    return ModelRegistry(
        version=version,
        students=MappingProxyType(students),
        teachers=MappingProxyType(teachers),
    )


def validate_pair(
    registry: ModelRegistry,
    student_key: str,
    teacher_key: str,
    affinity_signal: str,
    input_size: int | tuple[int, int] | list[int] | None = None,
) -> ValidatedModelPair:
    """Convenience wrapper around :meth:`ModelRegistry.validate_pair`."""
    return registry.validate_pair(
        student_key,
        teacher_key,
        affinity_signal,
        input_size=input_size,
    )


def _parse_student(key: Any, raw: Any) -> StudentSpec:
    path = f"registry.students.{key}"
    key = _require_name(key, "student key")
    row = _require_mapping(raw, path)
    _require_fields(row, _STUDENT_FIELDS, _STUDENT_OPTIONAL_FIELDS, path)
    adapter = _require_choice(
        row["adapter"],
        {"clip_post_projection"},
        f"{path}.adapter",
    )
    feature_space = _require_name(
        row.get("feature_space", "clip_post_projection"),
        f"{path}.feature_space",
    )
    transformer_block_index = row.get("transformer_block_index")
    consumer_model_id = row.get("consumer_model_id")
    consumer_revision = row.get("consumer_revision")

    if adapter == "clip_hidden_state":
        missing = [
            field
            for field, value in (
                ("transformer_block_index", transformer_block_index),
                ("consumer_model_id", consumer_model_id),
                ("consumer_revision", consumer_revision),
            )
            if value is None
        ]
        if missing:
            raise ModelRegistryError(
                f"Invalid {path} (missing fields for clip_hidden_state: "
                f"{', '.join(missing)})"
            )
        transformer_block_index = _require_nonnegative_int(
            transformer_block_index,
            f"{path}.transformer_block_index",
        )
        consumer_model_id = _require_name(
            consumer_model_id, f"{path}.consumer_model_id"
        )
        consumer_revision = _require_revision(
            consumer_revision, f"{path}.consumer_revision"
        )
        if feature_space == "clip_post_projection":
            raise ModelRegistryError(
                f"{path}.feature_space must identify the hidden representation"
            )
    elif any(
        value is not None
        for value in (transformer_block_index, consumer_model_id, consumer_revision)
    ):
        raise ModelRegistryError(
            f"{path} may define hidden-layer metadata only for clip_hidden_state"
        )
    elif feature_space != "clip_post_projection":
        raise ModelRegistryError(
            f"{path}.feature_space must be 'clip_post_projection' for "
            "clip_post_projection"
        )

    return StudentSpec(
        key=key,
        model_id=_require_name(row["model_id"], f"{path}.model_id"),
        revision=_require_revision(row["revision"], f"{path}.revision"),
        adapter=adapter,
        input_size=_require_positive_int(row["input_size"], f"{path}.input_size"),
        patch_size=_require_positive_int(row["patch_size"], f"{path}.patch_size"),
        feature_dim=_require_positive_int(row["feature_dim"], f"{path}.feature_dim"),
        token_order=_require_choice(
            row["token_order"], {"row_major"}, f"{path}.token_order"
        ),
        allowed_teachers=_require_unique_names(
            row["allowed_teachers"], f"{path}.allowed_teachers"
        ),
        normalization=_require_choice(
            row["normalization"],
            {"image_processor"},
            f"{path}.normalization",
        ),
        feature_space=feature_space,
        transformer_block_index=transformer_block_index,
        consumer_model_id=consumer_model_id,
        consumer_revision=consumer_revision,
    )


def _parse_teacher(key: Any, raw: Any) -> TeacherSpec:
    path = f"registry.teachers.{key}"
    key = _require_name(key, "teacher key")
    row = _require_mapping(raw, path)
    _require_exact_fields(row, _TEACHER_FIELDS, path)
    spec = TeacherSpec(
        key=key,
        model_id=_require_name(row["model_id"], f"{path}.model_id"),
        revision=_require_revision(row["revision"], f"{path}.revision"),
        family=_require_choice(
            row["family"], {"dinov2", "dinov3", "tipsv2"}, f"{path}.family"
        ),
        adapter=_require_choice(
            row["adapter"], {"dino_qkv", "tipsv2"}, f"{path}.adapter"
        ),
        patch_size=_require_positive_int(row["patch_size"], f"{path}.patch_size"),
        supported_input_sizes=_require_positive_int_tuple(
            row["supported_input_sizes"], f"{path}.supported_input_sizes"
        ),
        token_order=_require_choice(
            row["token_order"], {"row_major"}, f"{path}.token_order"
        ),
        normalization=_require_choice(
            row["normalization"], {"image_processor", "none"}, f"{path}.normalization"
        ),
        supported_signals=_require_unique_names(
            row["supported_signals"], f"{path}.supported_signals"
        ),
        trust_remote_code=_require_bool(
            row["trust_remote_code"], f"{path}.trust_remote_code"
        ),
    )
    capability = _TEACHER_CAPABILITIES.get((spec.family, spec.adapter))
    if capability is None:
        raise ModelRegistryError(
            f"{path} uses unsupported family/adapter combination "
            f"{spec.family!r}/{spec.adapter!r}"
        )
    allowed_signals, expected_normalization, expected_remote_code = capability
    unsupported_signals = sorted(set(spec.supported_signals) - allowed_signals)
    if unsupported_signals:
        raise ModelRegistryError(
            f"{path}.supported_signals contains values unsupported by "
            f"{spec.adapter!r}: {', '.join(unsupported_signals)}"
        )
    if spec.normalization != expected_normalization:
        raise ModelRegistryError(
            f"{path}.normalization must be {expected_normalization!r} for "
            f"{spec.adapter!r}"
        )
    if spec.trust_remote_code is not expected_remote_code:
        raise ModelRegistryError(
            f"{path}.trust_remote_code must be {expected_remote_code!r} for "
            f"{spec.adapter!r}"
        )
    return spec


def _require_mapping(value: Any, path: str) -> Mapping[str, Any]:
    if not isinstance(value, dict):
        raise ModelRegistryError(f"{path} must be a mapping")
    if any(not isinstance(key, str) for key in value):
        raise ModelRegistryError(f"{path} keys must be strings")
    return value


def _require_exact_fields(
    row: Mapping[str, Any], expected: set[str], path: str
) -> None:
    actual = set(row)
    missing = sorted(expected - actual)
    unknown = sorted(actual - expected)
    if missing or unknown:
        details = []
        if missing:
            details.append(f"missing fields: {', '.join(missing)}")
        if unknown:
            details.append(f"unknown fields: {', '.join(unknown)}")
        raise ModelRegistryError(f"Invalid {path} ({'; '.join(details)})")


def _require_fields(
    row: Mapping[str, Any],
    required: set[str],
    optional: set[str],
    path: str,
) -> None:
    """Require all mandatory fields while still rejecting unknown fields."""
    actual = set(row)
    missing = sorted(required - actual)
    unknown = sorted(actual - required - optional)
    if missing or unknown:
        details = []
        if missing:
            details.append(f"missing fields: {', '.join(missing)}")
        if unknown:
            details.append(f"unknown fields: {', '.join(unknown)}")
        raise ModelRegistryError(f"Invalid {path} ({'; '.join(details)})")


def _require_name(value: Any, path: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ModelRegistryError(f"{path} must be a non-empty string")
    return value


def _require_revision(value: Any, path: str) -> str:
    value = _require_name(value, path)
    if _REVISION_PATTERN.fullmatch(value) is None:
        raise ModelRegistryError(
            f"{path} must be a full 40-character lowercase commit SHA"
        )
    return value


def _require_choice(value: Any, choices: set[str], path: str) -> str:
    value = _require_name(value, path)
    if value not in choices:
        raise ModelRegistryError(f"{path} must be one of: {', '.join(sorted(choices))}")
    return value


def _require_int(value: Any, path: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ModelRegistryError(f"{path} must be an integer")
    return value


def _require_positive_int(value: Any, path: str) -> int:
    value = _require_int(value, path)
    if value <= 0:
        raise ModelRegistryError(f"{path} must be positive")
    return value


def _require_nonnegative_int(value: Any, path: str) -> int:
    value = _require_int(value, path)
    if value < 0:
        raise ModelRegistryError(f"{path} must be nonnegative")
    return value


def _require_bool(value: Any, path: str) -> bool:
    if not isinstance(value, bool):
        raise ModelRegistryError(f"{path} must be a boolean")
    return value


def _require_unique_names(value: Any, path: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not value:
        raise ModelRegistryError(f"{path} must be a non-empty list")
    result = tuple(_require_name(item, f"{path}[]") for item in value)
    if len(set(result)) != len(result):
        raise ModelRegistryError(f"{path} must not contain duplicates")
    return result


def _require_positive_int_tuple(value: Any, path: str) -> tuple[int, ...]:
    if not isinstance(value, list) or not value:
        raise ModelRegistryError(f"{path} must be a non-empty list")
    result = tuple(_require_positive_int(item, f"{path}[]") for item in value)
    if len(set(result)) != len(result):
        raise ModelRegistryError(f"{path} must not contain duplicates")
    return result


def _normalize_input_size(
    value: int | tuple[int, int] | list[int],
) -> tuple[int, int]:
    if isinstance(value, bool):
        raise ModelRegistryError(
            "input_size must be a positive integer or [height, width]"
        )
    if isinstance(value, int):
        height = width = value
    elif isinstance(value, (tuple, list)) and len(value) == 2:
        height, width = value
    else:
        raise ModelRegistryError(
            "input_size must be a positive integer or [height, width]"
        )
    return (
        _require_positive_int(height, "input_size height"),
        _require_positive_int(width, "input_size width"),
    )
