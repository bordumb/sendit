"""Pure, validated domain primitives making invalid identifiers and budgets unconstructable."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from pathlib import PurePosixPath
from typing import Annotated, Any, Self

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator


def _validate_finite_non_negative(value: float) -> float:
    if not math.isfinite(value) or value < 0.0:
        raise ValueError("expected a finite non-negative number")
    return value


def _validate_finite_positive(value: float) -> float:
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError("expected a finite positive number")
    return value


def _validate_remote_posix_path(value: str) -> str:
    if not value.startswith("/") or any(ch.isspace() for ch in value):
        raise ValueError("remote path must be an absolute POSIX path without whitespace")
    parsed = PurePosixPath(value)
    if ".." in parsed.parts:
        raise ValueError("remote path must not contain parent traversal segments")
    normalized = str(parsed)
    if normalized == "/":
        raise ValueError("remote path must not target filesystem root")
    return normalized


def _validate_safe_relative_path(value: str) -> str:
    if not value or value.startswith("/") or "\\" in value:
        raise ValueError("relative path must be non-empty, relative, and POSIX-formatted")
    parsed = PurePosixPath(value)
    if ".." in parsed.parts or parsed.parts == (".",):
        raise ValueError("relative path must stay strictly within its root directory")
    return str(parsed)


def _validate_command_vector(value: tuple[str, ...]) -> tuple[str, ...]:
    if not value or any(not part or not part.strip() for part in value):
        raise ValueError("command vector must contain at least one non-empty argument")
    return value


type JobKey = Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9._-]{0,119}$")]
type FormatTag = Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9._-]{0,127}$")]
type Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
type Label = Annotated[str, Field(min_length=1, max_length=256)]
type EnvVarName = Annotated[str, Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")]
type InstanceId = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")]
type HostAddress = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9.:_-]{0,252}$")]
type SshUser = Annotated[str, Field(pattern=r"^[A-Za-z0-9_][A-Za-z0-9._-]{0,63}$")]
type FleetPrefix = Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9-]{0,23}$")]
type SafeToken = Annotated[str, Field(pattern=r"^[^-\s]\S*$")]
type PositiveSeconds = Annotated[int, Field(ge=1, le=604800)]
type NonNegativeRetries = Annotated[int, Field(ge=0, le=10)]
type PortNumber = Annotated[int, Field(ge=1, le=65535)]
type NonNegativeUsd = Annotated[float, AfterValidator(_validate_finite_non_negative)]
type PositiveUsdRate = Annotated[float, AfterValidator(_validate_finite_positive)]
type RemotePosixPath = Annotated[str, AfterValidator(_validate_remote_posix_path)]
type RelativePosixPath = Annotated[str, AfterValidator(_validate_safe_relative_path)]
type CommandVector = Annotated[tuple[str, ...], AfterValidator(_validate_command_vector)]


class DomainModel(BaseModel):
    """Base immutable value record enforcing strict parsing and forbidding unknown fields."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        strict=True,
        val_json_bytes="base64",
        ser_json_bytes="base64",
    )


class EnvBinding(DomainModel):
    """Single validated POSIX environment variable assignment."""

    name: EnvVarName
    value: str


class EnvMap(DomainModel):
    """Ordered, duplicate-free collection of environment variable bindings."""

    bindings: tuple[EnvBinding, ...] = ()

    @model_validator(mode="after")
    def _reject_duplicate_names(self) -> Self:
        names = [binding.name for binding in self.bindings]
        if len(set(names)) != len(names):
            raise ValueError("duplicate environment variable name in bindings")
        return self

    @classmethod
    def from_pairs(cls, pairs: Mapping[str, str] | Sequence[tuple[str, str]]) -> EnvMap:
        """Parse an environment map from a mapping or key-value sequence.

        Args:
            pairs: Mapping or sequence of `(name, value)` environment pairs.

        Returns:
            A validated `EnvMap` with unique variable names.
        """
        if isinstance(pairs, Mapping):
            return cls(bindings=tuple(EnvBinding(name=k, value=v) for k, v in pairs.items()))
        return cls(bindings=tuple(EnvBinding(name=k, value=v) for k, v in pairs))

    def merge(self, override: EnvMap) -> EnvMap:
        """Merge two environment maps, letting `override` replace matching keys.

        Args:
            override: Higher-precedence bindings to layer over current bindings.

        Returns:
            A new `EnvMap` preserving order with overrides applied.
        """
        merged: dict[str, str] = {b.name: b.value for b in self.bindings}
        for binding in override.bindings:
            merged[binding.name] = binding.value
        return EnvMap.from_pairs(merged)

    def as_dict(self) -> dict[str, str]:
        """Convert bindings to a standard Python string dictionary.

        Returns:
            Dictionary mapping environment variable names to values.
        """
        return {b.name: b.value for b in self.bindings}

    def as_assignments(self) -> tuple[str, ...]:
        """Format bindings as `KEY=VALUE` strings suitable for `env` execution.

        Returns:
            Tuple of `KEY=VALUE` strings in binding order.
        """
        return tuple(f"{b.name}={b.value}" for b in self.bindings)


def compute_sha256(data: bytes) -> Sha256:
    """Compute a canonical lowercase SHA-256 hex digest over raw bytes.

    Args:
        data: Raw byte buffer to hash.

    Returns:
        Validated 64-character lowercase hexadecimal SHA-256 digest.
    """
    return hashlib.sha256(data).hexdigest()


def normalize_toml_collections(raw: dict[str, Any]) -> dict[str, Any]:
    """Recursively convert TOML lists into tuples for strict immutable model parsing.

    Args:
        raw: Parsed TOML dictionary containing lists and nested dicts.

    Returns:
        New dictionary with lists converted to tuples for strict Pydantic parsing.
    """

    def _convert(value: Any) -> Any:
        if isinstance(value, list):
            return tuple(_convert(item) for item in value)
        if isinstance(value, dict):
            return {k: _convert(v) for k, v in value.items()}
        return value

    converted = _convert(raw)
    if not isinstance(converted, dict):
        raise ValueError("expected a top-level mapping")
    return converted
