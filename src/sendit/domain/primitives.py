"""Validated primitives and canonical hashing shared by every domain model."""

from __future__ import annotations

import hashlib
import math
import re
import struct
from collections.abc import Mapping, Sequence
from pathlib import PurePosixPath
from typing import Annotated, Any

from pydantic import AfterValidator, BaseModel, BeforeValidator, ConfigDict, Field

type Scalar = str | int | float | bool
type JsonValue = None | bool | int | float | str | list[Any] | tuple[Any, ...] | dict[str, Any]


def _finite(value: float) -> float:
    if not math.isfinite(value):
        raise ValueError("expected a finite number")
    return value


def _relative_path(value: str) -> str:
    if not value or value.startswith("/") or "\\" in value:
        raise ValueError("path must be relative and use forward slashes")
    parsed = PurePosixPath(value)
    if ".." in parsed.parts:
        raise ValueError("path must stay inside its root directory")
    return str(parsed)


def _command(value: tuple[str, ...]) -> tuple[str, ...]:
    if not value or any(not part.strip() for part in value):
        raise ValueError("command must contain at least one non-empty argument")
    return value


def _callable_ref(value: str) -> str:
    module, sep, name = value.partition(":")
    if not (sep and module and name):
        raise ValueError(f"{value!r} must look like 'package.module:function'")
    return value


_DURATION = re.compile(r"^(\d+(?:\.\d+)?)(s|m|h|d)$")
_UNITS = {"s": 1, "m": 60, "h": 3600, "d": 86400}


def parse_duration(value: object) -> object:
    """Turn text such as `40m` into whole seconds, leaving integers unchanged."""
    if not isinstance(value, str):
        return value
    match = _DURATION.match(value.strip())
    if match is None:
        raise ValueError(f"{value!r} is not a duration such as '90s', '40m', '3h' or '2d'")
    return max(1, round(float(match[1]) * _UNITS[match[2]]))


def format_duration(seconds: float) -> str:
    """Render seconds as short text such as `2h 40m`."""
    total = round(seconds)
    if total < 60:
        return f"{total}s"
    hours, rest = divmod(total, 3600)
    minutes = rest // 60
    return f"{hours}h {minutes:02d}m" if hours else f"{minutes}m"


type Name = Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9._-]{0,119}$")]
type ParamName = Annotated[str, Field(pattern=r"^[A-Za-z_][A-Za-z0-9_.-]{0,119}$")]
type Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
type EnvVarName = Annotated[str, Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")]
type PluginName = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_-]{0,63}$")]
type NodeName = Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9-]{0,62}$")]
type Seconds = Annotated[int, BeforeValidator(parse_duration), Field(ge=1)]
type FiniteFloat = Annotated[float, AfterValidator(_finite)]
type PositiveFloat = Annotated[float, AfterValidator(_finite), Field(gt=0)]
type NonNegativeFloat = Annotated[float, AfterValidator(_finite), Field(ge=0)]
type RelativePath = Annotated[str, AfterValidator(_relative_path)]
type Command = Annotated[tuple[str, ...], AfterValidator(_command)]
type CallableRef = Annotated[str, AfterValidator(_callable_ref)]


class DomainModel(BaseModel):
    """Immutable value that parses strictly and rejects unknown fields."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        strict=True,
        val_json_bytes="base64",
        ser_json_bytes="base64",
    )


def _frame(tag: bytes, payload: bytes) -> bytes:
    return tag + struct.pack(">Q", len(payload)) + payload


def canonical_bytes(value: object) -> bytes:
    """Encode nested plain data so that different values never share an encoding.

    Every element carries a type tag and a length, which rules out the ambiguity of
    joining fields with separators.

    Raises:
        TypeError: If `value` holds something other than plain data.
    """
    match value:
        case None:
            return _frame(b"n", b"")
        case bool():
            return _frame(b"b", b"1" if value else b"0")
        case int():
            return _frame(b"i", str(value).encode())
        case float():
            return _frame(b"f", struct.pack(">d", _finite(value)))
        case str():
            return _frame(b"s", value.encode())
        case bytes():
            return _frame(b"x", value)
        case Mapping():
            items = sorted(value.items(), key=lambda item: str(item[0]))
            body = b"".join(canonical_bytes(str(k)) + canonical_bytes(v) for k, v in items)
            return _frame(b"m", body)
        case Sequence():
            return _frame(b"l", b"".join(canonical_bytes(item) for item in value))
    raise TypeError(f"cannot hash {type(value).__name__} canonically")


def canonical_digest(value: object) -> str:
    """Return the SHA-256 of a value's canonical encoding."""
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def sha256_bytes(data: bytes) -> str:
    """Return the SHA-256 of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def tuples(value: Any) -> Any:
    """Convert lists to tuples recursively so strict frozen models accept TOML and JSON."""
    if isinstance(value, list | tuple):
        return tuple(tuples(item) for item in value)
    if isinstance(value, Mapping):
        return {key: tuples(item) for key, item in value.items()}
    return value


def plain(value: Any) -> Any:
    """Convert tuples to lists recursively, giving ordinary JSON data."""
    if isinstance(value, list | tuple):
        return [plain(item) for item in value]
    if isinstance(value, Mapping):
        return {str(key): plain(item) for key, item in value.items()}
    return value
