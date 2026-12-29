"""Versioned lossless per-part framing with a strict caller-supplied schema."""

from __future__ import annotations

import hashlib
import json
import math
import struct
import zlib
from collections.abc import Callable
from dataclasses import asdict, dataclass

_MAGIC = b"SF01"
_WIDTHS = {"i1": 1, "u1": 1, "i2": 2, "u2": 2, "i4": 4, "u4": 4, "f4": 4, "f8": 8}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class Layout:
    """Identity and canonical shape are known independently of the archive."""

    part_id: str
    shape: tuple[int, ...]
    dtype: str
    endian: str
    axes: tuple[int, ...]

    def size(self) -> int:
        """Validate a fixed-width dtype and one invertible axis permutation."""
        if (
            not isinstance(self.part_id, str)
            or not 0 < len(self.part_id) <= 128
            or self.dtype not in _WIDTHS
            or self.endian not in ("little", "big")
            or not 0 < len(self.shape) <= 32
            or any(type(d) is not int or not 0 < d < 2**40 for d in self.shape)
            or any(type(i) is not int for i in self.axes)
            or sorted(self.axes) != list(range(len(self.shape)))
        ):
            raise ValueError("invalid layout")
        return math.prod(self.shape) * _WIDTHS[self.dtype]


def _header(layout: Layout, original: str, packed: bytes) -> bytes:
    meta = {
        **asdict(layout),
        "length": layout.size(),
        "original": original,
        "packed": _sha(packed),
        "codec": "zlib-3",
        "packed_length": len(packed),
    }
    return json.dumps(meta, sort_keys=True, separators=(",", ":")).encode()


def encode(layout: Layout, raw: bytes, transform: Callable[[bytes], bytes] = bytes) -> bytes:
    """Compress a reversible transform of the original fixed-width bytes."""
    if len(raw) != layout.size():
        raise ValueError("wrong input length")
    changed = transform(raw)
    if len(changed) != len(raw):
        raise ValueError("invalid transform length")
    packed = zlib.compress(changed, 3)
    header = _header(layout, _sha(raw), packed)
    return _MAGIC + struct.pack("!I", len(header)) + header + packed


def decode(
    layout: Layout, frame: bytes, *, limit: int, inverse: Callable[[bytes], bytes] = bytes
) -> bytes:
    """Use the expected descriptor and an explicit ceiling before allocating output."""
    n = layout.size()
    if n > limit or len(frame) < 8 or frame[:4] != _MAGIC:
        raise ValueError("invalid size, version or limit")
    h = struct.unpack("!I", frame[4:8])[0]
    if h > 8192 or len(frame) <= 8 + h or len(frame) > 8 + h + n + n // 1000 + 64:
        raise ValueError("invalid frame length")
    header, packed = frame[8 : 8 + h], frame[8 + h :]
    try:
        sha = json.loads(header)["original"]
        if type(sha) is not str or len(sha) != 64 or _header(layout, sha, packed) != header:
            raise ValueError("wrong frame identity, layout, length or hash")
        obj = zlib.decompressobj()
        changed = obj.decompress(packed, n + 1)
        if len(changed) != n or not obj.eof or obj.unused_data or obj.unconsumed_tail:
            raise ValueError("invalid decoded size or trailing data")
        raw = inverse(changed)
        if len(raw) != n or _sha(raw) != sha:
            raise ValueError("canonical checksum mismatch")
        return raw
    except (KeyError, TypeError, RecursionError, zlib.error) as error:
        raise ValueError("malformed frame") from error
