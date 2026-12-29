"""Protocol compatibility with the Rust reader, including exact chunk boundaries."""

import hashlib

import pytest

from agent import test_agent
from sendit.adapters.agent.link import PIECE, receive_file
from sendit.ports.nodes import LinkError


def test_real_helper_negotiates_ranges_and_keeps_protocol_one(tmp_path, monkeypatch):
    monkeypatch.setenv("SENDIT_GET_WINDOW", "4")
    rig = test_agent.Rig(tmp_path)
    try:
        dest = tmp_path / "out"
        for data in (b"", b"x" * (4 * PIECE), b"y" * (5 * PIECE + 1)):
            sha = rig.send(data).sha256
            legacy = rig.link.call("get", {"sha256": sha, "offset": 0})
            assert set(legacy) == {"data", "last"}
            assert receive_file(rig.link, sha, dest) == sha
            assert hashlib.sha256(dest.read_bytes()).hexdigest() == sha
            assert rig.link.transfer.window == min(4, max(1, (len(data) - 1) // PIECE))
        for offset in (-1, 1, PIECE, 7 * PIECE):
            with pytest.raises(LinkError):
                rig.link.call(
                    "get",
                    {"sha256": sha, "offset": offset, "size": len(data), "ranges": 1, "length": 0},
                )
    finally:
        rig.stop()


@pytest.mark.parametrize("setting", ["auto", "off"])
@pytest.mark.parametrize("framing", ["base64", "auto"])
def test_mixed_ranges_only_compress_when_negotiated(tmp_path, monkeypatch, setting, framing):
    import random

    monkeypatch.setenv("SENDIT_GET_COMPRESSION", setting)
    monkeypatch.setenv("SENDIT_GET_FORMAT", framing)
    data = b"x" * PIECE + random.Random(19).randbytes(PIECE) + b"y" * 8192 + b"end"
    rig = test_agent.Rig(tmp_path)
    try:
        sha = rig.send(data).sha256
        raw = rig.link.call("get", {"sha256": sha, "offset": 0, "ranges": 1})
        assert "encoding" not in raw
        dest = tmp_path / "out"
        assert receive_file(rig.link, sha, dest) == sha
        assert dest.read_bytes() == data
        stats = rig.link.transfer
        assert stats.raw == len(data)
        assert stats.binary_chunks == (3 if framing == "auto" else 0)
        if setting == "auto":
            assert stats.compressed_chunks == 2
            assert PIECE < stats.encoded < 2 * PIECE
        elif framing == "auto":
            assert stats.compressed_chunks == 0
            assert stats.encoded == len(data)
        else:
            assert stats.compressed_chunks == 0
            assert stats.encoded == 2 * len(raw["data"]) + 4 * ((8195 + 2) // 3)
    finally:
        rig.stop()
