"""Runpod v2 pod creation with and without a cache volume."""

from pathlib import Path
from typing import Any
from unittest.mock import patch

from sendit.adapters.providers.runpod import RunpodProvider
from sendit.domain.target import Target
from sendit.ports.nodes import NodeRequest


def _pod_body(tmp_path: Path, **settings: Any) -> dict[str, Any]:
    provider = RunpodProvider("test-key", tmp_path)
    target = Target.parse({"backend": "runpod", "node": {"gpu": "A100", "gpus": 1}, **settings})
    request = NodeRequest(
        names=("sendit-test-a",), owner="test", run="run", target=target, lease_seconds=600
    )
    with patch.object(provider._api, "call", return_value={"id": "pod"}) as call:
        provider._create(request.names[0], request, "test-public-key")
    call.assert_called_once()
    method, path, body = call.call_args.args
    assert (method, path) == ("POST", "/pods")
    return body


def test_network_cache_mounts_at_configured_path_in_volume_data_center(tmp_path: Path):
    body = _pod_body(
        tmp_path,
        cache={"volume_id": "vol_test", "mount_path": "/cache", "data_center": "US-TX-3"},
    )
    assert body["mounts"] == {"network": [{"volumeId": "vol_test", "path": "/cache"}]}
    assert body["dataCenterIds"] == ["US-TX-3"]


def test_volume_id_alone_uses_default_mount_path(tmp_path: Path):
    body = _pod_body(tmp_path, cache={"volume_id": "vol_test"})
    assert body["mounts"] == {"network": [{"volumeId": "vol_test", "path": "/sendit-cache"}]}
    assert "dataCenterIds" not in body


def test_no_cache_omits_mounts_and_placement_constraints(tmp_path: Path):
    body = _pod_body(tmp_path)
    assert "mounts" not in body
    assert "dataCenterIds" not in body


def test_explicit_data_centers_apply_without_a_volume_id(tmp_path: Path):
    body = _pod_body(tmp_path, cache={}, options={"data_centers": ["EU-RO-1"]})
    assert "mounts" not in body
    assert body["dataCenterIds"] == ["EU-RO-1"]
