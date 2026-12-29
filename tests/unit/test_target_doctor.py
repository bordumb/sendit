from unittest.mock import Mock

from sendit.adapters.cli.doctor import connections
from sendit.application.operations import _check_connections
from sendit.domain.target import Target


def test_old_daemon_keeps_store_and_selected_failures():
    client = Mock()
    client.call.return_value = [dict(name=k, ok=k != "fly") for k in ("runpod", "store", "fly")]
    checks = connections(client, Target(backend="runpod"))
    assert len(checks) == 2 and all(x["ok"] for x in checks)
    assert not all(x["ok"] for x in connections(client, Target(backend="fly")))
    assert len(connections(client, None)) == 3
    client.call.return_value = [dict(name="runpod", ok=True)]
    assert not all(x["ok"] for x in connections(client, Target(backend="runpod")))
    client.call.return_value = [dict(name="store", ok=True)]
    assert not all(x["ok"] for x in connections(client, Target(backend="runpod")))


def test_selected_account_only():
    service = Mock()
    service.blobs.put_record.side_effect = [True, False]
    service.blobs.get_record.return_value = b"1"
    service.coordinator.settings.owner = "me"
    provider = service.coordinator.tools.provider.return_value
    provider.list_owned.return_value = []
    checks = _check_connections(service, Mock(), {"target": {"backend": "fly", "region": "iad"}})
    assert [c["name"] for c in checks] == ["store", "fly/iad"] and all(c["ok"] for c in checks)
    provider.list_owned.assert_called_once_with("sendit-me-")
    service.providers.assert_not_called()
    service.unreachable.assert_not_called()
