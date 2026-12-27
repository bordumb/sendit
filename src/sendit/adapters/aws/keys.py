"""Finding AWS access keys the way AWS's own tools do."""

from __future__ import annotations

import configparser
import json
import os
import shutil
import subprocess
import threading
import time
import urllib.request
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from ..secrets import CredentialError
from .signing import Keys

KeySource = Callable[[], Keys]
_METADATA = "http://169.254.169.254"


def key_source(value: str) -> KeySource:
    """Turn a resolved credential into something that always returns working keys.

    The value is `ACCESS_KEY:SECRET_KEY`, or `ambient` for the machine's own AWS login.
    """
    if value == "ambient":
        return _Refreshing(ambient_keys)
    access, separator, secret = value.partition(":")
    if not (access and separator and secret):
        raise CredentialError(
            "a storage credential must have the form ACCESS_KEY:SECRET_KEY, or be ambient"
        )
    keys = Keys(access.strip(), secret.strip())
    return lambda: keys


class _Refreshing:
    """Looks temporary keys up again shortly before they stop working."""

    def __init__(self, find: Callable[[], Keys]) -> None:
        self._find = find
        self._keys: Keys | None = None
        self._lock = threading.Lock()

    def __call__(self) -> Keys:
        with self._lock:
            keys = self._keys
            if keys is None or (keys.expires is not None and keys.expires - time.time() < 600):
                keys = self._keys = self._find()
            return keys


def ambient_keys() -> Keys:
    """Look in the environment, the AWS command line tool, its file, then the machine's role.

    Raises:
        CredentialError: If none of them has keys.
    """
    env = os.environ
    if "AWS_ACCESS_KEY_ID" in env and "AWS_SECRET_ACCESS_KEY" in env:
        token = env.get("AWS_SESSION_TOKEN")
        return Keys(env["AWS_ACCESS_KEY_ID"], env["AWS_SECRET_ACCESS_KEY"], token)
    for look in (_from_tool, _from_file, _from_machine):
        if keys := look():
            return keys
    raise CredentialError("no AWS login was found. Run: aws configure")


def _parsed(raw: str) -> Keys:
    data = json.loads(raw)
    ends = data.get("Expiration")
    expires = datetime.fromisoformat(ends).timestamp() if ends else None
    token = data.get("SessionToken") or data.get("Token")
    return Keys(data["AccessKeyId"], data["SecretAccessKey"], token, expires)


def _from_tool() -> Keys | None:
    if shutil.which("aws") is None:
        return None
    command = ["aws", "configure", "export-credentials", "--format", "process"]
    done = subprocess.run(command, capture_output=True, text=True, timeout=60)
    return _parsed(done.stdout) if done.returncode == 0 else None


def _from_file() -> Keys | None:
    default = Path.home() / ".aws/credentials"
    path = Path(os.environ.get("AWS_SHARED_CREDENTIALS_FILE", default))
    found = configparser.ConfigParser(interpolation=None)
    found.read(path)
    name = os.environ.get("AWS_PROFILE", "default")
    if not found.has_option(name, "aws_access_key_id"):
        return None
    section = found[name]
    return Keys(
        section["aws_access_key_id"],
        section["aws_secret_access_key"],
        section.get("aws_session_token"),
    )


def _from_machine() -> Keys | None:
    def ask(path: str, method: str = "GET", **headers: str) -> str:
        named = {name.replace("_", "-"): value for name, value in headers.items()}
        request = urllib.request.Request(_METADATA + path, headers=named, method=method)
        with urllib.request.urlopen(request, timeout=1) as answer:
            return answer.read().decode()

    try:
        token = ask("/latest/api/token", "PUT", X_aws_ec2_metadata_token_ttl_seconds="300")
        base = "/latest/meta-data/iam/security-credentials/"
        role = ask(base, X_aws_ec2_metadata_token=token).split()[0]
        return _parsed(ask(base + role, X_aws_ec2_metadata_token=token))
    except (OSError, IndexError, ValueError, KeyError):
        return None
