"""Launch AI experiments on one laptop or a hundred machines, and trust the results."""

from typing import Any

__version__ = "0.1.0"
__all__ = ["Client", "Study", "__version__"]


def __getattr__(name: str) -> Any:
    """Load the Python interface only when someone uses it."""
    if name in ("Client", "Study"):
        from .adapters import client

        return getattr(client, name)
    raise AttributeError(f"module 'sendit' has no attribute {name!r}")
