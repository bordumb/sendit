"""Container defaults shared by providers and environment planning."""

from ..domain.target import Target

RUNPOD = "runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404"
FLY = "python:3.12"
KUBERNETES = "pytorch/pytorch:2.9.1-cuda12.8-cudnn9-runtime"
KUBERNETES_CPU = "python:3.12-slim"


def base_image(target: Target, explicit: str | None) -> str | None:
    """Resolve the base before considering a preinstalled environment."""
    return explicit or {
        "runpod": RUNPOD,
        "fly": FLY,
        "kubernetes": KUBERNETES if target.node.gpus else KUBERNETES_CPU,
    }.get(target.backend)
