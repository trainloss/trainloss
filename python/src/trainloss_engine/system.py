"""Information about the Python environment the engine runs in."""

from __future__ import annotations

import importlib.metadata
import importlib.util
import os
import platform
import shutil
import subprocess
import sys
from typing import Any

from . import __version__
from .rpc import method, registered_methods

# Packages whose presence enables engine features. Versions are read from package
# metadata so that checking does not import heavy libraries such as torch.
OPTIONAL_PACKAGES = (
    "numpy",
    "tokenizers",
    "torch",
    "transformers",
    "safetensors",
    "jupyter_client",
    "ipykernel",
)


def package_version(name: str) -> str | None:
    if importlib.util.find_spec(name) is None:
        return None
    try:
        return importlib.metadata.version(name.replace("_", "-"))
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def nvidia_gpus() -> list[dict[str, Any]]:
    """Lists NVIDIA GPUs through nvidia-smi without loading CUDA into this process."""
    executable = shutil.which("nvidia-smi")
    if executable is None:
        return []
    try:
        output = subprocess.run(
            [
                executable,
                "--query-gpu=name,memory.total,memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    gpus = []
    for row in output.strip().splitlines():
        parts = [part.strip() for part in row.split(",")]
        if len(parts) != 3:
            continue
        name, total, used = parts
        try:
            gpus.append({"name": name, "memoryTotalMb": int(total), "memoryUsedMb": int(used)})
        except ValueError:
            continue
    return gpus


@method("system.info")
def info() -> dict[str, Any]:
    return {
        "engineVersion": __version__,
        "python": {
            "version": platform.python_version(),
            "executable": sys.executable,
            "implementation": platform.python_implementation(),
        },
        "platform": {"system": platform.system(), "machine": platform.machine()},
        "pid": os.getpid(),
        "packages": {name: package_version(name) for name in OPTIONAL_PACKAGES},
        "gpus": nvidia_gpus(),
        "methods": registered_methods(),
    }


@method("system.ping")
def ping() -> str:
    return "pong"


@method("system.token")
def set_token(token: str | None) -> None:
    """Uses another Hugging Face token from now on, so a new one needs no restart."""
    if token:
        os.environ["HF_TOKEN"] = token
    else:
        os.environ.pop("HF_TOKEN", None)
