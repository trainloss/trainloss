"""Imports every module that registers RPC methods.

Modules that need optional packages are imported inside a guard. When a package is
missing, their methods still exist and report which package to install, so the engine
starts on a bare Python.
"""

from __future__ import annotations

import importlib
from typing import Any, NoReturn

from . import dataset, dataset_rows, inference, inference_detail, notebook, system  # noqa: F401
from .rpc import MissingDependency, method

OPTIONAL_MODULES: dict[str, tuple[str, str, list[str]]] = {
    "weights": (
        "numpy",
        "The Weights view",
        ["weights.stats", "weights.unitNorms", "weights.matrix", "weights.rows"],
    ),
    "tokenizer": ("tokenizers", "The Tokenizer view", ["tokenizer.info", "tokenizer.trace"]),
}


def _missing(package: str, feature: str) -> Any:
    def handler(**_params: Any) -> NoReturn:
        raise MissingDependency([package], feature)

    return handler


for module, (package, feature, names) in OPTIONAL_MODULES.items():
    try:
        importlib.import_module(f"{__package__}.{module}")
    except ModuleNotFoundError as error:
        if error.name != package:
            raise
        for name in names:
            method(name)(_missing(package, feature))
