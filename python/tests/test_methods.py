from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / "src"

# Runs a fresh interpreter where importing numpy fails, then calls a weights method.
SCRIPT = """
import builtins, json
real_import = builtins.__import__
def fake_import(name, *args, **kwargs):
    if name == "numpy" or name.startswith("numpy."):
        raise ModuleNotFoundError("No module named 'numpy'", name="numpy")
    return real_import(name, *args, **kwargs)
builtins.__import__ = fake_import
from trainloss_engine import methods  # noqa: F401
from trainloss_engine.rpc import _methods, MissingDependency
try:
    _methods["weights.stats"](source={}, tensors=[])
except MissingDependency as error:
    print(json.dumps({"code": error.code, "message": str(error), "data": error.data}))
"""


def test_weights_report_missing_numpy() -> None:
    env = {**os.environ, "PYTHONPATH": str(SOURCE)}
    completed = subprocess.run(
        [sys.executable, "-c", SCRIPT],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
        check=True,
    )
    assert '"code": -32001' in completed.stdout
    assert '"data": {"packages": ["numpy"]}' in completed.stdout


def test_optional_modules_list_every_method() -> None:
    """The fallback for a missing package must cover each method its module defines."""
    from trainloss_engine import methods, rpc

    registered = set(rpc._methods)
    for module, (_package, _feature, names) in methods.OPTIONAL_MODULES.items():
        defined = {name for name in registered if name.startswith(f"{module}.")}
        assert defined == set(names), module
