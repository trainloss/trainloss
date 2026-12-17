import os
import subprocess
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"

# Runs in a new interpreter, since this one may have imported numpy already.
PROBE = """
import os
from trainloss_engine.__main__ import import_numpy_with_one_blas_thread
import_numpy_with_one_blas_thread()
print(os.environ.get("OPENBLAS_NUM_THREADS", "unset"))
"""


@pytest.mark.parametrize("value", [None, "6"])
def test_blas_setting_is_restored_for_child_processes(value: str | None) -> None:
    env = {**os.environ, "PYTHONPATH": str(SRC)}
    env.pop("OPENBLAS_NUM_THREADS", None)
    if value is not None:
        env["OPENBLAS_NUM_THREADS"] = value
    result = subprocess.run(
        [sys.executable, "-c", PROBE], env=env, capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == (value or "unset")
