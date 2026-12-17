"""Starts the engine. The desktop app runs `python -m trainloss_engine`."""

from __future__ import annotations

import argparse
import os
import sys

from . import __version__

BLAS_THREADS = "OPENBLAS_NUM_THREADS"


def import_numpy_with_one_blas_thread() -> None:
    """Imports numpy with OpenBLAS limited to one thread.

    When numpy loads OpenBLAS, OpenBLAS commits a buffer for each thread it may run, about
    30 MB per core. The engine's numpy work does not use BLAS threads. The variable is
    restored afterwards, so processes the engine starts, such as notebook kernels, keep the
    user's setting.
    """
    saved = os.environ.get(BLAS_THREADS)
    os.environ[BLAS_THREADS] = "1"
    try:
        import numpy  # noqa: F401
    except ImportError:
        pass  # Methods that need numpy report it as a missing package.
    finally:
        if saved is None:
            del os.environ[BLAS_THREADS]
        else:
            os.environ[BLAS_THREADS] = saved


def main() -> None:
    parser = argparse.ArgumentParser(prog="trainloss-engine")
    parser.add_argument("--version", action="version", version=__version__)
    parser.parse_args()

    import_numpy_with_one_blas_thread()
    # Importing the modules registers their RPC methods.
    from . import methods  # noqa: F401
    from .rpc import serve_stdio

    print(f"trainloss-engine {__version__} on Python {sys.version.split()[0]}", file=sys.stderr)
    serve_stdio()


if __name__ == "__main__":
    main()
