"""Starts the engine. The desktop app runs `python -m trainloss_engine`."""

from __future__ import annotations

import argparse
import sys

from . import __version__


def main() -> None:
    parser = argparse.ArgumentParser(prog="trainloss-engine")
    parser.add_argument("--version", action="version", version=__version__)
    parser.parse_args()

    # Importing the modules registers their RPC methods.
    from . import methods  # noqa: F401
    from .rpc import serve_stdio

    print(f"trainloss-engine {__version__} on Python {sys.version.split()[0]}", file=sys.stderr)
    serve_stdio()


if __name__ == "__main__":
    main()
