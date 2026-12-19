"""JSON-RPC 2.0 over standard input and output, one message per line.

Requests run on a small thread pool so a long task such as an inference trace does not
block quick requests. Responses and notifications share one lock so lines never
interleave. Logs go to standard error, which the desktop app shows in its Output panel.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import traceback
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any, TextIO

Handler = Callable[..., Any]

# JSON-RPC error codes.
PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603
# Application error: a feature needs a package that is not installed.
MISSING_DEPENDENCY = -32001
# Application error: the engine no longer holds the trace asked about, so it must run again.
TRACE_GONE = -32002

_methods: dict[str, Handler] = {}


class EngineError(Exception):
    """An error with a message meant for the user."""

    def __init__(
        self, message: str, code: int = INTERNAL_ERROR, data: dict[str, Any] | None = None
    ) -> None:
        super().__init__(message)
        self.code = code
        self.data = data


def join_names(names: list[str]) -> str:
    """Joins names as a list in a sentence: `a`, `a and b`, `a, b and c`."""
    if len(names) <= 2:
        return " and ".join(names)
    return f"{', '.join(names[:-1])} and {names[-1]}"


class MissingDependency(EngineError):
    """A feature needs packages that are not installed. `data` lists them for the app.

    `feature` is the singular subject of the message, such as "The Inference view".
    """

    def __init__(self, packages: list[str], feature: str) -> None:
        noun = "package" if len(packages) == 1 else "packages"
        super().__init__(
            f"{feature} needs the {join_names(packages)} {noun}",
            MISSING_DEPENDENCY,
            {"packages": packages},
        )
        self.packages = packages


def method(name: str) -> Callable[[Handler], Handler]:
    """Registers a function as an RPC method. Parameters arrive as keyword arguments."""

    def register(handler: Handler) -> Handler:
        _methods[name] = handler
        return handler

    return register


def registered_methods() -> list[str]:
    return sorted(_methods)


class Server:
    def __init__(self, reader: TextIO, writer: TextIO, workers: int = 4) -> None:
        self._reader = reader
        self._writer = writer
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="rpc")

    def send(self, message: dict[str, Any]) -> None:
        line = json.dumps(message, separators=(",", ":"), allow_nan=False)
        with self._lock:
            self._writer.write(line + "\n")
            self._writer.flush()

    def notify(self, method_name: str, params: dict[str, Any]) -> None:
        self.send({"jsonrpc": "2.0", "method": method_name, "params": params})

    def _respond_error(
        self, request_id: Any, code: int, message: str, data: dict[str, Any] | None = None
    ) -> None:
        error: dict[str, Any] = {"code": code, "message": message}
        if data is not None:
            error["data"] = data
        self.send({"jsonrpc": "2.0", "id": request_id, "error": error})

    def _run(self, request_id: Any, handler: Handler, params: dict[str, Any]) -> None:
        try:
            result = handler(**params)
        except TypeError as error:
            self._respond_error(request_id, INVALID_PARAMS, str(error))
        except EngineError as error:
            self._respond_error(request_id, error.code, str(error), error.data)
        except Exception as error:
            traceback.print_exc(file=sys.stderr)
            self._respond_error(request_id, INTERNAL_ERROR, f"{type(error).__name__}: {error}")
        else:
            if request_id is not None:
                self.send({"jsonrpc": "2.0", "id": request_id, "result": result})

    def handle_line(self, line: str) -> None:
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            self._respond_error(None, PARSE_ERROR, "Invalid JSON")
            return
        if not isinstance(message, dict) or not isinstance(message.get("method"), str):
            self._respond_error(None, INVALID_REQUEST, "Invalid request")
            return
        request_id = message.get("id")
        params = message.get("params") or {}
        if not isinstance(params, dict):
            self._respond_error(request_id, INVALID_PARAMS, "Parameters must be an object")
            return
        handler = _methods.get(message["method"])
        if handler is None:
            name = message["method"]
            self._respond_error(request_id, METHOD_NOT_FOUND, f"Unknown method: {name}")
            return
        self._pool.submit(self._run, request_id, handler, params)

    def serve(self) -> None:
        for line in self._reader:
            if line.strip():
                self.handle_line(line)
        self._pool.shutdown(wait=True)


_server: Server | None = None


def current_server() -> Server | None:
    return _server


def notify(method_name: str, params: dict[str, Any]) -> None:
    """Sends a notification to the client, if one is connected."""
    if _server is not None:
        _server.notify(method_name, params)


def protocol_streams() -> tuple[TextIO, TextIO]:
    """Moves the protocol off the standard input and output.

    The protocol reads and writes duplicates of the original handles, as UTF-8 with LF
    line endings on every platform. Standard input then reads the null device and
    standard output writes to standard error, so:

    - output from native code cannot corrupt the protocol stream;
    - native code that inspects standard input while it loads does not wait for the
      protocol's blocking read. On Windows a pending synchronous read on a pipe holds up
      other calls on it, which made importing SciPy wait for the next request.
    """
    sys.stdout.flush()
    reader = open(os.dup(0), encoding="utf-8")  # noqa: SIM115
    writer = open(os.dup(1), "w", encoding="utf-8", newline="\n")  # noqa: SIM115
    null = os.open(os.devnull, os.O_RDONLY)
    os.dup2(null, 0)
    os.close(null)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return reader, writer


def serve_stdio() -> None:
    global _server
    reader, writer = protocol_streams()
    _server = Server(reader, writer)
    _server.serve()
