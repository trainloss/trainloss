"""Jupyter kernels for notebooks.

Each kernel runs `ipykernel` in the engine's own interpreter, so a notebook sees the same
packages as the rest of the app. `notebook.execute` returns as soon as the code is sent;
outputs arrive as notifications while the cell runs:

- `notebook.output`: one nbformat output (stream, display_data, execute_result, error)
  or a `clear_output` request, for a cell. A display with an id carries `displayId`, and
  `update` when it replaces the outputs shown earlier with that id;
- `notebook.input`: a running cell asks for a line of text, as `input()` does, and waits for
  `notebook.answer`. `password` says not to show what is typed;
- `notebook.cell`: a cell's execution count when it starts, and `done` when the kernel is
  idle again;
- `notebook.kernel`: `started`, `restarted`, `dead` or `stopped`.

Kernels stop with `notebook.shutdown` and when the engine exits.
"""

from __future__ import annotations

import atexit
import importlib.util
import os
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from queue import Empty, Queue
from typing import Any

from .rpc import INVALID_PARAMS, EngineError, MissingDependency, method, notify

REQUIRED = ("jupyter_client", "ipykernel")
START_TIMEOUT = 60
# Requests remembered for output that arrives after a cell finishes, such as from threads.
MAX_OWNERS = 500
OUTPUT_TYPES = {"stream", "display_data", "update_display_data", "execute_result", "error"}


@dataclass
class Kernel:
    id: str
    manager: Any
    client: Any
    # Requests still running, by message id.
    cells: dict[str, str] = field(default_factory=dict)
    # The cell of every recent request, oldest first.
    owners: dict[str, str] = field(default_factory=dict)
    stopping: threading.Event = field(default_factory=threading.Event)
    # zmq sockets are not thread-safe. The listener thread alone reads iopub; RPC threads
    # take this lock to use the shell channel.
    shell: threading.Lock = field(default_factory=threading.Lock)
    thread: threading.Thread | None = None
    # kernel_info requests sent after a restart, set once their messages reach iopub.
    probes: dict[str, threading.Event] = field(default_factory=dict)
    # Answers to `input()`. The questions thread alone uses the stdin channel, and sends them.
    answers: Queue[str] = field(default_factory=Queue)
    questions: threading.Thread | None = None


_kernels: dict[str, Kernel] = {}
_lock = threading.Lock()


def _require() -> None:
    absent = [name for name in REQUIRED if importlib.util.find_spec(name) is None]
    if absent:
        raise MissingDependency(absent, "Running notebooks")


def _kernel(kernel: str) -> Kernel:
    with _lock:
        found = _kernels.get(kernel)
    if found is None:
        raise EngineError("The kernel is not running", INVALID_PARAMS)
    return found


def to_output(msg_type: str, content: dict[str, Any]) -> dict[str, Any]:
    """Converts an iopub message to an nbformat output."""
    if msg_type == "stream":
        return {
            "output_type": "stream",
            "name": content.get("name", "stdout"),
            "text": content.get("text", ""),
        }
    if msg_type == "error":
        return {
            "output_type": "error",
            "ename": content.get("ename", ""),
            "evalue": content.get("evalue", ""),
            "traceback": content.get("traceback", []),
        }
    output: dict[str, Any] = {
        "output_type": "display_data" if msg_type == "update_display_data" else msg_type,
        "data": content.get("data", {}),
        "metadata": content.get("metadata", {}),
    }
    if msg_type == "execute_result":
        output["execution_count"] = content.get("execution_count")
    return output


def _listen(kernel: Kernel) -> None:
    """Forwards iopub messages for cells of this kernel until it stops."""
    checks = 0
    while not kernel.stopping.is_set():
        try:
            message = kernel.client.get_iopub_msg(timeout=0.5)
        except Empty:
            checks += 1
            if checks % 10 == 0 and not kernel.manager.is_alive() and not kernel.stopping.is_set():
                for running in list(kernel.cells.values()):
                    notify("notebook.cell", {"kernel": kernel.id, "cell": running, "state": "done"})
                kernel.cells.clear()
                notify("notebook.kernel", {"kernel": kernel.id, "state": "dead"})
                return
            continue
        except Exception:
            # The channels close while the kernel stops.
            if kernel.stopping.is_set():
                return
            continue
        parent = message.get("parent_header", {}).get("msg_id")
        probe = kernel.probes.get(parent) if parent else None
        if probe is not None:
            probe.set()
            continue
        cell = kernel.owners.get(parent) if parent else None
        if cell is None:
            continue
        msg_type = message.get("msg_type") or message.get("header", {}).get("msg_type")
        content = message.get("content", {})
        if msg_type in OUTPUT_TYPES:
            params: dict[str, Any] = {
                "kernel": kernel.id,
                "cell": cell,
                "output": to_output(msg_type, content),
            }
            display_id = (content.get("transient") or {}).get("display_id")
            if display_id:
                params["displayId"] = display_id
                params["update"] = msg_type == "update_display_data"
            notify("notebook.output", params)
        elif msg_type == "clear_output":
            notify(
                "notebook.output",
                {
                    "kernel": kernel.id,
                    "cell": cell,
                    "clear": True,
                    "wait": bool(content.get("wait")),
                },
            )
        elif msg_type == "execute_input" and parent in kernel.cells:
            notify(
                "notebook.cell",
                {
                    "kernel": kernel.id,
                    "cell": cell,
                    "state": "running",
                    "executionCount": content.get("execution_count"),
                },
            )
        elif (
            msg_type == "status"
            and content.get("execution_state") == "idle"
            and kernel.cells.pop(parent, None) is not None
        ):
            notify("notebook.cell", {"kernel": kernel.id, "cell": cell, "state": "done"})


def _pass_questions(kernel: Kernel) -> None:
    """Passes what cells ask with `input()` to the app, and its answers back."""
    while not kernel.stopping.is_set():
        try:
            message = kernel.client.get_stdin_msg(timeout=0.5)
        except Empty:
            continue
        except Exception:
            # The channels close while the kernel stops.
            if kernel.stopping.is_set():
                return
            continue
        request = message.get("parent_header", {}).get("msg_id")
        cell = kernel.cells.get(request)
        if cell is None:
            continue
        content = message.get("content", {})
        while not kernel.answers.empty():
            kernel.answers.get_nowait()
        notify(
            "notebook.input",
            {
                "kernel": kernel.id,
                "cell": cell,
                "prompt": content.get("prompt", ""),
                "password": bool(content.get("password")),
            },
        )
        # An interrupt or a restart ends the cell without an answer.
        while request in kernel.cells and not kernel.stopping.is_set():
            try:
                kernel.client.input(kernel.answers.get(timeout=0.2))
                break
            except Empty:
                continue


@method("notebook.start")
def start(cwd: str | None = None) -> dict[str, Any]:
    _require()
    if sys.platform == "win32":
        import asyncio

        # pyzmq's asyncio support needs the selector event loop on Windows.
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    from jupyter_client.kernelspec import KernelSpec, KernelSpecManager
    from jupyter_client.manager import KernelManager

    class EngineKernelSpecs(KernelSpecManager):
        """Always runs ipykernel in the engine's interpreter."""

        def get_kernel_spec(self, kernel_name: str) -> KernelSpec:
            return KernelSpec(
                argv=[sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
                display_name="Python",
                language="python",
            )

    folder = cwd if cwd and Path(cwd).is_dir() else None
    manager = KernelManager(kernel_name="python3", kernel_spec_manager=EngineKernelSpecs())
    manager.start_kernel(cwd=folder, env={**os.environ, "PYDEVD_DISABLE_FILE_VALIDATION": "1"})
    client = manager.blocking_client()
    client.start_channels()
    try:
        client.wait_for_ready(timeout=START_TIMEOUT)
    except RuntimeError as error:
        client.stop_channels()
        manager.shutdown_kernel(now=True)
        raise EngineError(f"The kernel did not start: {error}") from error
    kernel = Kernel(id=uuid.uuid4().hex, manager=manager, client=client)
    kernel.thread = threading.Thread(
        target=_listen, args=(kernel,), name="kernel-iopub", daemon=True
    )
    kernel.thread.start()
    kernel.questions = threading.Thread(
        target=_pass_questions, args=(kernel,), name="kernel-stdin", daemon=True
    )
    kernel.questions.start()
    with _lock:
        _kernels[kernel.id] = kernel
    notify("notebook.kernel", {"kernel": kernel.id, "state": "started"})
    return {"kernel": kernel.id, "python": sys.version.split()[0]}


@method("notebook.execute")
def execute(kernel: str, cell: str, code: str) -> dict[str, Any]:
    """Sends code to the kernel. Outputs and completion arrive as notifications."""
    found = _kernel(kernel)
    content = {
        "code": code,
        "silent": False,
        "store_history": True,
        "user_expressions": {},
        "allow_stdin": True,
        "stop_on_error": True,
    }
    # Record the cell before sending, so no reply can arrive before it is known.
    message = found.client.session.msg("execute_request", content)
    msg_id: str = message["header"]["msg_id"]
    found.cells[msg_id] = cell
    found.owners[msg_id] = cell
    while len(found.owners) > MAX_OWNERS:
        found.owners.pop(next(iter(found.owners)))
    with found.shell:
        found.client.shell_channel.send(message)
    return {"messageId": msg_id}


@method("notebook.answer")
def answer(kernel: str, text: str) -> None:
    """Answers the `input()` a cell is waiting on."""
    _kernel(kernel).answers.put(text)


@method("notebook.interrupt")
def interrupt(kernel: str) -> None:
    _kernel(kernel).manager.interrupt_kernel()


@method("notebook.restart")
def restart(kernel: str) -> None:
    found = _kernel(kernel)
    for cell in list(found.cells.values()):
        notify("notebook.cell", {"kernel": found.id, "cell": cell, "state": "done"})
    found.cells.clear()
    found.manager.restart_kernel(now=True)
    _wait_ready(found)
    notify("notebook.kernel", {"kernel": found.id, "state": "restarted"})


def _wait_ready(found: Kernel) -> None:
    """Waits until the restarted kernel answers on the shell channel and on iopub.

    The iopub socket reconnects to the new kernel on its own, and zmq drops messages
    published before it does. A cell run in that gap would never report that it finished,
    so kernel_info requests are sent until the listener sees one of them on iopub.
    """
    deadline = time.monotonic() + START_TIMEOUT
    while time.monotonic() < deadline:
        heard = threading.Event()
        # Registered before sending, so the listener knows the request when its status arrives.
        message = found.client.session.msg("kernel_info_request")
        request: str = message["header"]["msg_id"]
        found.probes[request] = heard
        with found.shell:
            found.client.shell_channel.send(message)
            answered = _shell_reply(found, request, deadline)
        try:
            if answered and heard.wait(timeout=1):
                return
        finally:
            found.probes.pop(request, None)
    raise EngineError("The kernel did not restart")


def _shell_reply(found: Kernel, request: str, deadline: float) -> bool:
    """Reads the shell channel until the reply to `request` arrives or time runs out."""
    while time.monotonic() < deadline:
        try:
            reply = found.client.get_shell_msg(timeout=0.5)
        except Empty:
            continue
        if reply.get("parent_header", {}).get("msg_id") == request:
            return True
    return False


def _stop(found: Kernel) -> None:
    found.stopping.set()
    try:
        found.client.stop_channels()
    finally:
        if found.manager.is_alive():
            found.manager.shutdown_kernel(now=True)
    for thread in (found.thread, found.questions):
        if thread is not None:
            thread.join(timeout=2)


@method("notebook.shutdown")
def shutdown(kernel: str) -> None:
    with _lock:
        found = _kernels.pop(kernel, None)
    if found is None:
        return
    _stop(found)
    notify("notebook.kernel", {"kernel": kernel, "state": "stopped"})


@atexit.register
def _shutdown_all() -> None:
    with _lock:
        kernels = list(_kernels.values())
        _kernels.clear()
    for found in kernels:
        try:
            _stop(found)
        except Exception:
            # Stop the rest even if one fails while the engine exits.
            continue
