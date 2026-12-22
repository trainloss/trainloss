from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("jupyter_client")
pytest.importorskip("ipykernel")

from trainloss_engine import notebook


class Recorder:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []
        self.changed = threading.Condition()

    def __call__(self, method_name: str, params: dict[str, Any]) -> None:
        with self.changed:
            self.events.append((method_name, params))
            self.changed.notify_all()

    def wait_done(self, cell: str, timeout: float = 30) -> None:
        deadline = time.monotonic() + timeout
        with self.changed:
            while not any(
                name == "notebook.cell" and params["cell"] == cell and params["state"] == "done"
                for name, params in self.events
            ):
                remaining = deadline - time.monotonic()
                assert remaining > 0, f"cell {cell} did not finish"
                self.changed.wait(remaining)

    def wait_question(self, cell: str, timeout: float = 30) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        with self.changed:
            while True:
                asked = [
                    params
                    for name, params in self.events
                    if name == "notebook.input" and params["cell"] == cell
                ]
                if asked:
                    return asked[-1]
                remaining = deadline - time.monotonic()
                assert remaining > 0, f"cell {cell} asked nothing"
                self.changed.wait(remaining)

    def outputs(self, cell: str) -> list[dict[str, Any]]:
        return [
            params["output"]
            for name, params in self.events
            if name == "notebook.output" and params["cell"] == cell and "output" in params
        ]


@pytest.fixture
def kernel(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[str, Recorder]]:
    recorder = Recorder()
    monkeypatch.setattr(notebook, "notify", recorder)
    started = notebook.start(str(tmp_path))
    yield started["kernel"], recorder
    notebook.shutdown(started["kernel"])


def test_runs_cells_and_streams_outputs(kernel: tuple[str, Recorder], tmp_path: Path) -> None:
    kernel_id, recorder = kernel
    notebook.execute(kernel_id, "a", "import os\nprint(os.getcwd())\n40 + 2")
    recorder.wait_done("a")
    outputs = recorder.outputs("a")
    assert outputs[0]["output_type"] == "stream"
    assert Path(outputs[0]["text"].strip()).resolve() == tmp_path.resolve()
    assert outputs[1]["output_type"] == "execute_result"
    assert outputs[1]["data"]["text/plain"] == "42"
    counts = [
        params.get("executionCount")
        for name, params in recorder.events
        if name == "notebook.cell" and params["state"] == "running"
    ]
    assert counts == [1]


def test_an_error_skips_queued_cells_and_keeps_state(kernel: tuple[str, Recorder]) -> None:
    kernel_id, recorder = kernel
    notebook.execute(kernel_id, "a", "x = 5")
    notebook.execute(kernel_id, "b", "1 / 0")
    # Queued behind the error, as in Run all: the kernel skips it.
    notebook.execute(kernel_id, "c", "x * 3")
    recorder.wait_done("c")
    error = recorder.outputs("b")[0]
    assert error["output_type"] == "error" and error["ename"] == "ZeroDivisionError"
    assert recorder.outputs("c") == []
    notebook.execute(kernel_id, "d", "x * 2")
    recorder.wait_done("d")
    assert recorder.outputs("d")[0]["data"]["text/plain"] == "10"


def test_interrupt_stops_a_running_cell(kernel: tuple[str, Recorder]) -> None:
    kernel_id, recorder = kernel
    notebook.execute(kernel_id, "slow", "import time\nfor _ in range(600): time.sleep(0.1)")
    time.sleep(1.5)
    notebook.interrupt(kernel_id)
    recorder.wait_done("slow", timeout=20)
    assert recorder.outputs("slow")[-1]["ename"] == "KeyboardInterrupt"


def test_answers_what_a_cell_asks(kernel: tuple[str, Recorder]) -> None:
    kernel_id, recorder = kernel
    notebook.execute(kernel_id, "a", "name = input('Name? ')\nprint('Hello', name)")
    asked = recorder.wait_question("a")
    assert (asked["prompt"], asked["password"]) == ("Name? ", False)
    notebook.answer(kernel_id, "Ada")
    recorder.wait_done("a")
    assert recorder.outputs("a")[-1]["text"] == "Hello Ada\n"
    notebook.execute(kernel_id, "b", "import getpass\nlen(getpass.getpass('Token: '))")
    assert recorder.wait_question("b")["password"] is True
    notebook.answer(kernel_id, "secret")
    recorder.wait_done("b")
    assert recorder.outputs("b")[-1]["data"]["text/plain"] == "6"


def test_a_question_can_be_interrupted(kernel: tuple[str, Recorder]) -> None:
    kernel_id, recorder = kernel
    notebook.execute(kernel_id, "a", "input('First? ')")
    recorder.wait_question("a")
    notebook.interrupt(kernel_id)
    recorder.wait_done("a")
    assert recorder.outputs("a")[-1]["ename"] == "KeyboardInterrupt"
    # An answer that comes too late is not taken for the next question.
    notebook.answer(kernel_id, "late")
    notebook.execute(kernel_id, "b", "input('Second? ')")
    recorder.wait_question("b")
    notebook.answer(kernel_id, "in time")
    recorder.wait_done("b")
    assert recorder.outputs("b")[-1]["data"]["text/plain"] == "'in time'"


def test_restart_clears_state(kernel: tuple[str, Recorder]) -> None:
    kernel_id, recorder = kernel
    notebook.execute(kernel_id, "a", "y = 1")
    recorder.wait_done("a")
    notebook.restart(kernel_id)
    notebook.execute(kernel_id, "b", "y")
    recorder.wait_done("b")
    assert recorder.outputs("b")[0]["ename"] == "NameError"
    assert ("notebook.kernel", {"kernel": kernel_id, "state": "restarted"}) in recorder.events


def test_reports_display_ids(kernel: tuple[str, Recorder]) -> None:
    kernel_id, recorder = kernel
    code = "from IPython.display import display\nh = display('a', display_id=True)\nh.update('b')"
    notebook.execute(kernel_id, "a", code)
    recorder.wait_done("a")
    shown = [
        params
        for name, params in recorder.events
        if name == "notebook.output" and params["cell"] == "a"
    ]
    assert [params["update"] for params in shown] == [False, True]
    assert shown[0]["displayId"] == shown[1]["displayId"]
    assert shown[1]["output"]["data"]["text/plain"] == "'b'"


def test_keeps_output_that_arrives_after_a_cell_finishes(kernel: tuple[str, Recorder]) -> None:
    kernel_id, recorder = kernel
    code = "import threading\nthreading.Timer(0.5, lambda: print('late', flush=True)).start()"
    notebook.execute(kernel_id, "a", code)
    recorder.wait_done("a")
    deadline = time.monotonic() + 10
    while not recorder.outputs("a") and time.monotonic() < deadline:
        time.sleep(0.1)
    assert recorder.outputs("a")[0]["text"] == "late\n"


def test_to_output_matches_nbformat() -> None:
    assert notebook.to_output("stream", {"name": "stderr", "text": "x"}) == {
        "output_type": "stream",
        "name": "stderr",
        "text": "x",
    }
    result = notebook.to_output(
        "execute_result", {"data": {"text/plain": "1"}, "execution_count": 3}
    )
    assert result == {
        "output_type": "execute_result",
        "data": {"text/plain": "1"},
        "metadata": {},
        "execution_count": 3,
    }
    assert notebook.to_output("update_display_data", {"data": {}})["output_type"] == "display_data"
