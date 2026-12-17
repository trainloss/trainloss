from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from pathlib import Path

from trainloss_engine.rpc import Server, method


@method("test.add")
def add(a: int, b: int) -> int:
    return a + b


def run(lines: list[str]) -> list[dict[str, object]]:
    reader = io.StringIO("\n".join(lines) + "\n")
    writer = io.StringIO()
    Server(reader, writer, workers=1).serve()
    return [json.loads(line) for line in writer.getvalue().splitlines()]


def test_calls_a_method() -> None:
    [response] = run(
        [json.dumps({"jsonrpc": "2.0", "id": 1, "method": "test.add", "params": {"a": 2, "b": 3}})]
    )
    assert response == {"jsonrpc": "2.0", "id": 1, "result": 5}


def test_reports_unknown_methods() -> None:
    [response] = run([json.dumps({"jsonrpc": "2.0", "id": 2, "method": "nope"})])
    assert response["error"]["code"] == -32601  # type: ignore[index]


def test_reports_bad_params() -> None:
    [response] = run(
        [json.dumps({"jsonrpc": "2.0", "id": 3, "method": "test.add", "params": {"a": 1}})]
    )
    assert response["error"]["code"] == -32602  # type: ignore[index]


def test_reports_invalid_json() -> None:
    [response] = run(["{not json"])
    assert response["error"]["code"] == -32700  # type: ignore[index]


def test_engine_process_answers_system_info() -> None:
    source = Path(__file__).resolve().parents[1] / "src"
    env = {**os.environ, "PYTHONPATH": str(source)}
    request = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "system.info"}) + "\n"
    completed = subprocess.run(
        [sys.executable, "-m", "trainloss_engine"],
        input=request,
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
        check=True,
    )
    response = json.loads(completed.stdout.strip().splitlines()[0])
    assert response["id"] == 1
    assert response["result"]["python"]["executable"]
    assert "system.info" in response["result"]["methods"]
