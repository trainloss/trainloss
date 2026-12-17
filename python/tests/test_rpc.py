from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from pathlib import Path

from trainloss_engine.rpc import MissingDependency, Server, join_names, method


@method("test.add")
def add(a: int, b: int) -> int:
    return a + b


def run(lines: list[str]) -> list[dict[str, object]]:
    reader = io.StringIO("\n".join(lines) + "\n")
    writer = io.StringIO()
    Server(reader, writer, workers=1).serve()
    return [json.loads(line) for line in writer.getvalue().splitlines()]


def test_join_names_lists_names_in_a_sentence() -> None:
    assert join_names(["numpy"]) == "numpy"
    assert join_names(["jupyter_client", "ipykernel"]) == "jupyter_client and ipykernel"
    assert join_names(["numpy", "torch", "transformers"]) == "numpy, torch and transformers"


def test_missing_dependency_names_the_packages() -> None:
    error = MissingDependency(["numpy", "torch", "transformers"], "The Inference view")
    assert str(error) == "The Inference view needs the numpy, torch and transformers packages"
    assert error.data == {"packages": ["numpy", "torch", "transformers"]}
    assert str(MissingDependency(["pyarrow"], "Reading Parquet files")) == (
        "Reading Parquet files needs the pyarrow package"
    )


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


# Registers a method that writes to the standard handles the way native code would, then
# serves the protocol over the process's real stdin and stdout.
NATIVE_SCRIPT = """
import os
from trainloss_engine.rpc import method, serve_stdio

@method("test.native")
def native() -> dict:
    os.write(1, b"printed by native code")
    # Standard input is the null device, so this returns at once instead of
    # reading the protocol pipe.
    return {"stdin": os.read(0, 1).decode()}

serve_stdio()
"""


def test_standard_handles_do_not_touch_the_protocol() -> None:
    source = Path(__file__).resolve().parents[1] / "src"
    env = {**os.environ, "PYTHONPATH": str(source)}
    requests = [
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "test.native"}),
        json.dumps({"jsonrpc": "2.0", "id": 2, "method": "test.native"}),
    ]
    completed = subprocess.run(
        [sys.executable, "-c", NATIVE_SCRIPT],
        input="\n".join(requests) + "\n",
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
        check=True,
    )
    responses = [json.loads(line) for line in completed.stdout.splitlines()]
    assert sorted(response["id"] for response in responses) == [1, 2]
    assert all(response["result"] == {"stdin": ""} for response in responses)
    assert "printed by native code" in completed.stderr
