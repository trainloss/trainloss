from __future__ import annotations

import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from trainloss_engine import hub, system


class Recorder(ThreadingHTTPServer):
    """Answers with `target` as a redirect when it is set, and records each request."""

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), Handler)
        self.target: str | None = None
        self.seen: list[dict[str, str | None]] = []

    @property
    def address(self) -> str:
        return f"http://127.0.0.1:{self.server_port}"


class Handler(BaseHTTPRequestHandler):
    server: Recorder

    def do_GET(self) -> None:
        self.server.seen.append(
            {
                "path": self.path,
                "token": self.headers.get("Authorization"),
                "range": self.headers.get("Range"),
            }
        )
        target = self.server.target
        if target and not self.path.startswith("/renamed/"):
            self.send_response(302)
            self.send_header("Location", target)
            self.end_headers()
            return
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"weights")

    def log_message(self, format: str, *args: object) -> None:
        pass


@pytest.fixture
def servers() -> Iterator[tuple[Recorder, Recorder]]:
    pair = (Recorder(), Recorder())
    for server in pair:
        threading.Thread(target=server.serve_forever, daemon=True).start()
    yield pair
    for server in pair:
        server.shutdown()
        server.server_close()


def test_token_is_not_sent_to_the_storage_server(
    servers: tuple[Recorder, Recorder], monkeypatch: pytest.MonkeyPatch
) -> None:
    main, storage = servers
    main.target = f"{storage.address}/blob"
    monkeypatch.setenv("HF_ENDPOINT", f"{main.address}/")
    monkeypatch.setenv("HF_TOKEN", "secret")
    with hub.open_file("owner/name", "main", "model.safetensors", {"Range": "bytes=0-7"}) as file:
        assert file.read() == b"weights"
    assert main.seen == [
        {
            "path": "/owner/name/resolve/main/model.safetensors",
            "token": "Bearer secret",
            "range": "bytes=0-7",
        }
    ]
    assert storage.seen == [{"path": "/blob", "token": None, "range": "bytes=0-7"}]


def test_token_stays_for_a_renamed_repository(
    servers: tuple[Recorder, Recorder], monkeypatch: pytest.MonkeyPatch
) -> None:
    main, _ = servers
    main.target = f"{main.address}/renamed/file"
    monkeypatch.setenv("HF_ENDPOINT", main.address)
    monkeypatch.setenv("HF_TOKEN", "secret")
    hub.open_file("gpt2", "main", "config.json").close()
    assert [request["token"] for request in main.seen] == ["Bearer secret", "Bearer secret"]


def test_a_new_token_needs_no_restart(
    servers: tuple[Recorder, Recorder], monkeypatch: pytest.MonkeyPatch
) -> None:
    main, _ = servers
    monkeypatch.setenv("HF_ENDPOINT", main.address)
    monkeypatch.setenv("HF_TOKEN", "old")
    for token in ("new", None):
        system.set_token(token)
        hub.open_file("owner/name", "main", "config.json").close()
    assert [request["token"] for request in main.seen] == ["Bearer new", None]


def test_the_hub_is_the_endpoint_unless_another_is_named(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HF_ENDPOINT", raising=False)
    assert hub.endpoint() == "https://huggingface.co"
    monkeypatch.setenv("HF_ENDPOINT", "")
    assert hub.endpoint() == "https://huggingface.co"
    monkeypatch.setenv("HF_ENDPOINT", "https://hub.example/")
    assert hub.endpoint() == "https://hub.example"


def test_downloaded_files_are_found_by_branch_and_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    folder = tmp_path / "models--owner--name"
    snapshot = folder / "snapshots" / "c0ffee"
    snapshot.mkdir(parents=True)
    (snapshot / "tokenizer.json").write_text("{}", encoding="utf-8")
    (folder / "refs").mkdir()
    (folder / "refs" / "main").write_text("c0ffee", encoding="utf-8")
    assert hub.cached_file("owner/name", "main", "tokenizer.json") == snapshot / "tokenizer.json"
    assert hub.cached_file("owner/name", "c0ffee", "tokenizer.json") == snapshot / "tokenizer.json"
    assert hub.cached_file("owner/name", "main", "vocab.json") is None
    assert hub.cached_file("owner/name", "v2", "tokenizer.json") is None
    assert hub.cached_file("owner/other", "main", "tokenizer.json") is None

    monkeypatch.delenv("HF_HUB_CACHE")
    monkeypatch.setenv("HF_HOME", str(tmp_path / "home"))
    assert hub.cached_file("owner/name", "main", "tokenizer.json") is None
