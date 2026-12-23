"""Requests to the Hugging Face Hub, without the huggingface_hub package."""

from __future__ import annotations

import contextlib
import os
import urllib.request
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

HUB = "https://huggingface.co"


def endpoint() -> str:
    """The Hub's address, or a mirror's when HF_ENDPOINT names one."""
    return (os.environ.get("HF_ENDPOINT") or HUB).rstrip("/")


def cached_file(repo: str, revision: str, file: str) -> Path | None:
    """A file of a downloaded repository, or None when it is not on this computer.

    Looks where huggingface_hub keeps downloads, so nothing is fetched twice and a
    downloaded model works without a connection.
    """
    home = os.environ.get("HF_HOME") or str(Path.home() / ".cache" / "huggingface")
    cache = Path(os.environ.get("HF_HUB_CACHE") or Path(home) / "hub")
    folder = cache / f"models--{repo.replace('/', '--')}"
    commit = revision
    with contextlib.suppress(OSError):
        # A branch is a file that holds the commit it is at.
        commit = (folder / "refs" / revision).read_text(encoding="utf-8").strip()
    path = folder / "snapshots" / commit / file
    return path if path.is_file() else None


class _TokenStaysOnHub(urllib.request.HTTPRedirectHandler):
    """Drops the token when a redirect leads to another server.

    The Hub sends every request for a large file on to a storage server, and urllib copies
    all headers of the first request to the next one.
    """

    def redirect_request(
        self, req: urllib.request.Request, fp: Any, code: int, msg: str, headers: Any, newurl: str
    ) -> urllib.request.Request | None:
        following = super().redirect_request(req, fp, code, msg, headers, newurl)
        if following is not None and urlsplit(newurl)[:2] != urlsplit(req.full_url)[:2]:
            following.remove_header("Authorization")
        return following


_opener = urllib.request.build_opener(_TokenStaysOnHub)


def open_file(
    repo: str, revision: str, file: str, headers: dict[str, str] | None = None, timeout: float = 120
) -> Any:
    """Opens a file of a repository. The caller closes the response."""
    request = urllib.request.Request(
        f"{endpoint()}/{repo}/resolve/{revision}/{file}",
        headers={"User-Agent": "trainloss-engine", **(headers or {})},
    )
    token = os.environ.get("HF_TOKEN")
    if token:
        request.add_header("Authorization", f"Bearer {token}")
    return _opener.open(request, timeout=timeout)
