"""Import an existing dataset into a Team server: ``robotdata upload`` (spec §10, §16).

Files go up in blocks and an interrupted upload goes on where it stopped. The server unpacks and
checks them in a separate process, shows what it found, and imports after that. An archive is
sent without its journal and versions; camera files it only refers to are sent along.
"""

from __future__ import annotations

import time
import urllib.parse
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from robotdata_sdk._util import read_json
from robotdata_sdk.storage import Layout
from robotdata_sdk.sync import Http, Transient

BLOCK = 16 * 1024 * 1024
Progress = Callable[[str, int, int], None]


class ServerRefused(RuntimeError):
    def __init__(self, status: int, body: dict[str, Any]):
        self.status, self.code = status, body.get("code") or f"HTTP_{status}"
        self.details = body.get("details") or {}
        super().__init__(f"{self.code}: {body.get('message', '')}")


def files_to_send(path: str | Path) -> dict[str, Path]:
    """{name on the server: local file}."""
    path = Path(path)
    if path.is_file():
        return {path.name: path}
    if not path.is_dir():
        raise FileNotFoundError(f"no such folder: {path}")
    layout = Layout(path)
    if layout.is_archive():
        return dict(_archive_files(layout))
    out = {}
    for p in sorted(path.rglob("*")):
        rel = p.relative_to(path)
        if p.is_file() and not any(x.startswith(".") for x in rel.parts):
            out[rel.as_posix()] = p
    if not out:
        raise FileNotFoundError(f"{path} has no files")
    return out


def _archive_files(layout: Layout) -> Iterator[tuple[str, Path]]:
    yield layout.rel(layout.marker), layout.marker
    for p in sorted((layout.root / "sources").rglob("schema*.json")):
        yield layout.rel(p), p
    for ep in layout.episode_ids():
        for p in sorted(layout.episode_dir(ep).rglob("*")):
            if p.is_file() and not p.name.startswith("."):
                yield layout.rel(p), p
        mf = layout.manifest_file(ep)
        for st in (read_json(mf).get("streams", []) if mf.exists() else []):
            src = Path(st["uri"]) if Path(st["uri"]).is_absolute() else layout.root / st["uri"]
            if src.is_file():  # a missing one is reported by the server for its episode
                yield f"media/{st['sha256']}{src.suffix.lower()}", src


class Uploader:
    def __init__(self, server: str, key: str, dataset_id: str, *, timeout: float = 120.0,
                 allow_insecure: bool = False, http: Http | None = None, tries: int = 6,
                 sleep: Callable[[float], None] = time.sleep):
        self.http = http or Http(server, key, timeout, allow_insecure)
        self.dataset_id, self.tries, self.sleep = dataset_id, tries, sleep

    def _call(self, method: str, path: str, want: tuple[int, ...] = (200, 201, 202),
              **kw: Any) -> dict[str, Any]:
        for i in range(self.tries):
            try:
                status, body = self.http.request(method, path, **kw)
                break
            except Transient as e:
                if i == self.tries - 1:
                    raise
                self.sleep(max(min(30.0, 0.5 * 2 ** i), min(e.retry_after or 0, 60)))
        if status not in want:
            raise ServerRefused(status, body)
        return body

    def send(self, path: str | Path, *, resume: str | None = None,
             progress: Progress | None = None) -> str:
        """Send the files; returns the upload's id."""
        files = files_to_send(path)
        if resume:
            up = self._call("GET", f"/uploads/{urllib.parse.quote(resume, safe='')}")
            if up["dataset_id"] != self.dataset_id:
                raise ValueError("this upload belongs to another dataset")
        else:
            up = self._call("POST", f"/datasets/{self.dataset_id}/uploads",
                            json_body={"name": Path(path).resolve().name})
        there = {f["path"]: f["bytes"] for f in up["files"]}
        total = sum(p.stat().st_size for p in files.values())
        done = 0
        for name, p in files.items():
            size = p.stat().st_size
            at = there.get(name)
            if at is None or at > size:
                at = 0
            done += at
            if there.get(name) == size:
                continue
            with open(p, "rb") as f:
                while True:
                    f.seek(at)
                    block = f.read(BLOCK)
                    got = self._call("PUT", f"/uploads/{up['id']}/files/"
                                     f"{urllib.parse.quote(name)}?offset={at}", body=block,
                                     want=(200, 201, 409),
                                     headers={"Content-Type": "application/octet-stream"})
                    if "bytes" not in got:  # an answer was lost: go on from what is there
                        if got.get("code") != "OFFSET_MISMATCH":
                            raise ServerRefused(409, got)
                        got = got["details"]
                        if got["bytes"] > size:
                            raise ServerRefused(409, {"code": "OFFSET_MISMATCH",
                                                      "message": f"{name} changed meanwhile"})
                    done += got["bytes"] - at
                    at = got["bytes"]
                    if progress:
                        progress("sent", done, total)
                    if at >= size:
                        break
        return up["id"]

    def scan(self, upload: str, timeout: float = 3600) -> dict[str, Any]:
        """What the server found: format, signals and how they would be mapped."""
        return self.wait(self._call("POST", f"/uploads/{upload}/scan")["id"], timeout)

    def start(self, upload: str, options: dict[str, Any], timeout: float = 24 * 3600
              ) -> dict[str, Any]:
        """Import; returns the report with counts and issues."""
        job = self._call("POST", f"/datasets/{self.dataset_id}/imports",
                         json_body={"upload_id": upload, **options})
        return self.wait(job["id"], timeout)

    def wait(self, job: str, timeout: float) -> dict[str, Any]:
        end, pause = time.monotonic() + timeout, 0.2
        while True:
            j = self._call("GET", f"/jobs/{job}")
            if j["status"] == "done":
                return j["result"]
            if j["status"] in ("failed", "canceled"):
                raise ServerRefused(422, j["error"] or {"code": j["status"].upper()})
            if time.monotonic() > end:
                raise TimeoutError(f"job {job} is still {j['status']}; it goes on on the server")
            self.sleep(pause)
            pause = min(3.0, pause * 1.4)


__all__ = ["ServerRefused", "Uploader", "files_to_send"]
