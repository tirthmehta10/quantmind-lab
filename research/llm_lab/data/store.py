"""
Raw store: the only way bytes from the internet enter the lab.

    store = RawStore()
    got = store.fetch("frb_h15", "h15_2026-12-13.csv", url, purpose="quant", max_bytes=1_000_000)
    got.path, got.sha256, got.bytes, got.from_cache

What fetch() guarantees, in this order:

 1. Licence gate. registry.require(source_id, purpose) must pass, so a source
    that is rejected, undecided or not registered cannot be downloaded.
 2. Size budget. The caller states the most it expects (max_bytes). A response
    that is larger is aborted and removed. The store also refuses to pass
    ASK_ABOVE_BYTES (2 GB) in total: beyond that the user is asked first.
 3. Politeness. At most one request per site every min_interval seconds, an
    honest User-Agent, a few retries with growing pauses on 429 / 5xx, and no
    retry at all on 401 / 403 / 404: a refusal is an answer, not an obstacle.
    The pacing is shared by every process on this machine: the time of the
    last request to a site is kept in a small lock file, so two workers
    started side by side still add up to the same rate, not twice the rate.
 4. Integrity. The body is hashed (SHA-256) while it streams to "<name>.part",
    compared with expect_sha256 when the publisher gives one, and only then
    renamed into place, so a half-written file can never be mistaken for data.
 5. Provenance. One line is appended to <source>/manifest.jsonl: URL, hash,
    size, time, licence at the time of download. verify() re-hashes the files
    against it later.

Raw files are kept exactly as served. Cleaning and joining happen downstream,
so every derived dataset can be rebuilt from, and traced to, these bytes.

The User-Agent never contains anything personal by default. A service that
asks for a contact (SEC EDGAR does) gets one only if the user provides it in
the environment or in the repository's .env file (env_value below reads the
one key it is asked for and nothing else). Such a header is marked private:
it is never written to the manifest, and a redirect that would carry it to a
different site is refused.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable
from urllib.parse import urlsplit

from research.llm_lab.data import registry

DOWNLOADS = Path(__file__).resolve().parent / "downloads"
REPO_ROOT = Path(__file__).resolve().parents[3]
ASK_ABOVE_BYTES = 2 * 1024**3            # project rule: ask the user before downloading more than ~2 GB
DEFAULT_USER_AGENT = "llm-lab-data/0.3 (local research client; python-urllib)"
CHUNK = 1 << 20                          # read 1 MiB at a time: memory use does not depend on file size
NO_RETRY = (400, 401, 403, 404, 410)


class BudgetError(RuntimeError):
    """A download would exceed the size the caller declared, or the store's total budget."""


class FetchError(RuntimeError):
    """The download failed, or its content did not match the expected hash."""


@dataclass(frozen=True)
class Fetched:
    source_id: str
    name: str
    path: Path
    url: str
    sha256: str
    bytes: int
    fetched_at: str
    from_cache: bool


def env_value(key: str, env_file: str | Path | None = None) -> str | None:
    """
    The value of one setting: from the process environment if it is set there,
    otherwise from the repository's .env file. Only the requested key is read,
    so the bot's credentials in the same file never enter a lab process.
    """
    if os.environ.get(key):
        return os.environ[key]
    path = Path(env_file) if env_file else REPO_ROOT / ".env"
    if not path.exists():
        return None
    for line in path.read_text(encoding="utf-8").splitlines():
        match = re.match(rf"\s*(?:export\s+)?{re.escape(key)}\s*=\s*(.*?)\s*$", line)
        if match:
            value = match.group(1)
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                value = value[1:-1]
            return value or None
    return None


def site_of(url: str) -> str:
    """The registrable site of a URL: www.sec.gov and data.sec.gov are both 'sec.gov'."""
    host = urlsplit(url).hostname or ""
    return ".".join(host.split(".")[-2:])


class SameSiteRedirects(urllib.request.HTTPRedirectHandler):
    """Follow a redirect only within the same site, so a private header cannot be carried elsewhere."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if site_of(newurl) != site_of(req.full_url):
            raise urllib.error.HTTPError(newurl, code, "redirect to another site refused (private header)", headers, fp)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_PRIVATE_OPENER = urllib.request.build_opener(SameSiteRedirects)


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


class RawStore:
    def __init__(
        self,
        root: str | Path = DOWNLOADS,
        *,
        opener: Callable | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.time,
        min_interval: float = 0.5,
        budget_bytes: int = ASK_ABOVE_BYTES,
        user_agent: str | None = None,
        reg: dict | None = None,
    ) -> None:
        self.root = Path(root)
        self._open = opener or (lambda request: urllib.request.urlopen(request, timeout=120))
        self._open_private = opener or (lambda request: _PRIVATE_OPENER.open(request, timeout=120))
        self._sleep, self._clock = sleep, clock
        self.min_interval = min_interval
        self.budget_bytes = budget_bytes
        self.user_agent = user_agent or os.environ.get("LLM_LAB_USER_AGENT") or DEFAULT_USER_AGENT
        self.reg = reg
        self.spent = 0                               # bytes this object has downloaded so far
        self.requests = 0                            # connections opened (retries included)

    # ---------------------------------------------------------------- paths
    def path(self, source_id: str, name: str) -> Path:
        target = (self.root / source_id / name).resolve()
        if not target.is_relative_to((self.root / source_id).resolve()):
            raise ValueError(f"file name {name!r} escapes the store")       # e.g. "../../etc/passwd"
        return target

    def manifest_path(self, source_id: str) -> Path:
        return self.root / source_id / "manifest.jsonl"

    def manifest(self, source_id: str) -> list[dict]:
        p = self.manifest_path(source_id)
        if not p.exists():
            return []
        return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]

    def latest(self, source_id: str, name: str) -> dict | None:
        rows = [r for r in self.manifest(source_id) if r["name"] == name]
        return rows[-1] if rows else None

    def sources(self) -> list[str]:
        if not self.root.exists():
            return []
        return sorted(p.parent.name for p in self.root.glob("*/manifest.jsonl"))

    # ---------------------------------------------------------------- fetch
    def fetch(
        self,
        source_id: str,
        name: str,
        url: str,
        *,
        purpose: str,
        max_bytes: int,
        expect_sha256: str | None = None,
        headers: dict[str, str] | None = None,
        data: bytes | None = None,
        refresh: bool = False,
        retries: int = 3,
        private_headers: bool = False,
    ) -> Fetched:
        entry = registry.require(source_id, purpose, reg=self.reg)          # 1. licence gate
        target = self.path(source_id, name)
        row = self.latest(source_id, name)
        if row and target.exists() and not refresh:
            return Fetched(source_id, name, target, row["url"], row["sha256"], row["bytes"], row["fetched_at"], True)
        if self.spent + max_bytes > self.budget_bytes:                      # 2. size budget
            raise BudgetError(
                f"{source_id}/{name}: up to {max_bytes:,} bytes on top of {self.spent:,} already downloaded "
                f"passes the {self.budget_bytes:,}-byte limit. Ask the user before downloading more.")

        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_name(target.name + ".part")
        request = urllib.request.Request(url, data=data, headers={"User-Agent": self.user_agent, **(headers or {})})
        host = urlsplit(url).netloc
        opener = self._open_private if private_headers else self._open
        for attempt in range(retries + 1):
            self._pace(site_of(url))                                        # 3. politeness
            self.requests += 1
            try:
                with opener(request) as response:
                    digest, size = self._stream(response, part, max_bytes, f"{source_id}/{name}")
                    status = getattr(response, "status", 200)
                    etag = response.headers.get("ETag")
                    modified = response.headers.get("Last-Modified")
                if size:
                    break
                # An empty body is a failed download, whatever the status code says. Seen on 2026-12-18: the
                # Federal Reserve's download page answered 200 with nothing, and the good copy was replaced.
                part.unlink(missing_ok=True)
                if attempt == retries:
                    raise FetchError(f"{source_id}/{name}: {host} sent an empty body {retries + 1} times; "
                                     "the copy already stored, if any, was kept")
                self._sleep(2.0 ** attempt)
            except urllib.error.HTTPError as exc:
                if exc.code in NO_RETRY or attempt == retries:
                    raise FetchError(f"{source_id}/{name}: HTTP {exc.code} from {host}") from exc
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                pause = float(retry_after) if retry_after and retry_after.isdigit() else 2.0 ** attempt
                self._sleep(min(pause, 60.0))
            except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                if attempt == retries:
                    raise FetchError(f"{source_id}/{name}: {exc}") from exc
                self._sleep(2.0 ** attempt)

        self.spent += size
        if expect_sha256 and digest != expect_sha256:                       # 4. integrity
            part.unlink(missing_ok=True)
            raise FetchError(f"{source_id}/{name}: SHA-256 {digest} does not match the published {expect_sha256}")
        os.replace(part, target)
        fetched_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        row = {"name": name, "url": url, "sha256": digest, "bytes": size, "fetched_at": fetched_at,       # 5. provenance
               "purpose": purpose, "licence": entry["licence"], "status": entry["status"], "http_status": status,
               "etag": etag, "last_modified": modified, "sha256_checked_against_publisher": bool(expect_sha256)}
        with open(self.manifest_path(source_id), "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        return Fetched(source_id, name, target, url, digest, size, fetched_at, False)

    def _pace(self, site: str) -> None:
        """
        Wait until min_interval seconds have passed since the last request to
        `site` by ANY process using this store directory. The timestamp lives
        in a file; an exclusive lock on it is held while waiting, so workers
        queue up one behind the other.
        """
        folder = self.root / ".rate"
        folder.mkdir(parents=True, exist_ok=True)
        with open(folder / (re.sub(r"[^A-Za-z0-9.-]", "_", site) or "unknown"), "a+", encoding="ascii") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            try:
                f.seek(0)
                text = f.read().strip()
                now = self._clock()
                wait = self.min_interval - (now - float(text)) if text else 0.0
                wait = min(max(wait, 0.0), self.min_interval)               # a clock that jumped cannot stall us
                if wait > 0:
                    self._sleep(wait)
                    now += wait
                f.seek(0)
                f.truncate()
                f.write(repr(now))
                f.flush()
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)

    def probe(self, source_id: str, url: str, *, purpose: str, headers: dict[str, str] | None = None,
              private_headers: bool = False) -> dict:
        """
        Ask how big a file is without downloading it (HTTP HEAD), so the size
        can be stated, and the user asked if needed, BEFORE a large download.
        Goes through the licence gate and the pacing like any other request.
        """
        registry.require(source_id, purpose, reg=self.reg)
        request = urllib.request.Request(url, method="HEAD", headers={"User-Agent": self.user_agent, **(headers or {})})
        self._pace(site_of(url))
        self.requests += 1
        try:
            with (self._open_private if private_headers else self._open)(request) as response:
                size = response.headers.get("Content-Length")
                return {"url": url, "bytes": int(size) if size else None, "status": getattr(response, "status", 200),
                        "last_modified": response.headers.get("Last-Modified"), "etag": response.headers.get("ETag")}
        except urllib.error.HTTPError as exc:
            raise FetchError(f"{source_id}: HTTP {exc.code} from {urlsplit(url).netloc}") from exc
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            raise FetchError(f"{source_id}: {exc}") from exc

    @staticmethod
    def _stream(response, part: Path, max_bytes: int, label: str) -> tuple[str, int]:
        declared = response.headers.get("Content-Length")
        if declared and int(declared) > max_bytes:
            raise BudgetError(f"{label}: the server announces {int(declared):,} bytes, more than the "
                              f"{max_bytes:,} declared for this download")
        h, size = hashlib.sha256(), 0
        try:
            with open(part, "wb") as f:
                while block := response.read(CHUNK):
                    size += len(block)
                    if size > max_bytes:
                        raise BudgetError(f"{label}: more than the {max_bytes:,} bytes declared for this download")
                    h.update(block)
                    f.write(block)
        except BaseException:
            part.unlink(missing_ok=True)
            raise
        return h.hexdigest(), size

    # --------------------------------------------------------------- verify
    def verify(self, source_id: str | None = None) -> list[str]:
        """Re-hash every stored file against its newest manifest line. Returns the problems found."""
        problems = []
        for sid in [source_id] if source_id else self.sources():
            newest = {r["name"]: r for r in self.manifest(sid)}             # later lines replace earlier ones
            for name, row in newest.items():
                p = self.path(sid, name)
                if not p.exists():
                    problems.append(f"{sid}/{name}: in the manifest but missing on disk")
                elif p.stat().st_size != row["bytes"] or sha256_file(p) != row["sha256"]:
                    problems.append(f"{sid}/{name}: content differs from the manifest")
        return problems
