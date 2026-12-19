"""Shared HTTP download helper with atomic writes, retries and stderr progress."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import requests


def download_file(
    url: str,
    dest: Path,
    *,
    params: dict | None = None,
    timeout: int = 300,
    attempts: int = 4,
    label: str | None = None,
) -> Path:
    """Download `url` to `dest` atomically (via `.part`) with exponential-backoff retries."""
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    name = label or dest.name
    for attempt in range(attempts):
        try:
            if attempt == 0:
                print(f"[geneleak] downloading {name} -> {dest}", file=sys.stderr, flush=True)
            else:
                print(
                    f"[geneleak] retrying {name} (attempt {attempt + 1}/{attempts})",
                    file=sys.stderr,
                    flush=True,
                )
            total = 0
            with requests.get(url, params=params, stream=True, timeout=timeout) as r:
                r.raise_for_status()
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        if chunk:
                            f.write(chunk)
                            total += len(chunk)
            tmp.rename(dest)
            print(
                f"[geneleak] cached {name} ({total / (1 << 20):.1f} MB)",
                file=sys.stderr,
                flush=True,
            )
            return dest
        except requests.RequestException:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            if attempt == attempts - 1:
                raise
            time.sleep(2**attempt)
    raise AssertionError("unreachable")
