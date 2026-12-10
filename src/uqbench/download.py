"""Checksum-verified file downloads."""

import hashlib
import shutil
import urllib.request
from pathlib import Path

USER_AGENT = "uqbench-fetch"


class ChecksumError(RuntimeError):
    """A file's SHA-256 does not match the pinned value."""


def sha256_of(path: Path) -> str:
    """Return the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(path: Path, expected: str) -> None:
    """Raise ChecksumError unless the file has the expected SHA-256."""
    actual = sha256_of(path)
    if actual != expected:
        raise ChecksumError(f"{path}: expected sha256 {expected}, got {actual}")


def install_verified(partial: Path, path: Path, sha256: str) -> None:
    """Move a freshly written file into place if its checksum is right; else delete it."""
    try:
        verify(partial, sha256)
    except ChecksumError:
        partial.unlink()
        raise
    partial.replace(path)


def download(url: str, path: Path, sha256: str) -> bool:
    """Download a file unless a verified copy exists. Return True if downloaded."""
    if path.exists() and sha256_of(path) == sha256:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=300) as response, open(partial, "wb") as file:
        shutil.copyfileobj(response, file)
    install_verified(partial, path, sha256)
    return True
