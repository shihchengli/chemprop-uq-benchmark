"""Retrieve the raw data files and verify them against pinned checksums."""

from pathlib import Path

from .config import load_config, source_path
from .download import download, verify


def fetch_source(root: Path, source: dict) -> str:
    """Make one source file available and verified. Return what was done."""
    path = source_path(root, source)
    if "url" not in source:
        # Kept in the repository: nothing to download, only to verify.
        verify(path, source["sha256"])
        return "verified (in repository)"
    return "downloaded" if download(source["url"], path, source["sha256"]) else "already present"


def fetch_all(root: Path, names: list[str] | None = None) -> None:
    """Fetch the named sources, or every source if no names are given."""
    sources = load_config(root)["sources"]
    for name in names or sources:
        print(f"{name}: {fetch_source(root, sources[name])}")
