"""Retrieve the raw data files and verify them against pinned checksums."""

from pathlib import Path

from .config import load_config, source_path
from .download import ChecksumError, download, verify


def fetch_source(root: Path, source: dict) -> str:
    """Make one source file available and verified. Return what was done."""
    path = source_path(root, source)
    if "url" not in source:
        # Kept in the repository, or placed by hand (``manual``: the instructions): nothing to download, only to verify.
        if "manual" in source and not path.exists():
            raise FileNotFoundError(f"{path} is not in place. {source['manual']}")
        verify(path, source["sha256"])
        return "verified (placed by hand)" if "manual" in source else "verified (in repository)"
    return "downloaded" if download(source["url"], path, source["sha256"]) else "already present"


def fetch_all(root: Path, names: list[str] | None = None) -> None:
    """Fetch the named sources, or every source if no names are given.

    A source that is placed by hand (``manual``) may be missing when every source is fetched: that is said, and the
    others go on. One with another checksum is said too, and is an error once the others have been fetched.
    """
    sources = load_config(root)["sources"]
    wrong = []
    for name in names or sources:
        try:
            print(f"{name}: {fetch_source(root, sources[name])}")
        except FileNotFoundError:
            if names or "manual" not in sources[name]:  # only a file placed by hand may be missing
                raise
            print(f"{name}: not in place. {sources[name]['manual']}")  # needed only to verify others
        except ChecksumError:
            if names or "manual" not in sources[name]:
                raise
            print(f"{name}: has another checksum than the pinned one")
            wrong.append(name)
    if wrong:
        raise ChecksumError(f"{', '.join(wrong)}: not the pinned file; save it again from the publisher")
