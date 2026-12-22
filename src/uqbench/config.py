"""Loading of the dataset configuration and resolution of file locations."""

from pathlib import Path

import yaml

CONFIG_FILE = Path("config") / "datasets.yaml"
RAW_DIR = Path("data") / "raw"
PROCESSED_DIR = Path("data") / "processed"
REPORT_FILE = Path("data") / "reports" / "cleanup_summary.csv"
REPORT_DIR = Path("data") / "reports" / "cleanup"  # one file per dataset


def load_config(root: Path) -> dict:
    """Read ``config/datasets.yaml`` under the repository root."""
    with open(root / CONFIG_FILE) as file:
        return yaml.safe_load(file)


def partitioned(datasets: dict, scheme: str) -> list[str]:
    """Return the datasets that a split scheme partitions and trains on, in the order of the configuration.

    A dataset marked ``split: false`` keeps a partition of its own, and one with
    ``schemes: [...]`` exists in those schemes only.
    """
    return [name for name, spec in datasets.items() if spec.get("split", True) and scheme in spec.get("schemes", [scheme])]


def source_path(root: Path, source: dict) -> Path:
    """Return where a source file lives: in the repository or under ``data/raw``."""
    if "path" in source:
        return root / source["path"]
    return root / RAW_DIR / source["filename"]


# Keys of a source that only verify it (`uqbench verify-stokes`, `verify-hub`) or say how to get it: not what cleaning reads.
VERIFICATION_ONLY = ("supplement", "hub", "manual")


def source_params(source: dict) -> dict:
    """Return the source without what only verifies it: the parameters that make a dataset be cleaned again."""
    return {key: value for key, value in source.items() if key not in VERIFICATION_ONLY}


def downloadable(sources: dict) -> dict[str, str]:
    """Return filename -> source name for the files that a script downloads (not those kept in the repository or placed by hand)."""
    return {source["filename"]: name for name, source in sources.items() if "path" not in source and "manual" not in source}
