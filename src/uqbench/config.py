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


def source_path(root: Path, source: dict) -> Path:
    """Return where a source file lives: in the repository or under ``data/raw``."""
    if "path" in source:
        return root / source["path"]
    return root / RAW_DIR / source["filename"]
