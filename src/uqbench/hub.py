"""Check a file of molecules against the Broad Drug Repurposing Hub, from which its structures come."""

from pathlib import Path

import pandas as pd

from .config import load_config, source_path
from .fetch import fetch_source


def read_hub(path: Path) -> pd.DataFrame:
    """Read a sample-annotation file of the Hub: tab separated, a few comment lines (``!``) first. All text."""
    with open(path, encoding="utf-8") as file:
        comments = 0
        for line in file:
            if not line.startswith("!"):
                break
            comments += 1
    return pd.read_csv(path, sep="\t", skiprows=comments, dtype=str, keep_default_na=False, encoding="utf-8")


def discrepancies(frame: pd.DataFrame, table: pd.DataFrame, id_column: str, smiles_column: str) -> list[str]:
    """Return a line for each molecule of ``frame`` that the Hub does not have, or has with another structure.

    The Hub's identifier (``broad_id``) and structure (``smiles``) are compared as text, with nothing normalized: the
    file under check is meant to hold the Hub's strings.
    """
    structures = table.groupby("broad_id")["smiles"].agg(set).to_dict()
    found = []
    for identifier, smiles in zip(frame[id_column], frame[smiles_column]):
        if identifier not in structures:
            found.append(f"{identifier}: not in the Hub")
        elif structures[identifier] != {smiles}:
            found.append(f"{identifier}: {smiles!r} in the file, {sorted(structures[identifier])!r} in the Hub")
    return found


def verify_hub(root: Path) -> int:
    """Check every source that names a Hub file against it. Return 0 if all match, 1 otherwise."""
    config = load_config(root)["sources"]
    status = 0
    for name, source in config.items():
        if "hub" not in source:
            continue
        spec = source["hub"]
        fetch_source(root, config[spec["source"]])  # downloaded if absent, in any case checked against its checksum
        frame = pd.read_csv(source_path(root, source), encoding="utf-8-sig", dtype=str, keep_default_na=False)
        found = discrepancies(frame, read_hub(source_path(root, config[spec["source"]])), spec["id"], spec["smiles"])
        if found:
            print(f"{name}: {len(found)} of {len(frame)} molecules DIFFER FROM {spec['source']}")
            for line in found:
                print(f"  {line}")
            status = 1
        else:
            print(f"{name}: {len(frame)} molecules match {spec['source']}")
    return status
