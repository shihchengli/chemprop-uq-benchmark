"""Deterministic cleanup of the raw datasets.

Every dataset goes through the same steps:

1. Keep only the rows selected by the dataset's filters.
2. Drop rows that have no target value.
3. Parse each SMILES with RDKit and replace it with RDKit's canonical SMILES
   (stereochemistry kept). Rows that cannot be parsed, or that have no heavy
   atom, are dropped.
4. Merge repeated molecules, taking the median of each target.
5. Give each molecule an id derived from its canonical SMILES and sort by it,
   so the output does not depend on the order of the raw file.

Nothing else is changed: salts and other multi-fragment entries are kept as
they are (and counted in the report), and charges are not neutralized.
"""

import hashlib
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger

from .config import PROCESSED_DIR, REPORT_FILE, load_config, source_path
from .download import sha256_of

ID_LENGTH = 16


def canonical_smiles(smiles: str) -> str | None:
    """Return RDKit's canonical SMILES, or None if the molecule is unusable.

    Unusable means RDKit cannot parse the SMILES or it has no heavy atom.
    """
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None or molecule.GetNumHeavyAtoms() == 0:
        return None
    return Chem.MolToSmiles(molecule)


def molecule_id(smiles: str) -> str:
    """Return a stable id for a canonical SMILES (start of its SHA-256)."""
    return hashlib.sha256(smiles.encode()).hexdigest()[:ID_LENGTH]


def apply_filters(frame: pd.DataFrame, filters: list[dict]) -> pd.DataFrame:
    """Keep the rows that satisfy every filter."""
    for rule in filters:
        column = frame[rule["column"]]
        if "equals" in rule:
            keep = column == rule["equals"]
        elif "is_null" in rule:
            keep = column.isna() == rule["is_null"]
        else:
            raise ValueError(f"filter needs 'equals' or 'is_null': {rule}")
        frame = frame[keep]
    return frame


def clean_frame(raw: pd.DataFrame, spec: dict) -> tuple[pd.DataFrame, dict]:
    """Clean one raw table. Return the cleaned table and the counts for the report."""
    targets = list(spec["targets"])
    extras = list(spec.get("extra_columns", {}))
    counts = {"rows_raw": len(raw)}

    frame = apply_filters(raw, spec.get("filters", []))
    counts["rows_after_filters"] = len(frame)

    frame = frame[[spec["smiles"], *spec["targets"].values(), *spec.get("extra_columns", {}).values()]]
    frame.columns = ["smiles", *targets, *extras]
    frame = frame.dropna(subset=targets, how="all")
    counts["rows_with_target"] = len(frame)

    RDLogger.DisableLog("rdApp.*")
    try:
        frame = frame.assign(smiles=frame["smiles"].astype(str).str.strip().map(canonical_smiles))
    finally:
        RDLogger.EnableLog("rdApp.*")
    counts["rows_unusable_smiles"] = int(frame["smiles"].isna().sum())
    frame = frame.dropna(subset=["smiles"])

    copies = frame.groupby("smiles").size()
    counts["molecules_repeated"] = int((copies > 1).sum())
    counts["rows_merged_away"] = int((copies - 1).sum())
    aggregation = {target: "median" for target in targets}
    aggregation |= {extra: lambda values: ";".join(sorted(set(values.dropna().astype(str)))) for extra in extras}
    frame = frame.groupby("smiles", as_index=False).agg(aggregation)
    counts["molecules"] = len(frame)
    counts["molecules_multi_fragment"] = int(frame["smiles"].str.contains(".", regex=False).sum())

    frame.insert(0, "id", frame["smiles"].map(molecule_id))
    if frame["id"].duplicated().any():
        raise RuntimeError("molecule id collision; increase ID_LENGTH")
    frame = frame.sort_values("id", kind="stable").reset_index(drop=True)
    return frame, counts


def read_source(path: Path) -> pd.DataFrame:
    """Read a raw CSV file (optionally gzip-compressed)."""
    return pd.read_csv(path, encoding="utf-8-sig")


def clean_dataset(root: Path, name: str, config: dict) -> dict:
    """Clean one dataset, write it to ``data/processed`` and return its report row."""
    spec = config["datasets"][name]
    raw = read_source(source_path(root, config["sources"][spec["source"]]))
    frame, counts = clean_frame(raw, spec)
    output = root / PROCESSED_DIR / f"{name}.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False, lineterminator="\n")
    return {"dataset": name, **counts, "sha256": sha256_of(output)}


def clean_all(root: Path, names: list[str] | None = None) -> pd.DataFrame:
    """Clean the named datasets (default: all) and update the summary report."""
    config = load_config(root)
    names = names or list(config["datasets"])
    rows = []
    for name in names:
        row = clean_dataset(root, name, config)
        print(f"{name}: {row['rows_raw']} rows -> {row['molecules']} molecules")
        rows.append(row)
    report = pd.DataFrame(rows)

    report_path = root / REPORT_FILE
    if report_path.exists():
        previous = pd.read_csv(report_path)
        report = pd.concat([previous[~previous["dataset"].isin(names)], report])
    order = {name: position for position, name in enumerate(config["datasets"])}
    report = report.sort_values("dataset", key=lambda column: column.map(order))
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(report_path, index=False, lineterminator="\n")
    return report
