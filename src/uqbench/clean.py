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

Two entries are the same molecule only if their canonical SMILES are identical.
Nothing else is normalized: salts and other multi-fragment entries are kept as
they are (and counted in the report), charges are not neutralized, and
tautomers, charge states, isotopologues and stereoisomers of a compound remain
separate molecules.

With several targets (QM9), the median is taken for each target separately.
For two copies this is their mean, which preserves linear relations between
targets; with three or more copies the merged row could combine values from
different copies. Every QM9 merge is of two copies: distinct 3D structures
whose SMILES are the same.

A dataset that mixes species (``species`` in the configuration) keeps one row
per molecule and species: the same molecule measured in two species gives two
rows, and only repeats within a species are merged. The species is written as a
column and as one 0/1 column per species (``species_<name>``), which the
training stage gives to the models as extra input features. A molecule keeps
the same ``id`` in all its rows.

A dataset may also define noisy copies of a target (``noise`` in the
configuration). The noise is Gaussian, drawn from a seeded generator for the
molecules in order of their id, so it depends only on the set of molecules.

Each run first verifies the checksum of the raw file it reads. ``check`` mode
writes nothing and compares the result with the committed summary report and
with the processed file on disk.
"""

import hashlib
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

from .config import PROCESSED_DIR, REPORT_FILE, load_config, source_path
from .download import sha256_of, verify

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
    """Keep the rows that satisfy every filter. A filter that keeps nothing is an error."""
    for rule in filters:
        column = frame[rule["column"]]
        if "equals" in rule:
            keep = column == rule["equals"]
        elif "is_null" in rule:
            keep = column.isna() == rule["is_null"]
        elif "greater_than" in rule:
            keep = column > rule["greater_than"]
        else:
            raise ValueError(f"filter needs 'equals', 'is_null' or 'greater_than': {rule}")
        frame = frame[keep]
        if frame.empty:
            raise ValueError(f"filter keeps no rows: {rule}")
    return frame


def species_columns(spec: dict) -> list[str]:
    """Return the names of the 0/1 species columns of a dataset (none if it has no species)."""
    if "species" not in spec:
        return []
    return [f"species_{name}" for name in dict.fromkeys(spec["species"]["values"].values())]


def clean_frame(raw: pd.DataFrame, spec: dict) -> tuple[pd.DataFrame, dict]:
    """Clean one raw table. Return the cleaned table and the counts for the report."""
    targets = list(spec["targets"])
    extras = list(spec.get("extra_columns", {}))
    species = spec.get("species")
    counts = {"rows_raw": len(raw)}

    frame = apply_filters(raw, spec.get("filters", []))
    counts["rows_after_filters"] = len(frame)

    frame = frame[[spec["smiles"], *spec["targets"].values(), *spec.get("extra_columns", {}).values()]
                  + ([species["column"]] if species else [])]  # fmt: skip
    frame.columns = ["smiles", *targets, *extras] + (["species"] if species else [])
    if species:
        unknown = set(frame["species"].dropna().unique()) - set(species["values"])
        if unknown or frame["species"].isna().any():
            raise ValueError(f"species without a name in the configuration: {sorted(map(str, unknown)) or 'missing'}")
        frame["species"] = frame["species"].map(species["values"])
    keys = ["smiles", "species"] if species else ["smiles"]
    frame = frame.dropna(subset=targets, how="all")
    counts["rows_with_target"] = len(frame)

    RDLogger.DisableLog("rdApp.*")
    try:
        frame = frame.assign(smiles=frame["smiles"].astype(str).str.strip().map(canonical_smiles))
    finally:
        RDLogger.EnableLog("rdApp.*")
    counts["rows_unusable_smiles"] = int(frame["smiles"].isna().sum())
    frame = frame.dropna(subset=["smiles"])

    copies = frame.groupby(keys)["smiles"].transform("size")
    counts["molecules_repeated"] = int(frame[copies > 1].drop_duplicates(keys).shape[0])
    counts["rows_merged_away"] = int((1 - 1 / copies).sum().round())
    aggregation = {target: "median" for target in targets}
    aggregation |= {extra: lambda values: ";".join(sorted(set(values.dropna().astype(str)))) for extra in extras}
    # Only the repeated molecules need merging; the others pass through with
    # the same types the merge gives (much faster for large datasets).
    repeated = copies > 1
    single = frame[~repeated].astype({target: float for target in targets})
    for extra in extras:
        single[extra] = single[extra].astype(str).where(single[extra].notna(), "")
    merged = frame[repeated].groupby(keys, as_index=False).agg(aggregation)
    frame = pd.concat([single, merged[single.columns].astype(single.dtypes)]) if len(merged) else single
    counts["data_points"] = len(frame)
    molecules = frame.drop_duplicates("smiles")
    counts["molecules"] = len(molecules)
    counts["molecules_multi_fragment"] = int(molecules["smiles"].str.contains(".", regex=False).sum())

    frame.insert(0, "id", frame["smiles"].map(molecule_id))
    if frame.drop_duplicates("smiles")["id"].duplicated().any():
        raise RuntimeError("molecule id collision; increase ID_LENGTH")
    frame = frame.sort_values(["id", *keys[1:]], kind="stable").reset_index(drop=True)
    frame = frame[["id", "smiles", *keys[1:], *targets, *extras]]
    for position, column in enumerate(species_columns(spec)):
        frame.insert(3 + position, column, (frame["species"] == column.removeprefix("species_")).astype(int))
    for column, rule in spec.get("noise", {}).items():
        frame[column] = noisy_target(frame, rule)
    return frame, counts


def has_nitrogen(smiles: str) -> bool:
    """Say whether a molecule contains a nitrogen atom."""
    return any(atom.GetAtomicNum() == 7 for atom in Chem.MolFromSmiles(smiles).GetAtoms())


def noisy_target(frame: pd.DataFrame, rule: dict) -> pd.Series:
    """Return a target with Gaussian noise added, for a table ordered by id.

    The standard deviation is ``high`` for the molecules that satisfy
    ``high_if`` and ``low`` for the others. One standard normal number is drawn
    per molecule, in table order, from a generator seeded with ``seed``.
    """
    target = frame[rule["target"]]
    if rule["high_if"] == "has_nitrogen":
        high = frame["smiles"].map(has_nitrogen)
    elif rule["high_if"] == "positive":
        high = target > 0
    else:
        raise ValueError(f"unknown 'high_if': {rule['high_if']}")
    scale = np.where(high, rule["high"], rule["low"])
    return target + scale * np.random.default_rng(rule["seed"]).standard_normal(len(frame))


def read_source(path: Path, spec: dict | None = None) -> pd.DataFrame:
    """Read the raw table of a dataset.

    Normally the source is a CSV file (optionally gzip-compressed). If the
    dataset names a ``member``, the source is a zip archive and the table is
    that file inside it. With ``row_subsets``, only the rows listed in the
    archive's index files are kept (each file is one line of 0-based row
    numbers), and a column records which file a row came from.
    """
    spec = spec or {}
    if "member" not in spec:
        return pd.read_csv(path, encoding="utf-8-sig")
    with zipfile.ZipFile(path) as archive:
        with archive.open(spec["member"]) as file:
            table = pd.read_csv(file, encoding="utf-8-sig")
        if "row_subsets" not in spec:
            return table
        parts = []
        for label, member in spec["row_subsets"]["members"].items():
            rows = np.array(archive.read(member).split(), dtype=int)
            parts.append(table.iloc[rows].assign(**{spec["row_subsets"]["column"]: label}))
    return pd.concat(parts, ignore_index=True)


def clean_dataset(root: Path, name: str, config: dict, write: bool = True) -> dict:
    """Clean one dataset and return its report row.

    The raw file must have its pinned checksum. Unless ``write`` is false, the
    cleaned table is written to ``data/processed``.
    """
    spec = config["datasets"][name]
    source = config["sources"][spec["source"]]
    path = source_path(root, source)
    verify(path, source["sha256"])
    frame, counts = clean_frame(read_source(path, spec), spec)
    content = frame.to_csv(index=False, lineterminator="\n").encode()
    if write:
        output = root / PROCESSED_DIR / f"{name}.csv"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(content)
    return {"dataset": name, **counts, "sha256": hashlib.sha256(content).hexdigest()}


def recorded_rows(root: Path) -> dict[str, dict]:
    """Return the rows of the committed summary report, by dataset."""
    path = root / REPORT_FILE
    if not path.exists():
        return {}
    return {row["dataset"]: row for row in pd.read_csv(path).to_dict("records")}


def verify_processed(root: Path, name: str) -> Path:
    """Return the processed file of a dataset, after checking it against the report."""
    recorded = recorded_rows(root).get(name)
    if recorded is None:
        raise RuntimeError(f"{name}: not in {REPORT_FILE}; run 'uqbench clean {name}' first")
    path = root / PROCESSED_DIR / f"{name}.csv"
    verify(path, recorded["sha256"])
    return path


def clean_all(root: Path, names: list[str] | None = None, check: bool = False) -> bool:
    """Clean the named datasets (default: all) and update the summary report.

    With ``check``, write nothing: recompute each dataset and compare it with
    its row of the summary report and with the processed file on disk. Returns
    True unless a check failed.
    """
    config = load_config(root)
    names = names or list(config["datasets"])
    recorded = recorded_rows(root) if check else {}
    rows, all_match = [], True
    for name in names:
        row = clean_dataset(root, name, config, write=not check)
        if check:
            output = root / PROCESSED_DIR / f"{name}.csv"
            matches = recorded.get(name) == row and output.exists() and sha256_of(output) == row["sha256"]
            print(f"{name}: {'matches' if matches else 'DIFFERS FROM'} {REPORT_FILE} and {output.relative_to(root)}")
            all_match &= matches
            continue
        print(f"{name}: {row['rows_raw']} rows -> {row['molecules']} molecules")
        rows.append(row)
    if check:
        return all_match
    report = pd.DataFrame(rows)

    report_path = root / REPORT_FILE
    if report_path.exists():
        previous = pd.read_csv(report_path)
        report = pd.concat([previous[~previous["dataset"].isin(names)], report])
    order = {name: position for position, name in enumerate(config["datasets"])}
    report = report.sort_values("dataset", key=lambda column: column.map(order))
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(report_path, index=False, lineterminator="\n")
    return True
