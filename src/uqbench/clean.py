"""Deterministic cleanup of the raw datasets.

Every dataset goes through the same steps:

1. Keep only the rows selected by the dataset's filters.
2. Drop rows that have no target value.
3. Parse each SMILES with RDKit and replace it with RDKit's canonical SMILES
   (stereochemistry kept). Rows that cannot be parsed, or that have no heavy
   atom, are dropped.
4. Merge repeated molecules, taking the median of each target.
5. Transform the targets the configuration says to (``transforms``): divide by
   the number of atoms of the molecule, hydrogens included (``per_atom``), or
   take the base-10 logarithm (``log10``).
6. Give each molecule an id derived from its canonical SMILES and sort by it,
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

A dataset may keep only a fraction of the molecules whose target is above a
limit (``downsample`` in the configuration: the ``target``, the limit
``above``, the ``fraction`` kept and a ``seed``), applied to the merged and
transformed table. The draw depends only on the set of molecules.

A dataset may also define noisy copies of a target (``noise`` in the
configuration). The noise is Gaussian, drawn from a seeded generator for the
molecules in order of their id, so it depends only on the set of molecules.

A dataset may come as a structure file with a separate file of labels
(``structures`` in the configuration; QM7). Record *i* of the structure file
then takes label *i*, and its SMILES is written from the bonds of the record,
without stereochemistry. A record that RDKit cannot read, or whose bonds leave
an atom with unpaired electrons, gets no SMILES and is dropped in step 3.

Each run first verifies the checksum of the raw file it reads. ``check`` mode
writes nothing and compares the result with the committed summary report and
with the processed file on disk.
"""

import hashlib
import io
import tarfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

from .config import PROCESSED_DIR, REPORT_DIR, REPORT_FILE, load_config, source_path
from .download import sha256_of, verify
from .reports import read_rows, summary_has, write_if_changed, write_row, write_summary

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


def atom_counts(smiles) -> np.ndarray:
    """The number of atoms of every molecule, hydrogens included."""
    return np.array([Chem.AddHs(Chem.MolFromSmiles(text)).GetNumAtoms() for text in smiles])


def transformed(frame: pd.DataFrame, transforms: dict, targets: list[str]) -> pd.DataFrame:
    """Return the merged table with the targets named in ``transforms`` replaced by their transformed values.

    ``per_atom`` divides the target by the number of atoms of the molecule,
    hydrogens included; ``log10`` takes its base-10 logarithm. The models, the
    predictions and every result of such a target are in the transformed units.
    """
    unknown = sorted(set(transforms) - set(targets))
    if unknown:
        raise ValueError(f"transforms names targets that the dataset does not have: {', '.join(unknown)}")
    for target, kind in transforms.items():
        if kind == "per_atom":
            values = frame[target] / atom_counts(frame["smiles"])
        elif kind == "log10":
            if not (frame[target].dropna() > 0).all():
                raise ValueError(f"log10 of {target}: every value must be positive")
            values = np.log10(frame[target])
        else:
            raise ValueError(f"unknown transformation '{kind}' of {target}")
        frame = frame.assign(**{target: values})
    return frame


def downsampled(frame: pd.DataFrame, rule: dict, targets: list[str]) -> pd.DataFrame:
    """Return the table without most of the rows whose target is above a limit.

    Every row at or below ``above`` is kept; of the others, a random ``fraction``
    (rounded to a whole number of rows). The draw is made from a generator
    seeded with ``seed`` on the rows ordered by SMILES, so it depends only on
    the set of molecules and not on the order of the raw file.
    """
    target = rule["target"]
    if target not in targets:
        raise ValueError(f"downsample: the dataset has no target '{target}'")
    high = frame[frame[target] > rule["above"]].sort_values("smiles", kind="stable")
    drawn = np.random.default_rng(rule["seed"]).choice(len(high), size=round(rule["fraction"] * len(high)), replace=False)
    return frame[(frame[target] <= rule["above"]) | frame["smiles"].isin(set(high["smiles"].iloc[drawn]))]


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
    frame = transformed(frame, spec.get("transforms", {}), targets)
    if "downsample" in spec:
        frame = downsampled(frame, spec["downsample"], targets)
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


def read_structures(path: Path, spec: dict) -> pd.DataFrame:
    """Read a dataset given as a structure file (SDF) and a file of labels, both in a tar archive.

    Record *i* takes row *i* of the labels, so the two files must have the same
    length. The SMILES of a record is written from its bonds, without hydrogens
    and without stereochemistry. It is empty, which the cleanup counts as
    unusable, if RDKit cannot read the record or if an atom of it has unpaired
    electrons: a radical in a set of closed-shell molecules is a mistake of the
    program that assigned the bonds.
    """
    members = spec["structures"]
    with tarfile.open(path) as archive:
        records = archive.extractfile(members["sdf"]).read().decode()
        labels = pd.read_csv(io.BytesIO(archive.extractfile(members["labels"]).read()), encoding="utf-8-sig")
    supplier = Chem.SDMolSupplier()
    RDLogger.DisableLog("rdApp.*")
    try:
        supplier.SetData(records, sanitize=True, removeHs=False)
        smiles = []
        for molecule in supplier:
            if molecule is None or any(atom.GetNumRadicalElectrons() for atom in molecule.GetAtoms()):
                smiles.append("")
            else:
                smiles.append(Chem.MolToSmiles(Chem.RemoveHs(molecule), isomericSmiles=False))
    finally:
        RDLogger.EnableLog("rdApp.*")
    if len(smiles) != len(labels):
        raise ValueError(f"{path.name}: {len(smiles)} records in {members['sdf']} and {len(labels)} labels in {members['labels']}")
    return labels.assign(**{spec["smiles"]: smiles})


def read_source(path: Path, spec: dict | None = None) -> pd.DataFrame:
    """Read the raw table of a dataset.

    Normally the source is a CSV file (optionally gzip-compressed). If the
    dataset names a ``member``, the source is a zip archive and the table is
    that file inside it. With ``row_subsets``, only the rows listed in the
    archive's index files are kept (each file is one line of 0-based row
    numbers), and a column records which file a row came from. With
    ``structures``, see :func:`read_structures`.
    """
    spec = spec or {}
    if "structures" in spec:
        return read_structures(path, spec)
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
        write_if_changed(root / PROCESSED_DIR / f"{name}.csv", content)
    return {"dataset": name, **counts, "sha256": hashlib.sha256(content).hexdigest()}


def recorded_rows(root: Path) -> dict[str, dict]:
    """Return the recorded report rows (``data/reports/cleanup``), by dataset."""
    return read_rows(root, REPORT_DIR)


def verify_processed(root: Path, name: str) -> Path:
    """Return the processed file of a dataset, after checking it against the report."""
    recorded = recorded_rows(root).get(name)
    if recorded is None:
        raise RuntimeError(f"{name}: not in {REPORT_DIR}; run 'uqbench clean {name}' first")
    path = root / PROCESSED_DIR / f"{name}.csv"
    verify(path, recorded["sha256"])
    return path


def clean_all(root: Path, names: list[str] | None = None, check: bool = False, summary: bool = True) -> bool:
    """Clean the named datasets (default: all) and record their report rows.

    Each dataset's row goes to its own file in ``data/reports/cleanup``; the
    summary report is then assembled from those files, unless ``summary`` is
    false (for datasets cleaned in parallel, which assemble it once at the
    end). With ``check``, write nothing: recompute each dataset and compare it
    with its recorded row, the summary report, and the processed file on disk.
    Returns True unless a check failed.
    """
    config = load_config(root)
    names = names or list(config["datasets"])
    recorded = recorded_rows(root) if check else {}
    all_match = True
    for name in names:
        row = clean_dataset(root, name, config, write=not check)
        if check:
            output = root / PROCESSED_DIR / f"{name}.csv"
            matches = recorded.get(name) == row and output.exists() and sha256_of(output) == row["sha256"]
            matches = matches and summary_has(root, REPORT_DIR, REPORT_FILE, name)
            print(f"{name}: {'matches' if matches else 'DIFFERS FROM'} {REPORT_FILE} and {output.relative_to(root)}")
            all_match &= matches
            continue
        rule = config["datasets"][name].get("downsample")
        kept = f" (downsampled: every molecule with {rule['target']} at or below {rule['above']} and {rule['fraction']:.0%} of the others)" if rule else ""
        print(f"{name}: {row['rows_raw']} rows -> {row['molecules']} molecules{kept}")
        write_row(root, REPORT_DIR, row)
    if not check and summary:
        write_summary(root, REPORT_DIR, REPORT_FILE, list(config["datasets"]))
    return all_match
