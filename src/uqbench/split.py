"""Deterministic partition of each cleaned dataset into similarity-disjoint subsets.

Molecules are clustered with the Butina algorithm on Morgan fingerprints, and
whole clusters are then assigned to subsets, largest cluster first, each to the
subset that is furthest below its share (both steps by chalcedon). Molecules in
different subsets therefore never belong to the same cluster.

Neither step uses random numbers. The result depends only on the molecules and
their order, and molecules are always taken in order of their id, so the
partition is the same whatever the order of the input file.
"""

from pathlib import Path

import chalcedon
import numpy as np
import pandas as pd
import yaml
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

from .config import PROCESSED_DIR, load_config
from .download import sha256_of

SPLITS_CONFIG = Path("config") / "splits.yaml"
SPLITS_DIR = Path("data") / "splits"
SPLIT_REPORT = Path("data") / "reports" / "split_summary.csv"


def load_split_parameters(root: Path) -> dict:
    """Read ``config/splits.yaml`` under the repository root."""
    with open(root / SPLITS_CONFIG) as file:
        return yaml.safe_load(file)


def morgan_fingerprints(smiles: pd.Series, radius: int, n_bits: int) -> np.ndarray:
    """Return the binary Morgan fingerprints of the molecules, one row each."""
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    fingerprints = np.zeros((len(smiles), n_bits), dtype=np.uint8)
    for row, text in enumerate(smiles):
        fingerprints[row] = generator.GetFingerprintAsNumPy(Chem.MolFromSmiles(text))
    return fingerprints


def split_frame(molecules: pd.DataFrame, parameters: dict) -> pd.DataFrame:
    """Assign every molecule to a cluster and a subset.

    ``molecules`` needs the columns ``id`` and ``smiles``. Returns a table with
    the columns ``id``, ``cluster`` and ``subset``, ordered by id. Cluster 0 is
    the largest cluster; subsets are numbered from 0.
    """
    molecules = molecules.sort_values("id", kind="stable").reset_index(drop=True)
    fingerprints = morgan_fingerprints(molecules["smiles"], **parameters["fingerprint"])
    clusters = chalcedon.butina_cluster(fingerprints, cutoff=parameters["cutoff"])

    n_subsets = parameters["n_subsets"]
    shares = {subset: 1 / n_subsets for subset in range(n_subsets)}
    subsets = np.empty(len(molecules), dtype=int)
    for subset, rows in chalcedon.greedy_cluster_split(clusters, shares).items():
        subsets[rows] = subset
    return pd.DataFrame({"id": molecules["id"], "cluster": clusters, "subset": subsets})


def summarize(name: str, split: pd.DataFrame, n_subsets: int) -> dict:
    """Return the report row of one dataset's partition."""
    cluster_sizes = split.groupby("cluster").size()
    subset_sizes = split.groupby("subset").size().reindex(range(n_subsets), fill_value=0)
    return {
        "dataset": name,
        "molecules": len(split),
        "clusters": len(cluster_sizes),
        "single_molecule_clusters": int((cluster_sizes == 1).sum()),
        "largest_cluster": int(cluster_sizes.max()),
        "smallest_subset": int(subset_sizes.min()),
        "largest_subset": int(subset_sizes.max()),
    }


def split_dataset(root: Path, name: str, parameters: dict) -> pd.DataFrame:
    """Compute the partition of one cleaned dataset."""
    molecules = pd.read_csv(root / PROCESSED_DIR / f"{name}.csv", usecols=["id", "smiles"])
    return split_frame(molecules, parameters)


def split_all(root: Path, names: list[str] | None = None, check: bool = False) -> bool:
    """Partition the named datasets (default: all).

    Normally writes ``data/splits/<dataset>.csv`` and updates the summary
    report. With ``check``, writes nothing and instead compares each computed
    partition with the file already there. Returns True unless a check failed.
    """
    parameters = load_split_parameters(root)
    datasets = list(load_config(root)["datasets"])
    names = names or datasets
    rows, all_match = [], True
    for name in names:
        split = split_dataset(root, name, parameters)
        path = root / SPLITS_DIR / f"{name}.csv"
        if check:
            matches = path.exists() and split.equals(pd.read_csv(path))
            print(f"{name}: {'matches' if matches else 'DIFFERS FROM'} {path.relative_to(root)}")
            all_match &= matches
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        split.to_csv(path, index=False, lineterminator="\n")
        row = summarize(name, split, parameters["n_subsets"])
        print(f"{name}: {row['molecules']} molecules, {row['clusters']} clusters, "
              f"subsets of {row['smallest_subset']} to {row['largest_subset']}")
        rows.append({**row, "sha256": sha256_of(path)})
    if check:
        return all_match

    report = pd.DataFrame(rows)
    report_path = root / SPLIT_REPORT
    if report_path.exists():
        previous = pd.read_csv(report_path)
        report = pd.concat([previous[~previous["dataset"].isin(names)], report])
    order = {name: position for position, name in enumerate(datasets)}
    report = report.sort_values("dataset", key=lambda column: column.map(order))
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(report_path, index=False, lineterminator="\n")
    return True
