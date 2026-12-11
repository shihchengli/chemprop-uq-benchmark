"""Deterministic partition of each cleaned dataset into cluster-disjoint subsets.

Molecules are clustered with the Butina algorithm on Morgan fingerprints, and
whole clusters are then assigned to subsets, largest cluster first, each to the
subset that is furthest below its share (both steps by chalcedon). Molecules in
different subsets therefore never belong to the same cluster.

This does not make the subsets dissimilar. The clustering only guarantees that
a molecule is within the cutoff of the centre of its own cluster, so molecules
in different subsets can be as close as, or closer than, the cutoff. To make
this measurable, each molecule's Tanimoto similarity to its nearest neighbour
in any other subset is stored with its assignment and summarized in the report.

Neither step uses random numbers. The result depends only on the molecules and
their order, and molecules are always taken in order of their id, so the
partition is the same whatever the order of the input file.

The fingerprints do not encode stereochemistry, so stereoisomers have the same
fingerprint and always fall in the same cluster.

Before a cleaned dataset is partitioned, its file is checked against the
checksum recorded in the cleanup report, so a stale or altered file is refused.
"""

import hashlib
from pathlib import Path

import chalcedon
import numpy as np
import pandas as pd
import yaml
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

from .clean import verify_processed
from .config import load_config
from .reports import read_rows, summary_has, write_if_changed, write_row, write_summary

SPLITS_CONFIG = Path("config") / "splits.yaml"
SPLITS_DIR = Path("data") / "splits"
SPLIT_REPORT = Path("data") / "reports" / "split_summary.csv"
SPLIT_REPORT_DIR = Path("data") / "reports" / "splits"  # one file per dataset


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


def nearest_in_other_subsets(fingerprints: np.ndarray, subsets: np.ndarray, block: int = 1024) -> np.ndarray:
    """Return each molecule's Tanimoto similarity to its nearest neighbour in another subset.

    Values are rounded to 6 decimals. That is fine enough never to move a
    similarity across a threshold such as 0.35 or 0.7: two different ratios of
    bit counts (at most a few hundred bits are set) differ by much more.
    """
    bits = fingerprints.astype(np.float32)
    counts = bits.sum(axis=1)
    nearest = np.zeros(len(bits), dtype=np.float32)
    for start in range(0, len(bits), block):
        rows = slice(start, start + block)
        common = bits[rows] @ bits.T  # exact: small whole numbers
        union = counts[rows, None] + counts[None, :] - common
        similarity = common / np.maximum(union, 1)
        similarity[subsets[rows, None] == subsets[None, :]] = 0
        nearest[rows] = similarity.max(axis=1)
    return np.round(nearest.astype(float), 6)


def split_frame(molecules: pd.DataFrame, parameters: dict) -> pd.DataFrame:
    """Assign every molecule to a cluster and a subset.

    ``molecules`` needs the columns ``id`` and ``smiles``. Returns a table with
    the columns ``id``, ``cluster``, ``subset`` and ``nearest_other_subset``,
    ordered by id. Cluster 0 is the largest cluster; subsets are numbered from
    0. ``nearest_other_subset`` is the Tanimoto similarity to the molecule's
    nearest neighbour outside its own subset.
    """
    molecules = molecules.sort_values("id", kind="stable").reset_index(drop=True)
    fingerprints = morgan_fingerprints(molecules["smiles"], **parameters["fingerprint"])
    clusters = chalcedon.butina_cluster(fingerprints, cutoff=parameters["cutoff"])
    if (clusters < 0).any():
        raise RuntimeError("some molecules were left without a cluster")

    n_subsets = parameters["n_subsets"]
    shares = {subset: 1 / n_subsets for subset in range(n_subsets)}
    subsets = np.full(len(molecules), -1)
    for subset, rows in chalcedon.greedy_cluster_split(clusters, shares).items():
        subsets[rows] = subset
    if (subsets < 0).any():
        raise RuntimeError("some molecules were left without a subset")
    nearest = nearest_in_other_subsets(fingerprints, subsets)
    return pd.DataFrame(
        {"id": molecules["id"], "cluster": clusters, "subset": subsets, "nearest_other_subset": nearest}
    )


def summarize(name: str, split: pd.DataFrame, parameters: dict) -> dict:
    """Return the report row of one dataset's partition.

    ``near_other_subset_<t>`` counts the molecules whose nearest neighbour in
    another subset has a Tanimoto similarity of at least ``t``.
    """
    cluster_sizes = split.groupby("cluster").size()
    subset_sizes = split.groupby("subset").size().reindex(range(parameters["n_subsets"]), fill_value=0)
    nearest = split["nearest_other_subset"]
    similarity = {"median_nearest_other_subset": round(float(nearest.median()), 6)}
    for threshold in parameters["similarity_report"]:
        similarity[f"near_other_subset_{threshold}"] = int((nearest >= threshold).sum())
    return {
        "dataset": name,
        "molecules": len(split),
        "clusters": len(cluster_sizes),
        "single_molecule_clusters": int((cluster_sizes == 1).sum()),
        "largest_cluster": int(cluster_sizes.max()),
        "smallest_subset": int(subset_sizes.min()),
        "largest_subset": int(subset_sizes.max()),
        **similarity,
    }


def split_dataset(root: Path, name: str, parameters: dict) -> pd.DataFrame:
    """Compute the partition of one cleaned dataset, after verifying its file."""
    molecules = pd.read_csv(verify_processed(root, name), usecols=["id", "smiles"])
    # A molecule measured in several species has several rows but one partition entry.
    return split_frame(molecules.drop_duplicates("id"), parameters)


def split_all(root: Path, names: list[str] | None = None, check: bool = False, summary: bool = True) -> bool:
    """Partition the named datasets (default: all).

    Normally writes ``data/splits/<dataset>.csv`` and each dataset's report
    row (``data/reports/splits``), then assembles the summary report from
    those rows unless ``summary`` is false. With ``check``, writes nothing and
    instead compares each computed partition with the file already there,
    with its recorded row and with the summary report; when no datasets are
    named, it also rejects files in ``data/splits`` that belong to no dataset.
    Returns True unless a check failed.
    """
    parameters = load_split_parameters(root)
    config = load_config(root)["datasets"]
    # A dataset marked ``split: false`` keeps a partition of its own.
    datasets = [name for name, spec in config.items() if spec.get("split", True)]
    unsplit = sorted(set(names or []) - set(datasets))
    if unsplit:
        raise ValueError(f"not partitioned by this stage: {', '.join(unsplit)}")
    all_match = True
    recorded = read_rows(root, SPLIT_REPORT_DIR) if check else {}
    if check and not names and (root / SPLITS_DIR).exists():
        for stray in sorted({path.stem for path in (root / SPLITS_DIR).iterdir()} - set(datasets)):
            print(f"{stray}: file in {SPLITS_DIR} belongs to no dataset")
            all_match = False
    for name in names or datasets:
        split = split_dataset(root, name, parameters)
        path = root / SPLITS_DIR / f"{name}.csv"
        content = split.to_csv(index=False, lineterminator="\n").encode()
        row = summarize(name, split, parameters) | {"sha256": hashlib.sha256(content).hexdigest()}
        if check:
            matches = path.exists() and path.read_bytes() == content and recorded.get(name) == row
            matches = matches and summary_has(root, SPLIT_REPORT_DIR, SPLIT_REPORT, name)
            print(f"{name}: {'matches' if matches else 'DIFFERS FROM'} {path.relative_to(root)} and {SPLIT_REPORT}")
            all_match &= matches
            continue
        write_if_changed(path, content)
        print(f"{name}: {row['molecules']} molecules, {row['clusters']} clusters, "
              f"subsets of {row['smallest_subset']} to {row['largest_subset']}")
        write_row(root, SPLIT_REPORT_DIR, row)
    if not check and summary:
        write_summary(root, SPLIT_REPORT_DIR, SPLIT_REPORT, datasets)
    return all_match
