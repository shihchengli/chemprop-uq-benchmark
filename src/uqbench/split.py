"""Deterministic partition of each cleaned dataset into subsets, by one of two schemes.

``cluster``: molecules are clustered with the Butina algorithm on Morgan fingerprints, and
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

``random``: molecules, in order of their id, are shuffled with a fixed seed and
dealt to the subsets in turn. The similarity report is made the same way, so
the two schemes can be compared.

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
from .config import load_config, partitioned
from .reports import read_rows, summary_has, write_if_changed, write_row, write_summary

SPLITS_CONFIG = Path("config") / "splits.yaml"
SPLITS_DIR = Path("data") / "splits"
REPORTS_DIR = Path("data") / "reports"
DEFAULT_SCHEME = "cluster"


def splits_dir(scheme: str) -> Path:
    """The directory of the partitions of a scheme, one file per dataset."""
    return SPLITS_DIR / scheme


def scheme_reports_dir(scheme: str) -> Path:
    """The directory of the reports of a scheme (partitions, models, predictions, metrics)."""
    return REPORTS_DIR / scheme


def split_report_dir(scheme: str) -> Path:
    """The directory of the report rows of a scheme's partitions, one file per dataset."""
    return scheme_reports_dir(scheme) / "splits"


def split_report(scheme: str) -> Path:
    """The summary report of a scheme's partitions."""
    return scheme_reports_dir(scheme) / "split_summary.csv"


def load_split_parameters(root: Path) -> dict:
    """Read ``config/splits.yaml`` under the repository root."""
    with open(root / SPLITS_CONFIG) as file:
        return yaml.safe_load(file)


def scheme_parameters(parameters: dict, scheme: str) -> dict:
    """Return the settings one scheme uses: the common ones and its own, under ``scheme``."""
    if scheme not in parameters["schemes"]:
        raise ValueError(f"unknown split scheme '{scheme}'; the schemes are: {', '.join(parameters['schemes'])}")
    common = {key: parameters[key] for key in ("n_subsets", "fingerprint", "similarity_report")}
    return common | {"scheme": scheme, **parameters.get(scheme, {})}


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


def random_subsets(n_molecules: int, n_subsets: int, seed: int) -> np.ndarray:
    """Shuffle positions with a fixed seed and deal them to the subsets in turn."""
    subsets = np.empty(n_molecules, dtype=int)
    subsets[np.random.default_rng(seed).permutation(n_molecules)] = np.arange(n_molecules) % n_subsets
    return subsets


def split_frame(molecules: pd.DataFrame, parameters: dict) -> pd.DataFrame:
    """Assign every molecule to a subset (and, in the cluster scheme, to a cluster).

    ``molecules`` needs the columns ``id`` and ``smiles``; ``parameters`` are
    those of one scheme (:func:`scheme_parameters`). Returns a table with the
    columns ``id``, ``cluster`` (cluster scheme only), ``subset`` and
    ``nearest_other_subset``, ordered by id. Cluster 0 is the largest cluster;
    subsets are numbered from 0. ``nearest_other_subset`` is the Tanimoto
    similarity to the molecule's nearest neighbour outside its own subset.
    """
    molecules = molecules.sort_values("id", kind="stable").reset_index(drop=True)
    fingerprints = morgan_fingerprints(molecules["smiles"], **parameters["fingerprint"])
    if parameters["scheme"] == "random":
        subsets = random_subsets(len(molecules), parameters["n_subsets"], parameters["seed"])
        nearest = nearest_in_other_subsets(fingerprints, subsets)
        return pd.DataFrame({"id": molecules["id"], "subset": subsets, "nearest_other_subset": nearest})
    if parameters["scheme"] != "cluster":
        raise ValueError(f"no partition method for the scheme '{parameters['scheme']}'")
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
    another subset has a Tanimoto similarity of at least ``t``. The cluster
    columns are left out of partitions that have no clusters.
    """
    subset_sizes = split.groupby("subset").size().reindex(range(parameters["n_subsets"]), fill_value=0)
    nearest = split["nearest_other_subset"]
    similarity = {"median_nearest_other_subset": round(float(nearest.median()), 6)}
    for threshold in parameters["similarity_report"]:
        similarity[f"near_other_subset_{threshold}"] = int((nearest >= threshold).sum())
    clusters = {}
    if "cluster" in split:
        cluster_sizes = split.groupby("cluster").size()
        clusters = {
            "clusters": len(cluster_sizes),
            "single_molecule_clusters": int((cluster_sizes == 1).sum()),
            "largest_cluster": int(cluster_sizes.max()),
        }
    return {
        "dataset": name,
        "molecules": len(split),
        **clusters,
        "smallest_subset": int(subset_sizes.min()),
        "largest_subset": int(subset_sizes.max()),
        **similarity,
    }


def split_dataset(root: Path, name: str, parameters: dict) -> pd.DataFrame:
    """Compute the partition of one cleaned dataset, after verifying its file."""
    molecules = pd.read_csv(verify_processed(root, name), usecols=["id", "smiles"])
    # A molecule measured in several species has several rows but one partition entry.
    return split_frame(molecules.drop_duplicates("id"), parameters)


def split_all(
    root: Path,
    names: list[str] | None = None,
    check: bool = False,
    summary: bool = True,
    scheme: str = DEFAULT_SCHEME,
) -> bool:
    """Partition the named datasets (default: all) by one scheme.

    Normally writes ``data/splits/<scheme>/<dataset>.csv`` and each dataset's
    report row (``data/reports/<scheme>/splits``), then assembles the summary
    report from those rows unless ``summary`` is false. With ``check``, writes
    nothing and instead compares each computed partition with the file already
    there, with its recorded row and with the summary report; when no datasets
    are named, it also rejects files in ``data/splits/<scheme>`` that belong to
    no dataset. Returns True unless a check failed.
    """
    parameters = scheme_parameters(load_split_parameters(root), scheme)
    directory, report_dir, report = splits_dir(scheme), split_report_dir(scheme), split_report(scheme)
    config = load_config(root)["datasets"]
    # A dataset marked ``split: false`` keeps a partition of its own; one with ``schemes`` exists in those schemes only.
    datasets = partitioned(config, scheme)
    unsplit = sorted(set(names or []) - set(datasets))
    if unsplit:
        raise ValueError(f"not partitioned by this stage in the scheme {scheme}: {', '.join(unsplit)}")
    all_match = True
    recorded = read_rows(root, report_dir) if check else {}
    if check and not names and (root / directory).exists():
        for stray in sorted({path.stem for path in (root / directory).iterdir()} - set(datasets)):
            print(f"{stray}: file in {directory} belongs to no dataset")
            all_match = False
    for name in names or datasets:
        split = split_dataset(root, name, parameters)
        path = root / directory / f"{name}.csv"
        content = split.to_csv(index=False, lineterminator="\n").encode()
        row = summarize(name, split, parameters) | {"sha256": hashlib.sha256(content).hexdigest()}
        if check:
            matches = path.exists() and path.read_bytes() == content and recorded.get(name) == row
            matches = matches and summary_has(root, report_dir, report, name)
            print(f"{name}: {'matches' if matches else 'DIFFERS FROM'} {path.relative_to(root)} and {report}")
            all_match &= matches
            continue
        write_if_changed(path, content)
        clusters = f"{row['clusters']} clusters, " if "clusters" in row else ""
        print(f"{scheme} {name}: {row['molecules']} molecules, {clusters}"
              f"subsets of {row['smallest_subset']} to {row['largest_subset']}")
        write_row(root, report_dir, row)
    if not check and summary:
        write_summary(root, report_dir, report, datasets)
    return all_match
