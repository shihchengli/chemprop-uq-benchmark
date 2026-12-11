# chemprop-uq-benchmark

Reproducible benchmark of uncertainty quantification methods in Chemprop,
including conformal quantile regression.

## Setup

Requires [uv](https://docs.astral.sh/uv/). The lockfile pins every dependency.

```bash
uv sync                 # data retrieval and cleanup
uv sync --group train   # adds chemprop, torch (CUDA 12.6 build) and chalcedon
```

## Stage 1: data retrieval and cleanup

```bash
uv run uqbench fetch    # download raw files into data/raw, verify SHA-256
uv run uqbench clean    # write data/processed/<dataset>.csv
uv run pytest
```

Every source file, its pinned URL and its checksum are listed in
[`config/datasets.yaml`](config/datasets.yaml), together with the cleanup rules
for each dataset. `fetch` refuses any file whose checksum differs.

`clean` applies the same deterministic steps to every dataset (see
[`src/uqbench/clean.py`](src/uqbench/clean.py)): row filters, RDKit canonical
SMILES, removal of unusable entries, and merging of repeated molecules by the
median. Each molecule gets an id derived from its canonical SMILES. A summary of
what was removed, with the checksum of every processed file, is written to
[`data/reports/cleanup_summary.csv`](data/reports/cleanup_summary.csv).

Two datasets differ from the files commonly redistributed:

- **PPBR**: the Therapeutics Data Commons file mixes five species. Only the
  human assay is kept.
- **Clearance**: the Therapeutics Data Commons file merges a rat and a human
  hepatocyte assay and stores censored values (`<3`, `>150`) as exact numbers.
  This dataset is rebuilt from the rat assay in ChEMBL (CHEMBL3301371), keeping
  only uncensored measurements.

### ChEMBL extract

The Clearance source is an extract of ChEMBL release 37 kept in
[`data/external/`](data/external/README.md), so no run depends on ChEMBL being
reachable. It is distributed under ChEMBL's CC BY-SA 3.0 license; see that
folder's README for the license and the required attribution.

To check the extract against ChEMBL itself:

```bash
uv run uqbench verify-chembl              # web API; refused unless it serves ChEMBL 37
uv run uqbench verify-chembl --from-dump  # archived ChEMBL 37 database dump (5.8 GB)
```

## Stage 2: data splitting

```bash
uv run uqbench split           # write data/splits/<dataset>.csv
uv run uqbench split --check   # recompute and compare with the files in the repository
```

Each cleaned dataset is partitioned into 10 subsets of nearly equal size with
[chalcedon](https://github.com/rowansci/chalcedon): molecules are clustered by
the Butina algorithm on Morgan fingerprints (radius 2, 2048 bits, Tanimoto
distance cutoff 0.65), and whole clusters are assigned to subsets. Molecules in
different subsets therefore never share a cluster. The parameters are in
[`config/splits.yaml`](config/splits.yaml).

No random numbers are involved, and molecules are always processed in order of
their id, so the partition is fully determined by the cleaned dataset. The
assignment files in [`data/splits/`](data/splits) (columns `id`, `cluster`,
`subset`) are kept in the repository as the reference, and `split --check`
confirms that a given installation reproduces them.
[`data/reports/split_summary.csv`](data/reports/split_summary.csv) lists the
number of clusters and the subset sizes of every dataset.

The subsets are not statistically interchangeable. Clusters are assigned
largest first, so the low-numbered subsets hold the largest clusters, and a
cluster larger than a tenth of the dataset makes its subset larger than the
others (this happens in FreeSolv). Which subsets serve for training,
validation, calibration and testing is decided in a later stage.

## Licenses

- **Code**: MIT, see [`LICENSE`](LICENSE).
- **ChEMBL-derived data** (the extract in `data/external/` and the cleaned
  `clearance` dataset built from it): Creative Commons Attribution-ShareAlike
  3.0 Unported, as required by ChEMBL. See
  [`data/external/README.md`](data/external/README.md).
- **Other datasets** are downloaded from their providers and are not
  redistributed here; each remains under its provider's terms.
