# chemprop-uq-benchmark

Reproducible benchmark of uncertainty quantification methods in Chemprop,
including conformal quantile regression.

## Setup

Requires [uv](https://docs.astral.sh/uv/). The lockfile pins every dependency.

```bash
uv sync                 # data retrieval, cleanup and splitting
uv sync --group train   # adds chemprop and torch (CUDA 12.6 build)
```

## Stage 1: data retrieval and cleanup

```bash
uv run uqbench fetch    # download raw files into data/raw, verify SHA-256
uv run uqbench clean    # write data/processed/<dataset>.csv
uv run uqbench clean --check   # recompute and compare with the committed report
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

The checks are chained: `clean` refuses a raw file whose checksum differs from
the pinned one, `clean --check` confirms that the cleanup reproduces the
committed report, and `split` refuses a cleaned file whose checksum differs
from the one in that report.

**Repeated molecules.** Two entries are merged only if their RDKit canonical
SMILES (with stereochemistry) are identical. Nothing else is normalized:

- Salts and other multi-fragment entries are kept as they are; the report
  counts them.
- Charges are not neutralized, and tautomers, charge states and isotopologues
  of a compound stay separate molecules. In QM9 this is intended: tautomers
  are distinct computed species with distinct properties.
- With several targets (QM9), the median is taken for each target separately.
  Every merge in QM9 is of two entries, which are distinct 3D structures with
  the same SMILES, so each merged value is the mean of the pair.

**Censored values.** Measurements recorded at an assay limit are removed where
they can be identified:

- **Clearance**: rows that ChEMBL flags as `<` or `>` (see below).
- **HLM and RLM**: the Biogen file has no flags, but 958 of 3,087 HLM values
  and 346 of 3,054 RLM values are exactly the lowest value, which marks the
  lower limit of the assay. These rows are removed.
- Not removed: the 8 hPPB and 6 rPPB values of exactly 100% unbound, and the
  4 PPBR values at the upper limit of 99.95%.

**Enthalpy+Noise.** This dataset is built from the noise-free group-additivity
enthalpies of McGill ([Zenodo record 7626488](https://doi.org/10.5281/zenodo.7626488)),
the data set of Heid et al. (*J. Chem. Inf. Model.* 2023, 63, 4012). It holds
the two subsets used in that work for the noise studies, selected through the
index files of the archive: file "0.1" (for training and validation) and the
test set. The column `heid_subset` says which one a molecule belongs to. Two
further columns hold the enthalpy with Gaussian noise added: a standard
deviation of 20 kcal/mol for nitrogen-containing molecules and 2 kcal/mol for
the others (`h298_noise_nitrogen`), or 20 kcal/mol for positive enthalpies and
2 kcal/mol for the others (`h298_noise_positive`). The noise comes from a
seeded generator, so it is the same in every run; the archive's own script
draws unseeded noise. The noise-free column `h298` is kept for every molecule.
This dataset keeps the partition of Heid et al. and is not clustered in stage 2.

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
different subsets therefore never share a cluster, and the split is called
cluster-disjoint. The fingerprints do not
encode stereochemistry, so stereoisomers always share a cluster. The parameters
are in [`config/splits.yaml`](config/splits.yaml).

No random numbers are involved, and molecules are always processed in order of
their id, so the partition is fully determined by the cleaned dataset. The
assignment files in [`data/splits/`](data/splits) (columns `id`, `cluster`,
`subset`, `nearest_other_subset`) are kept in the repository as the reference, and `split --check`
confirms that a given installation reproduces them and the summary report.
[`data/reports/split_summary.csv`](data/reports/split_summary.csv) lists the
number of clusters and the subset sizes of every dataset.

Molecules in different subsets can still be similar: the clustering only
guarantees that a molecule is within the cutoff of the centre of its own
cluster. In several datasets most molecules have a neighbour in another subset
at or above the clustering similarity of 0.35. So that this can be taken into
account, each assignment file has a column `nearest_other_subset`, the Tanimoto
similarity of the molecule to its nearest neighbour outside its own subset, and
the summary report gives its median and the number of molecules at or above
0.35 and 0.7.

The subsets are not statistically interchangeable. Clusters are assigned
largest first, so the low-numbered subsets hold the largest clusters, and a
cluster larger than a tenth of the dataset makes its subset larger than the
others (this happens in FreeSolv). Which subsets serve for training,
validation, calibration and testing is decided in a later stage.

## Dataset table of the manuscript

```bash
uv run uqbench table path/to/main.tex           # show what would change
uv run uqbench table path/to/main.tex --write   # update the file
```

`table` sets the number of tasks and of data points in the manuscript's dataset
table from the cleaned data. The rows it manages, and the descriptions and
references that changed with the cleanup, are listed in
[`config/table.yaml`](config/table.yaml).

## Licenses

- **Code**: MIT, see [`LICENSE`](LICENSE).
- **ChEMBL-derived data** (the extract in `data/external/` and the cleaned
  `clearance` dataset built from it): Creative Commons Attribution-ShareAlike
  3.0 Unported, as required by ChEMBL. See
  [`data/external/README.md`](data/external/README.md).
- **Group-additivity enthalpies** (source of Enthalpy+Noise): Creative Commons
  Attribution 4.0; downloaded from Zenodo, not redistributed here.
- **Other datasets** are downloaded from their providers and are not
  redistributed here; each remains under its provider's terms.
