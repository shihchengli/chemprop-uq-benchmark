# chemprop-uq-benchmark

Reproducible benchmark of uncertainty quantification methods in Chemprop,
including conformal quantile regression.

## Setup

Requires [uv](https://docs.astral.sh/uv/). The lockfile pins every dependency.

```bash
uv sync                 # data retrieval, cleanup and splitting
uv sync --group train   # adds chemprop and torch (CUDA 12.6 build)
```

## How to run

The benchmark has two kinds of files.

- **Records**: the trained models (`runs/`) and their raw predictions
  (`predictions/`). Training on a GPU is not reproducible bit for bit, so
  these files, and not a rerun, are the reference. They are written once and
  never replaced or removed by any command. The repository keeps their
  checksums in `data/reports/<scheme>/training_manifest.csv` and
  `prediction_manifest.csv`.
- **Results**: the calibration, the metric tables (`results/`,
  `data/reports/<scheme>/metrics_*_summary.csv`) and the figures (`figures/`).
  They are recomputed from the predictions in about a minute on 8 cores,
  without a GPU, and may be deleted at any time.

**Reproduce the tables and figures.** Get the prediction files, then run the
workflow:

```bash
uv sync
uv run uqbench results pull /path/to/bundles    # or a web address; checks every file
uv run snakemake --cores 8                      # metric tables and figures, both schemes
```

`snakemake` does only what is missing or out of date, and `snakemake -n` shows
what it would do. It reruns the evaluation when a prediction file or
[`config/analysis.yaml`](config/analysis.yaml) is newer than the results. It
has no step that trains or predicts, so no command given to it can start,
repeat or remove either; without the prediction files it stops and says how to
get them. The targets `metrics` and `figures` cover both split schemes, and
`metrics_random`, `figures_cluster` (and so on) one of them; `data` runs
stages 1 and 2.

**Check what is here.**

```bash
uv run uqbench results verify            # the prediction files against the manifest
uv run uqbench results verify --models   # the trained models too
uv run uqbench clean --check             # the cleanup against the committed report
uv run uqbench split --check             # the partitions against the committed files
```

**Add a model, a level or a dataset.** Edit
[`config/training.yaml`](config/training.yaml) or
[`config/datasets.yaml`](config/datasets.yaml), then:

```bash
uv sync --group train
uv run snakemake data --cores 8                 # cleaned data and partitions, if not here
uv run uqbench train --dry-run                  # what would be trained
uv run uqbench train --gpus 0,1
uv run uqbench predict --gpus 0,1               # only the models without predictions
uv run snakemake --cores 8
```

`train` and `predict` work on one split scheme at a time (`--scheme random`
for the other one), and do only what is not done: the existing models and
prediction files stay as they are, byte for byte, and the manifests gain
lines. Models and predictions that the manifests list and that are not on this
machine are not made again either; `results pull` gets them. If the
configuration or the data no longer match a finished model, its training file
or a prediction file, the file is reported and left in place, and nothing is
done in its stead until it is moved away by hand. The analysis refuses a
repeat that lacks a model of the configuration, so `snakemake` succeeds again
once every repeat in the manifest has the new model.

**Share the records.** `uv run uqbench results pack <directory>` writes
`predictions-<scheme>.tar.gz` for each scheme (about 320 MB each), and
`models-<scheme>.tar.gz` with `--models` (about 1.5 GB each), after checking
every file against the manifests. The bundles hold no name or date of the
machine: the same files give the same bundles. `results pull <location>` takes a directory or a web address
that holds these bundles; without a location it uses the one named as
`location` in `config/results.yaml`. A file is installed only if it is the one
the manifest lists, and a file that is already here is never replaced.
The bundles are named after the split scheme: `cluster` holds the main benchmark, `random` the random-split results and the antibiotic screening (`stokes`), and `controlled` the noise and domain-shift experiments.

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

**Censored values.** Some measurements sit at an assay limit. They are used
as the numbers they are, as in the original study, and nothing in the workflow
treats them differently: Chemprop cannot train a quantile model on censored
values, and handling them for one method only would make the methods
incomparable. Where ChEMBL flags them (Clearance), the `censored` column of the
cleaned file records `<` or `>`; it is a record only and is not given to the
models. Elsewhere the limits can only be recognized by a repeated value: 958 of
3,087 HLM values and 346 of 3,054 RLM values are exactly the lowest value, and
a few hPPB, rPPB and PPBR values are at their upper limit. Consequently the
intervals for these datasets are intervals for the reported value, which is the
censored measurement.

**Species.** Clearance (rat and human hepatocytes) and PPBR (human, rat, dog,
mouse and guinea pig) mix species. A molecule measured in several species gives
one row per species, and only repeats within a species are merged. The cleaned
file has a column `species` and one 0/1 column per species (`species_rat`,
`species_human`, ...), which the training stage gives to the models as extra
input features, so that the measurements of one molecule in different species
are different cases. A molecule keeps one `id` in all its rows, and the split
assigns molecules, so all its rows go to the same subset. Anything that redraws
data later (such as the pool-and-redraw of calibration and test molecules) must
therefore move whole molecules, not rows. The report's `data_points` counts
rows and `molecules` counts distinct molecules.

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

Two datasets are the antibiotic screening of the manuscript, kept in
`data/external/` (their checksums are pinned like those of the other sources):
**Stokes**, the growth inhibition of *E. coli* (OD600, lower is stronger) by the
2,335 molecules of Stokes et al. (Cell 2020), and the 162 molecules of the Broad
Drug Repurposing Hub with measured OD600 that form its discovery set
(`stokes_discovery`, not partitioned). Only 120 of the Stokes molecules have an
OD600 of 0.2 or less, so, as in the study, a tenth of those above 0.2 is kept
(`downsample` in `config/datasets.yaml`, drawn with a seed from the set of
molecules; a molecule that RDKit cannot read is dropped): 341 molecules, shared
by every repeat. No discovery molecule is a training molecule by the identifier
of the benchmark (the canonical SMILES; the prediction stage refuses a discovery
set that shares one). But 16 of the 162 discovery molecules, 10 of their 53 hits
(OD600 below 0.2), have the same parent compound as one of the 341 training
molecules (the same connectivity of the largest fragment), written as a salt or
as another stereoisomer, and often with a similar OD600; with all 2,335 Stokes
molecules, 20 and the same 10 hits. An analysis of the discovery molecules may
want to report with and without them.

Three datasets differ from the files commonly redistributed:

- **PPBR**: the Therapeutics Data Commons file mixes five species and is
  cleaned as described under *Species*.
- **Clearance**: the Therapeutics Data Commons file merges a rat and a human
  hepatocyte assay without saying which row is which. This dataset is rebuilt
  from the two assays in ChEMBL (CHEMBL3301371, rat, and CHEMBL3301372, human),
  which gives the species of every row and the `<` and `>` flags.
- **QM7**: the MoleculeNet file `qm7.csv` gives about a fifth of its molecules
  the atomization energy of another molecule. It was made from a structure
  file that has four extra records (hydrogen only) among the 7,165 molecules,
  and the energies were assigned by position, so that every molecule after
  record 5,716 has the energy of the molecule 2 or 4 records further on. This
  dataset is built from the file DeepChem published in January 2026
  (`gdb7_v2.tar.gz`, pull request 4489 of DeepChem), which has the structure
  file without the extra records and the energies of the original QM7 file,
  row for row. The SMILES are written from the bonds of the structure file,
  without stereochemistry. The 331 records that RDKit cannot read are left
  out, as in the MoleculeNet file, and so are the 577 records with unpaired
  electrons (for example `C[CH][N]O` for the oxime `CC=NO`), which are
  mistakes of the program that assigned the bonds. This leaves 6,257
  molecules.

Two targets are transformed in the cleanup (`transforms` in
`config/datasets.yaml`), and their models, predictions and results are in the
transformed units. The QM7 target is the atomization energy divided by the
number of atoms of the molecule, hydrogens included (kcal/mol per atom): the
energy itself grows by about 200 kcal/mol per heavy atom, which leaves the few
molecules with fewer than seven heavy atoms far from the others. The Clearance
target is the base-10 logarithm of the clearance, whose values span the limits
of the assay (3 to 150 µL/min/10⁶ cells) and are strongly skewed.

### ChEMBL extract

The Clearance source is an extract of ChEMBL release 37 (both assays) kept in
[`data/external/`](data/external/README.md), so no run depends on ChEMBL being
reachable. It is distributed under ChEMBL's CC BY-SA 3.0 license; see that
folder's README for the license and the required attribution.

To check the extract against ChEMBL itself:

```bash
uv run uqbench verify-chembl              # web API; refused unless it serves ChEMBL 37
uv run uqbench verify-chembl --from-dump  # archived ChEMBL 37 database dump (5.8 GB)
```

### Antibiotic screening data

The two files of the antibiotic screening, kept in [`data/external/`](data/external/README.md),
are extracts of the supplementary tables of Stokes et al., Cell 2020
([doi:10.1016/j.cell.2020.01.021](https://doi.org/10.1016/j.cell.2020.01.021)): the training set is
Table S1B (every row), and the discovery set is the rows of Table S2B that have a measured
OD600. To check them against the tables:

```bash
# the publisher does not let scripts download the tables: save "Table S1" and "Table S2" from the
# Supplemental Information of the paper in data/raw/ (the exact names are in config/datasets.yaml)
uv run uqbench verify-stokes   # rebuild both files from the workbooks and compare, cell by cell
uv run uqbench verify-hub      # the structures of the 162 Broad molecules against the Drug Repurposing Hub
```

The Hub file (sample annotation of 2018-09-07) is a pinned source that `uqbench fetch`
downloads. Without the workbooks, `uqbench fetch` says which ones are missing, and every other
command works: only `verify-stokes` needs them.

The 162 discovery molecules are not a random sample of the Hub. Table S2B ranks 4,496 Hub molecules
by the prediction score of the model of the paper: 99 of the 162 are among the best ranked (ranks 1
to 103; 51 of them are hits, OD600 below 0.2) and 63 among the worst (rank 4,434 and below; 2 hits).

## Stage 2: data splitting

```bash
uv run uqbench split                     # write data/splits/cluster/<dataset>.csv
uv run uqbench split --check             # recompute and compare with the files in the repository
uv run uqbench --scheme random split     # write data/splits/random/<dataset>.csv
```

Each cleaned dataset is partitioned into 10 subsets by each of two schemes,
listed in [`config/splits.yaml`](config/splits.yaml): `cluster` (the main one,
described below) and `random`. A dataset with `schemes: [random]` in
[`config/datasets.yaml`](config/datasets.yaml), the antibiotic dataset Stokes
(the study partitioned it at random only), exists in that scheme only: the
other scheme neither partitions nor trains it. Everything after this stage (folds, models,
predictions, metrics, figures) is done once per scheme, in directories named
after it: `data/splits/<scheme>`, `runs/<scheme>`, `predictions/<scheme>`,
`results/<scheme>`, `figures/<scheme>` and `data/reports/<scheme>`. The
`uqbench` commands take the scheme as `--scheme` (default `cluster`); the
Snakemake targets `metrics` and `figures` cover both schemes, and
`figures_random` (and so on) one of them.

In the `cluster` scheme, each cleaned dataset is partitioned into 10 subsets of nearly equal size with
[chalcedon](https://github.com/rowansci/chalcedon): molecules are clustered by
the Butina algorithm on Morgan fingerprints (radius 2, 2048 bits, Tanimoto
distance cutoff 0.65), and whole clusters are assigned to subsets. Molecules in
different subsets therefore never share a cluster, and the split is called
cluster-disjoint. The fingerprints do not
encode stereochemistry, so stereoisomers always share a cluster. The parameters
are in [`config/splits.yaml`](config/splits.yaml).

No random numbers are involved, and molecules are always processed in order of
their id, so the partition is fully determined by the cleaned dataset. The
assignment files in `data/splits/cluster/` (columns `id`, `cluster`, `subset`,
`nearest_other_subset`) are generated and not kept in the repository; their
checksums are, in [`data/reports/cluster/splits/`](data/reports/cluster/splits), and
`split --check` confirms that a given installation reproduces them and the
summary report.
[`data/reports/cluster/split_summary.csv`](data/reports/cluster/split_summary.csv) lists the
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

In the `random` scheme, the molecules, in order of their id, are shuffled with
a fixed seed (in [`config/splits.yaml`](config/splits.yaml)) and dealt to the
10 subsets in turn, so the subsets differ in size by at most one molecule. Its
assignment files have no `cluster` column, and its summary report
(`data/reports/random/split_summary.csv`) gives the same similarity counts, so
the two schemes can be compared. The subsets play the same roles in both
schemes, and a model has the same seed in both, so the models of the two
schemes differ only in the molecules they are trained on.

## Stage 3: training

```bash
uv sync --group train
uv run uqbench train --dry-run                    # list the jobs
uv run uqbench train delaney --repeats 0 --gpus 0,1,2,3
uv run uqbench train --gpus 0,1,2,3,4,5,6         # everything; resumes where it stopped
```

Each dataset is trained in 5 repeats. In repeat *r* (counted from 0), subsets
2*r* and 2*r*+1 are held back for calibration and testing (20%), subset
(2*r*+2) mod 10 is the validation set that selects the best epoch (10%), and
the other seven subsets are the training set (70%). Chemprop is given a file
with only the training and validation molecules, so the held-back molecules
cannot influence a model. Every subset is held back in exactly one repeat.

For every dataset and repeat, these models are trained (see
[`config/training.yaml`](config/training.yaml)): an ensemble of 5, MC dropout
(rate 0.1), mean-variance estimation, evidential regression (regularization
0.2), and one quantile regression model per level, from 20% to 99% coverage
(alpha = 0.8, 0.6, 0.4, 0.3173, 0.2, 0.1, 0.05 and 0.01). Alpha = 0.3173, the interval of one standard deviation on each side, is
trained for every dataset. Any other level is trained only for the datasets
whose calibration sets (about a tenth of the data points) are expected to have
at least 5 molecules on each side of its conformal quantile:
min(alpha, 1 - alpha) x (n_cal + 1) >= 5. The smallest datasets therefore have
fewer levels: rPPB and hPPB have 40%, 60% and 68.27%, and FreeSolv has no 95%; only QM9, QM9-dipole, Enamine, LD50 and QM7 (5,000 data points or more) have 99%. Everything else is Chemprop's default
(version 2.3.1, atom featurizer `V2`), with 100 epochs. Seeds are derived from
the name of the model, so a rerun starts from the same state. Datasets that mix
species give the species columns to the models as extra inputs.

A dataset can have settings of its own (`datasets` in
[`config/training.yaml`](config/training.yaml)): Stokes is given the 200 RDKit
descriptors normalized as in Chemprop 1 (`--molecule-featurizers
v1_rdkit_2d_normalized`, which Chemprop scales like any extra input features)
and an evidential regularization of 0.1, as in the study. Its calibration sets
have 34 molecules, so it has the quantile levels 0.8, 0.6, 0.4, 0.3173 and 0.2.

The evidential models use the loss of Chemprop 1, the version used for the
manuscript. It has the same formula as the loss of Chemprop 2, but first raises
the parameter v of the predicted distribution to at least 1e-5. The loss is
defined in [`src/uqbench/v1.py`](src/uqbench/v1.py) and added to Chemprop's
command line, so that everything else in the training is unchanged.

The trained models are kept in `runs/<scheme>/` (not under version control, about 1.3 MB
each), next to the exact command, the seed, the versions of Chemprop and torch,
the training log and the checksums of the model and of the training file. Each
repeat also has the training file given to Chemprop (`fold.csv`) and the list
of held-back molecules (`held_back.csv`). `uqbench train` is the only command
that trains. A finished job is never repeated. If
the configuration or the data change afterwards, the finished jobs and the
training files that no longer match are reported, kept as they are, and
nothing is trained until they are moved away.

Chemprop applies `--alpha` and `--v-kl` only when `--loss-function` is given
too, and takes every unnamed column as a target, without saying so. The
training stage names both explicitly and, after each training, checks in
Chemprop's log the values the loss really had and the number of targets.

[`data/reports/cluster/training_manifest.csv`](data/reports/cluster/training_manifest.csv) lists
every model with its task, alpha, extra input columns (the species columns; the molecule
featurizers of a dataset are in the `options` of each model's `job.json`) and checksum. Training on
a GPU is not reproducible bit for bit, so these files, and not a rerun, are the
reference for the later stages.

## Stage 4: prediction

```bash
uv run uqbench predict --dry-run                # list the models to predict
uv run uqbench predict --gpus 0,1,2,3,4,5,6     # everything; resumes where it stopped
```

For every dataset and repeat, the held-back molecules are given to its trained
models, and the raw outputs are written to
`predictions/<scheme>/<dataset>/repeat_<r>/` (not under version control), one
file per model: `keys.csv` has the molecules, with the name and the reference
value of each target, and `<model>.csv` has the outputs of one model, row for
row. The outputs are the prediction of each ensemble member, the mean and
variance of 10 predictions with dropout active, the mean and variance of the
mean-variance model, the four outputs of the evidential model, and the two
quantiles of each quantile model. Nothing is calibrated at this stage. The
columns are described at the top of
[`src/uqbench/predict.py`](src/uqbench/predict.py). Next to each file, a
`.json` record gives the checksums of the model, of the molecules and of the
file itself.

The data reach the models through Chemprop's own functions, as in
`chemprop predict`. Each model file is compared with the checksum recorded
after training before it is used. A model is predicted once: `uqbench predict`
is the only command that predicts, and it predicts only the models that have
no prediction file, so a new model adds a file and leaves the others as they
are. A prediction file that does not belong to the present model of its name
(the model was trained again, or the molecules changed) is reported and left
in place.
[`data/reports/cluster/prediction_manifest.csv`](data/reports/cluster/prediction_manifest.csv)
lists the prediction files with their checksums. The later stages read the
predictions through this list, compare every file with its checksum, and need
neither the models nor a GPU.

Other molecules can be given to the same models, in a *part* of the
predictions, with `uqbench predict --part validation` or `--part discovery`.
The files go to a folder of the same directory (`validation/` or `discovery/`,
each with its own `keys.csv`) and are listed in the same manifest under names
with the folder (`validation/mve`); the stages that read the held-back files
do not see them, and no existing file changes. The part `validation` has the
molecules that selected the epoch of the models (with their subset, 2 in a
controlled scenario), so that they can calibrate the models while every
held-back molecule is used for testing; the two ways of calibrating can then be
compared. The part `discovery` has the molecules that a dataset names as its
discovery set (`discovery` in `config/datasets.yaml`: the Broad molecules for
Stokes), with subset -1. Both are read with
`load_predictions(root, scheme, dataset, repeat, part="validation")`.

A copy of the benchmark that has prediction files of the previous layout (one
`repeat_<r>.csv` per repeat) is brought to this one with
`uv run uqbench migrate-predictions`, once per scheme. The values are not
changed: every divided file is compared with the manifest before anything is
written, and the old files are kept in `predictions/_superseded/`.

## Stage 5: calibration and metrics

```bash
uv run snakemake metrics           # all predicted datasets, both schemes; no GPU needed
uv run uqbench metrics delaney     # one dataset of one scheme, whatever is up to date
```

The held-back molecules of each repeat are divided into a calibration set and
a test set in two ways (see [`config/analysis.yaml`](config/analysis.yaml)):

- **exchangeable**: the two held-back subsets are pooled and divided at random
  into halves, once per repeat (`redraws` in the configuration; the draw is
  seeded by the name of the repeat, so it is the same in every run and for
  every method). Whole molecules are moved, so a molecule measured in
  several species is never on both sides.
- **shift**: one held-back subset calibrates and the other tests, and then the
  reverse.

The ensemble, dropout, mean-variance and evidential methods are evaluated as
given by the model (`raw`), with all variances multiplied by one factor fitted
on the calibration set (`scaled`), and after conformal calibration with the
recipe of conformal quantile regression (`conformal`): at each level, both ends
of the method's normal interval are moved by the same amount, the conformal
quantile of max(lower − y, y − upper) on the calibration set, and the standard
deviation becomes half the width of the 68.27% interval. The evidential uncertainty is the
total variance. The quantile models are evaluated as given (`raw`) and after
conformal quantile regression (`conformal`).

**Quantile intervals are read the same way everywhere** (the metric tables, the scenario
tables, every figure). Chemprop's quantile regression gives the lower and the upper bound
as separate outputs and nothing keeps the lower one below the upper one, so a pair can come
out inverted. The two bounds are put in order first
([`metrics.quantile_bounds`](src/uqbench/metrics.py), the rearrangement of crossing
quantiles), and the conformal shift is taken from the ordered pair. The standard deviation of
an interval is its half-width over the normal quantile of its level
([`metrics.interval_sigma`](src/uqbench/metrics.py)); molecules are ranked by the signed
half-width, so an interval that the conformal shift narrows past nothing is the most
confident one, with no standard deviation (it counts as `n_unusable_sigma` and is never within
its interval). The same rule serves the conformalized variance methods. The quantile pairs
that are inverted are few for the benchmark datasets (at 0.3173 under 0.5% of the held-back rows,
at the levels 0.2 and 0.4 under 2%, pooled over the repeats) but many for molecules far from the training domain
(789 of 21,298 test molecules of `heavy_atoms_h298`, all of them with up to 6 heavy atoms; 80
of 810 for the Stokes discovery molecules). Sorting is a repair of the outputs of the models
that exist; a head that cannot invert them (a softplus on the interval) needs new models.

Each repeat of a dataset is evaluated on its own, into files under
`results/<scheme>/metrics/`. Two tables are assembled from them in `results/<scheme>/` (not
under version control), one row per
dataset, target, repeat, protocol, draw, method and calibration:
`metrics_sigma.csv`, with the measures that take a standard deviation per
molecule (RMSE, Spearman correlation between error and uncertainty, negative
log-likelihood, miscalibration area, ENCE, sharpness, confidence-curve area),
and `metrics_interval.csv`, with coverage, mean and median width and interval
score at each level (68.27%, 90%, 95%).
[`data/reports/cluster/metrics_sigma_summary.csv`](data/reports/cluster/metrics_sigma_summary.csv)
and
[`data/reports/cluster/metrics_interval_summary.csv`](data/reports/cluster/metrics_interval_summary.csv)
(and the same under `data/reports/random/`)
average them over the draws of each repeat and give the mean and standard
deviation over the 5 repeats. The exact definitions are at the top of
[`src/uqbench/metrics.py`](src/uqbench/metrics.py).

`uv run snakemake metrics` brings the tables and summaries up to date: it
evaluates only the repeats whose prediction files or settings
([`config/analysis.yaml`](config/analysis.yaml)) are newer than their results.
The repeats evaluated are those the prediction manifest lists.

## Stage 6: figures

```
uv run snakemake figures                  # all figures, both schemes
uv run snakemake figures_random           # all figures of one scheme
uv run uqbench figures rmse_higher-N      # one figure, by the file name the manuscript uses
```

draws the figures of the manuscript and its Supporting Information that this
benchmark can produce, into `figures/<scheme>/`: each as PDF, PNG and SVG, with a CSV file
of the numbers it shows. The drawing code follows the notebook of the
original study, so the figures look the same: style, sizes, labels and the
color of each method (the color cycle for Dropout, Ensemble, MVE, Evidential,
CQR, QR). In every figure the methods are in the sequence of the manuscript:
Ensemble, Dropout, Evidential, MVE, QR, CMVE, CQR (those of them the figure
shows). The original figures use Arial; where it is not
installed, Liberation Sans is used, which has the same letter widths.

| Files | Figure |
|---|---|
| `rmse_<group>`, `cal_<group>` | confidence curves and calibration curves of the methods; groups `lower-N`, `higher-N`, `tdc`, `adme`, `qm9_co_training`. In the groups `higher-N` and `tdc`, the confidence curves show only methods without calibration (QR and not CQR), and the calibration curves compare the methods before and after calibration: the uncalibrated methods are dashed (QR at the levels its models were trained at, as in the coverage figures: open markers with error bars, not joined to the corners), and conformalized MVE (CMVE) and CQR are solid lines in the colors of MVE and QR (CMVE a curve at every level; CQR filled markers with error bars at the levels of its models, from `results/<scheme>/metrics_interval.csv`). In the other figures of curves CQR is the only calibrated method, and solid; the diagonal is black and dotted |
| `rmse_selected`, `cal_selected` | confidence curves and calibration curves of six datasets that span the range of sizes and of behaviors (Enamine, LD50, Lipo, Solubility, Clearance and FreeSolv, with their numbers of molecules, in panels (a) to (f)), for the main text. The confidence curves draw the methods without calibration (Ensemble, Dropout, Evidential, MVE and QR; the confidence curve of CQR is that of QR), all dashed, with QR ranked by the width of its interval and its legend giving the nominal coverage of that interval (68.27%), as in the forest plots. The calibration curves add the calibrated methods, which are solid: CMVE, a curve at every level (the coverage of the conformalized normal interval of MVE, calibrated in each draw), and CQR. QR and CQR exist only at the levels their models were trained at, and are markers with error bars (no band, not joined to the corners). The style rules of the main text: uncalibrated methods are dashed with open markers, calibrated ones solid with filled markers, a calibrated method has the color of its uncalibrated counterpart, and the diagonal of perfect calibration is black and dotted. These two have the style of the forest plots, sized for a two-column page (7.0 in wide) |
| `rmse_other`, `cal_other` | the same curves for the nine datasets that the selected ones leave of the fifteen (QM9, QM7, HLM, RLM, PPBR, ER, Delaney, hPPB, rPPB), in a grid of three by three from the largest to the smallest, for the Supporting Information |
| `midpoint_quantiles`, `midpoint_distribution` | what the midpoint of the interval of the quantile models (the point prediction of the manuscript) gives, for the 15 datasets in five rows of three panels: the share of the test targets below each bound of QR and CQR against the level the bound is meant to have, at the levels of the models; and the distribution of the midpoint (at `sigma_alpha`, the same for QR and CQR) against that of the target. Nothing of a model with a third output head, which is not trained here |
| `cal_residual_selected` | observed minus nominal coverage against nominal coverage for MVE, QR, CMVE and CQR on the same six datasets, in panels (a) to (f), with a black dotted line at 0. The others (Ensemble, Dropout, Evidential) are miscalibrated so much that they only fit in `cal_selected`. Every method is drawn at the levels it has in `results/<scheme>/metrics_interval.csv` (those of the trained QR models, with no normal approximation): raw methods are dashed with open markers and conformalized ones solid with filled markers, in the color of their raw method, with the 95% confidence interval over the repeats as error bars. All the panels have the same range of the y axis, wide enough for every bar |
| `coverage_<group>` | observed against nominal coverage of the uncalibrated methods: continuous dashed curves from (0, 0) to (1, 1) for the variance methods (central normal intervals, from the predictions), and open markers with error bars at the trained levels for QR, without a normal approximation and not joined to the corners (from `results/<scheme>/metrics_interval.csv`) |
| `rmse_1`, `spmn_1`, `auce_1`, `ence_1`, `nll_1` and `..._2` | bar charts per dataset and method, from `results/<scheme>/metrics_sigma.csv`. `rmse_1` shows only methods without calibration: QR and not CQR, which have the same RMSE; `rmse-15-datasets` is the same for every dataset of the two groups, in two panels and in the order of the dataset table of the manuscript. `spmn_1`, `auce_1`, `ence_1` and `nll_1` compare the methods before and after calibration: the uncalibrated methods are hatched bars, and conformalized MVE (CMVE) and CQR are plain bars in the colors of MVE and QR |
| `rmse-spmn`, `calibration` | forest plots of every dataset, from the largest to the smallest, from `results/<scheme>/metrics_sigma.csv`: the mean of each method over the repeats and its 95% confidence interval, and a last row with the mean over the datasets (each dataset counts the same; the interval is over the repeats). `rmse-spmn`: normalized RMSE, with the RMSE that the value 1.0 stands for in each dataset, and the rank correlation between uncertainty and absolute error, for the uncalibrated methods. `calibration`: miscalibration area, ENCE and negative log likelihood before and after calibration (open circles: uncalibrated; filled circles: CMVE and CQR); the axes of the last two are inverse hyperbolic sine axes, and that of the likelihood starts at -3. These two have their own style, sized for a two-column page. In the manuscript, those of the cluster scheme are `rmse-spmn-cluster-split` and `calibration-cluster-split` |
| `cqr_uncertainty_distribution` | distributions of the CQR uncertainty |

Everything is measured on the test halves of the `exchangeable` protocol of
stage 5, averaged over the draws of each repeat; curves and bars show the mean
over the 5 repeats and its 95% confidence interval (Student's t). As in the
original study, the dropout, ensemble, mean-variance and evidential models are
drawn without calibration. The definitions are at the top of
[`src/uqbench/figures.py`](src/uqbench/figures.py).

The antibiotic screening figure (`stokes`, Figure 9 of the manuscript) is drawn by
`uqbench --scheme random screening-figures`, from the predictions of the Stokes models for
the 162 Broad molecules, with the definitions of the notebook of the original study
([`src/uqbench/screening.py`](src/uqbench/screening.py)): (a) the RMSE as the least
confident molecules are left out, (b) the calibration curves (QR and CQR as markers at the levels their models were trained at, from the coverage of their own intervals; the other methods as the normal interval of their standard deviation at every level), (c) the hit rate (OD600 below
0.2) of the 50 lowest predictions as the least confident are left out, with the hit rate
without filtering as a dash-dotted line (the mean of the methods, which differ little). It is
drawn in the style of the other figures of the main text, in one row. Each curve is the mean
over the 5 repeats with its 95% confidence interval. CMVE and CQR are calibrated in each
repeat on its first held-back subset (`stokes`) or on its validation molecules
(`stokes-validation`), which gives two versions to compare. A third version
(`stokes-unrelated`) leaves out the 16 discovery molecules that have the same parent compound
as a molecule of the dataset (10 of the 53 hits), which the models may have trained on; the
curves of the other 146 molecules show how much the conclusions owe to them (the hit rate
without filtering falls from 0.69 to 0.61, and the RMSE of CQR at the 96th percentile does not
fall to 0.17). Conformalizing does not change the ranking of the molecules, so MVE and CMVE,
and QR and CQR, overlap in (a) and (c).

Two departures from the notebook. The standard deviation of QR and CQR is that of the
quantile models at the level `sigma_alpha` of `config/analysis.yaml` (0.3173), because the
Stokes models have none at 0.3. And the pairs of bounds are read as everywhere else (see
"Quantile intervals are read the same way everywhere"): the notebook squares the signed
half-width, which orders QR and CQR differently when a pair is inverted (80 of the 810
intervals of the discovery molecules, over the 5 repeats, at 0.3173; the command prints the
count). The inverted pairs are narrow (the two outputs differ little) and their errors are
about the same as the others', so they rank among the most confident molecules.

The figures of the noise experiments (`noise_ga`, `noise_qm9_avg`, `error_curve`) are
drawn from the controlled experiments (see below). Not drawn: the distribution of the
antibiotic data (`stokes_dist`), whose code is not written yet. The benchmark does not
select the miscoverage rate or compare the midpoint with a median model: the paper
does not report either.

## Controlled experiments

Three experiments of the manuscript change the data on purpose: noise added to the labels of some molecules (systematic noise on the group-additivity pool, and on QM9), training on a part of the molecules (domain shift: 7 to 9 heavy atoms, H298 below -350, no nitrogen), and noise on all molecules. They are run once per scenario (`config/scenarios.yaml`, `src/uqbench/scenarios.py`), as the scheme `controlled`, with the same stages and the same checks as the benchmark and a calibration set that is disjoint from the training and validation molecules (an eighth of their number; in the two group-additivity noise scenarios, as many molecules as the validation set has, 142,323, and a test set of the same size).

```
uqbench --scheme controlled train --gpus 0,1,2,3,4,5,6 --per-gpu 2   # 28 models; the folds are written first
uqbench --scheme controlled predict --gpus 0,1,2,3,4,5,6
uqbench --scheme controlled manifests
uv run snakemake controlled        # results/controlled/metrics_groups.csv and figures/controlled/
```

The scenarios are trained with the architecture of the study the manuscript reports (hidden size 1,000, one hidden layer of 1,000 in the feed-forward network, depth 4, batch size 50, 50 epochs). Their predictions are stored with `subset` 0 for a calibration and 1 for a test molecule and with the columns the analysis groups by (`in_domain`, `heavy_atoms`, `has_nitrogen`, `high_noise`, `y_clean`). `results/controlled/metrics_groups.csv` has, for every scenario, method (CMVE and CQR are the conformalized MVE and quantile models) and group of molecules, the errors, the mean standard deviation, the coverage and the conformal correction Delta. The `h298` of QM9 is the total enthalpy in Hartree, as in the study; the noise levels and the threshold are in the same unit. Predictions of this scheme are bundled by `uqbench results pack` once its manifest lists them.

## Systematic-noise tables of the manuscript

```bash
uv run uqbench scenario-tables path/to/main.tex           # show what would change
uv run uqbench scenario-tables path/to/main.tex --write   # update the file
```

`scenario-tables` writes the two tables of predicted uncertainty under systematic noise (labels
`tab:systematic_noise_violet` and `tab:systematic_noise_orange`) from
`results/controlled/metrics_groups.csv`, which `uqbench scenario-metrics` writes. Each table gives, for the molecules
with the larger and with the smaller noise of a scenario, the mean standard deviation that each method predicts (two
decimals), in the sequence of the manuscript: Ensemble, Dropout, Evidential, MVE, QR, CMVE, CQR. Only the tabular
environment is written again, not the caption or anything else. A table whose scenario has no predictions yet is left as
it is. A raw method with molecules whose standard deviation is infinite (the evidential variance is infinite when its
parameter alpha is 1) has an unbounded mean and is written as infinity; molecules whose standard deviation is zero,
negative or undefined (an interval that shrank to nothing or crossed), and all such molecules of a conformalized
method, are left out of the mean, and reported.

## Calibration procedures

```bash
uv run uqbench --scheme cluster predict qm9_dipole enamine ld50 qm7 lipo hlm rlm ppbr mdr1_mdck_er solubility clearance delaney freesolv hppb rppb --part validation   # once; needs the trained models and a GPU
uv run uqbench --scheme cluster calibration-procedures          # the tables, from the predictions
uv run uqbench --scheme cluster calibration-procedures-figure   # the two figures
uv run snakemake procedures --cores 8                          # both steps, on request (not part of the default target)
```

`calibration-procedures` compares three ways of choosing the calibration molecules, on the 15 datasets of the benchmark
(no GPU). **exchangeable**: the two held-back subsets are pooled and divided at random into halves, twice per repeat
(`redraws` in `config/procedures.yaml`; draw 0 is the draw of the benchmark). **shift**: one held-back subset calibrates
and the other tests, and then the reverse. **validation**: the molecules that selected the epoch of the models
calibrate, and each of the two held-back subsets tests in turn (two draws, as in `shift`). Under the cluster split the
validation and held-back subsets hold different clusters, so `shift` is the control for `validation`: the difference
between them is the effect of having selected the models on the calibration molecules. The `exchangeable` draw 0 and the `shift` rows are those of
`results/<scheme>/metrics_*.csv`, as the draws and the measures are the same functions.
Naming a few datasets after the command runs only those: the rows of the others stay in the tables, and a name without
predictions in the manifest is refused.

It writes `results/<scheme>/calibration_procedures_sigma.csv` and `..._interval.csv` (one row per repeat, procedure,
draw, method and calibration, with the measures of stage 5; the intervals also have `delta`, the conformal shift in the
units of the target (infinite when the calibration set is too small for the level), and `relative_delta`, the shift over
the median raw width), and in `data/reports/<scheme>/` the summaries (mean and sample standard deviation over repeats,
the draws of a repeat averaged first; `n_infinite_delta` counts the infinite shifts left out of the means) and
`calibration_procedures_differences.csv`: `validation - exchangeable` and `validation - shift`, paired by repeat, with
the 95% interval (Student's t). The first figure shows, for CQR and CMVE at the level of one standard deviation, the
coverage minus its nominal level and the shift over the raw width, under the three procedures. The second is a forest
plot of the differences in coverage, paired by repeat, with one panel per level (68.27%, 90% and 95% nominal coverage;
`figure_alphas` in `config/procedures.yaml`): `shift - exchangeable` (orange for CQR, green for CMVE) and
`validation - exchangeable` (blue, purple) for each dataset, with the 95% interval. Only the 12 datasets that have all three
levels are drawn (FreeSolv, hPPB and rPPB lack some), so that the rows `Mean` of the panels average the same datasets;
in the row `Mean`, the coloured numbers count the datasets with a negative (left of the zero line) and a positive
difference (right).

`uv run snakemake procedures` runs both steps, on request and not as part of the default target: it needs the
predictions of the validation molecules too, and stops with the command that makes them if they are missing.

## Dataset table of the manuscript

```bash
uv run uqbench table path/to/main.tex           # show what would change
uv run uqbench table path/to/main.tex --write   # update the file
```

`table` sets the number of tasks and of data points in the manuscript's dataset
table from the cleaned data (for Enthalpy+Noise, from the molecules the controlled
experiments use, `used_by` in the configuration). The rows it manages, and the descriptions and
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
