# The steps of the benchmark that need no GPU, as a graph. Snakemake runs the
# steps a requested file needs, in order, and only those whose results are
# missing or out of date:
#
#   uv run snakemake -n            # show what would run, and why
#   uv run snakemake               # the metric tables and the figures, from the stored predictions
#   uv run snakemake metrics       # the metric tables only
#   uv run snakemake figures_random    # the figures of one split scheme
#   uv run snakemake data          # the cleaned data and the partitions
#
# Training and prediction are not steps of this graph, so that no command
# given to Snakemake can train a model, predict with one, or remove either.
# They are run by hand with `uqbench train` and `uqbench predict`, which never
# repeat what is done. The analysis starts from the prediction files listed in
# data/reports/<scheme>/prediction_manifest.csv; `uqbench results pull` gets
# the published ones.
#
# Everything is done once per split scheme (config/splits.yaml), under
# directories named after the scheme: data/splits/<scheme>,
# predictions/<scheme>, results/<scheme>, figures/<scheme> and
# data/reports/<scheme>.
#
# Each step calls `uqbench` for one item (one source file, one dataset, one
# repeat, one figure). A step is repeated when a file it reads is newer than
# its result: a prediction file, or the settings of the analysis
# (config/analysis.yaml). The checksum checks of the `uqbench` stages still
# apply.

from pathlib import Path

import re

from snakemake.exceptions import WorkflowError

from uqbench import figures as figure_code
from uqbench import store
from uqbench.config import load_config, partitioned, source_path
from uqbench.metrics import ANALYSIS_CONFIG, FORMAT as METRICS_FORMAT
from uqbench.controlled_figures import CONTROLLED_FIGURES
from uqbench.scenarios import SCHEME as CONTROLLED
from uqbench.split import load_split_parameters, scheme_parameters

ROOT = Path(workflow.basedir)
CONFIG = load_config(ROOT)
SOURCES = CONFIG["sources"]
DATASETS = CONFIG["datasets"]
PARTITIONED = [name for name, spec in DATASETS.items() if spec.get("split", True)]
# The partitioned datasets of each scheme (a dataset can exist in some schemes only).
PARTITIONED_BY = {scheme: partitioned(DATASETS, scheme) for scheme in load_split_parameters(ROOT)["schemes"]}
SPLITS = load_split_parameters(ROOT)
SCHEMES = SPLITS["schemes"]
ANALYSIS = str(ANALYSIS_CONFIG)
# The prediction files of the held-back molecules that the manifest of each scheme lists, by (dataset, repeat).
# The parts of the predictions (validation, discovery) are not inputs of the analysis.
PREDICTIONS = {scheme: {} for scheme in SCHEMES}
for _scheme in SCHEMES:
    for _row in store.read_manifest(ROOT, _scheme).itertuples():
        if store.part_of(_row.model):
            continue
        _file = store.model_file(_scheme, _row.dataset, int(_row.repeat), _row.model)
        PREDICTIONS[_scheme].setdefault((_row.dataset, int(_row.repeat)), []).append(str(_file))
# The repeats that have predictions.
FOLDS = {scheme: list(PREDICTIONS[scheme]) for scheme in SCHEMES}
# Source files that are downloaded (the others are kept in the repository).
DOWNLOADS = {source["filename"]: name for name, source in SOURCES.items() if "path" not in source}


def relative(path):
    return str(Path(path).relative_to(ROOT))


def source_file(wildcards):
    """The source file a dataset is cleaned from."""
    return relative(source_path(ROOT, SOURCES[DATASETS[wildcards.dataset]["source"]]))


def prediction_files(scheme, dataset, repeat):
    """The prediction files of a repeat that the manifest lists. They are not made here: stop if one is missing."""
    files = PREDICTIONS[scheme].get((dataset, int(repeat)), [])
    missing = [path for path in files if not (ROOT / path).exists()]
    if not files or missing:
        what = f"{missing[0]} is not here" if missing else f"{scheme} {dataset} repeat {repeat} has no predictions in the manifest"
        raise WorkflowError(f"{what}. {store.HOW_TO_GET}")
    return files


def from_predictions(files, schemes):
    """The input of a target that is built from the predictions of some schemes.

    The prediction files are looked for first, so that the target stops with
    the way to get them even where files it asks for are already there (the
    summaries are kept in the repository).
    """

    def inputs(wildcards):
        for scheme in schemes:
            if not FOLDS[scheme]:
                raise WorkflowError(f"{scheme}: no predictions in the manifest. {store.HOW_TO_GET}")
            for dataset, repeat in FOLDS[scheme]:
                prediction_files(scheme, dataset, repeat)
        return expand(files, scheme=schemes)

    return inputs


wildcard_constraints:
    scheme="|".join(SCHEMES),
    dataset="|".join(DATASETS),
    repeat=r"\d+",


STAGES = {
    "metrics": ["data/reports/{scheme}/metrics_sigma_summary.csv", "data/reports/{scheme}/metrics_interval_summary.csv"],
    "figures": expand("figures/{{scheme}}/{figure}.{format}", figure=figure_code.FIGURES, format=["pdf", "svg"]),
}


rule all:
    """The metric tables and the figures of every scheme, from the stored predictions."""
    input:
        from_predictions(sum(STAGES.values(), []), SCHEMES),


# The targets below are for every scheme; add `_<scheme>` for one scheme only,
# as in `snakemake figures_random`.
rule metrics:
    """The measures of the uncertainties: the full tables and their summaries."""
    input:
        from_predictions(STAGES["metrics"], SCHEMES),


rule figures:
    """The figures of the manuscript and its Supporting Information."""
    input:
        from_predictions(STAGES["figures"], SCHEMES),


for _stage, _files in STAGES.items():
    for _scheme in SCHEMES:

        rule:
            name:
                f"{_stage}_{_scheme}"
            input:
                from_predictions(_files, [_scheme]),


rule data:
    """All cleaned datasets and their partitions in every scheme."""
    input:
        expand("data/processed/{dataset}.csv", dataset=DATASETS),
        [f"data/splits/{scheme}/{dataset}.csv" for scheme in SCHEMES for dataset in PARTITIONED_BY[scheme]],
        "data/reports/cleanup_summary.csv",
        expand("data/reports/{scheme}/split_summary.csv", scheme=SCHEMES),


rule fetch:
    """Download one source file and verify its checksum."""
    output:
        "data/raw/{filename}",
    params:
        name=lambda wildcards: DOWNLOADS[wildcards.filename],
        source=lambda wildcards: SOURCES[DOWNLOADS[wildcards.filename]],
    wildcard_constraints:
        filename="|".join(DOWNLOADS),
    shell:
        "uqbench fetch {params.name}"


# `clean` and `split` are checkpoints: after one runs, Snakemake looks again
# at what still needs doing, and a result identical to the previous one
# (compared by content, see profiles/default/config.yaml) repeats nothing
# that reads it.


def cleaned(wildcards):
    """The cleaned file of a dataset, as the result of its `clean` step."""
    return checkpoints.clean.get(dataset=wildcards.dataset).output.table


checkpoint clean:
    """Clean one dataset."""
    input:
        source_file,
    output:
        table="data/processed/{dataset}.csv",
        row="data/reports/cleanup/{dataset}.csv",
    params:
        spec=lambda wildcards: DATASETS[wildcards.dataset],
        source=lambda wildcards: SOURCES[DATASETS[wildcards.dataset]["source"]],
    shell:
        "uqbench clean --no-summary {wildcards.dataset}"


checkpoint split:
    """Partition one cleaned dataset into subsets by one scheme."""
    input:
        cleaned,
    output:
        table="data/splits/{scheme}/{dataset}.csv",
        row="data/reports/{scheme}/splits/{dataset}.csv",
    params:
        parameters=lambda wildcards: scheme_parameters(SPLITS, wildcards.scheme),
    wildcard_constraints:
        dataset="|".join(PARTITIONED),
    shell:
        "uqbench --scheme {wildcards.scheme} split --no-summary {wildcards.dataset}"


rule summaries:
    """Assemble the summary reports from the per-dataset report files."""
    input:
        expand("data/reports/cleanup/{dataset}.csv", dataset=DATASETS),
        [f"data/reports/{scheme}/splits/{dataset}.csv" for scheme in SCHEMES for dataset in PARTITIONED_BY[scheme]],
    output:
        "data/reports/cleanup_summary.csv",
        expand("data/reports/{scheme}/split_summary.csv", scheme=SCHEMES),
    shell:
        "uqbench summary"


# One thread each: the repeats are evaluated side by side on the cores given to
# Snakemake.
rule evaluate:
    """Calibrate and evaluate the uncertainties of one repeat of a dataset."""
    input:
        predictions=lambda wildcards: prediction_files(wildcards.scheme, wildcards.dataset, wildcards.repeat),
        manifest="data/reports/{scheme}/prediction_manifest.csv",
        analysis=ANALYSIS,
    output:
        sigma="results/{scheme}/metrics/{dataset}/repeat_{repeat}_sigma.csv",
        interval="results/{scheme}/metrics/{dataset}/repeat_{repeat}_interval.csv",
    params:
        format=METRICS_FORMAT,
    shell:
        "OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "
        "uqbench --scheme {wildcards.scheme} metrics-job {wildcards.dataset} {wildcards.repeat}"


def repeat_tables(wildcards):
    """The files of the repeats of a scheme that have predictions."""
    if not FOLDS[wildcards.scheme]:
        raise WorkflowError(f"{wildcards.scheme}: no predictions in the manifest. {store.HOW_TO_GET}")
    return [
        f"results/{wildcards.scheme}/metrics/{dataset}/repeat_{repeat}_{table}.csv"
        for dataset, repeat in FOLDS[wildcards.scheme]
        for table in ("sigma", "interval")
    ]


rule metric_tables:
    """Assemble the metric tables of a scheme from the files of the repeats, and summarize them."""
    input:
        repeat_tables,
    output:
        "results/{scheme}/metrics_sigma.csv",
        "results/{scheme}/metrics_interval.csv",
        "data/reports/{scheme}/metrics_sigma_summary.csv",
        "data/reports/{scheme}/metrics_interval_summary.csv",
    shell:
        "uqbench --scheme {wildcards.scheme} metrics-tables"


def figure_inputs(wildcards):
    """What a figure is drawn from: the metric table, the prediction files of its datasets, or both."""
    table = figure_code.metric_table(wildcards.figure)
    inputs = [f"results/{wildcards.scheme}/metrics_{table}.csv"] if table else []
    if figure_code.reads_predictions(wildcards.figure):
        for dataset in figure_code.figure_datasets(wildcards.figure):
            repeats = [repeat for name, repeat in FOLDS[wildcards.scheme] if name == dataset]
            if not repeats:
                raise WorkflowError(f"{wildcards.scheme} {dataset} has no predictions in the manifest. {store.HOW_TO_GET}")
            for repeat in repeats:
                inputs += prediction_files(wildcards.scheme, dataset, repeat)
    return inputs


rule figure:
    """Draw one figure, with the numbers it shows."""
    input:
        figure_inputs,
        analysis=ANALYSIS,
    output:
        "figures/{scheme}/{figure}.pdf",
        "figures/{scheme}/{figure}.png",
        "figures/{scheme}/{figure}.svg",
        "figures/{scheme}/{figure}.csv",
    params:
        format=figure_code.FORMAT,
        figure=lambda wildcards: str(figure_code.FIGURES[wildcards.figure]),
    wildcard_constraints:
        figure="|".join(re.escape(name) for name in figure_code.FIGURES),
    shell:
        "OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "
        "uqbench --scheme {wildcards.scheme} figures {wildcards.figure}"


# The controlled experiments (config/scenarios.yaml, src/uqbench/scenarios.py)
# are analysed like a scheme of their own, but only on request (`snakemake
# controlled`): a copy without their predictions still builds the rest.
CONTROLLED_FILES = [
    str(store.model_file(CONTROLLED, row.dataset, int(row.repeat), row.model))
    for row in store.read_manifest(ROOT, CONTROLLED).itertuples()
    if not store.part_of(row.model)  # the parts of the predictions are not inputs of the analysis
]


def controlled_predictions(wildcards):
    """The prediction files of the controlled experiments. They are not made here: stop if one is missing."""
    missing = [path for path in CONTROLLED_FILES if not (ROOT / path).exists()]
    if not CONTROLLED_FILES or missing:
        what = f"{missing[0]} is not here" if missing else f"{CONTROLLED}: no predictions in the manifest"
        raise WorkflowError(f"{what}. {store.HOW_TO_GET}")
    return CONTROLLED_FILES


rule controlled:
    """The measures and figures of the controlled experiments."""
    input:
        "results/controlled/metrics_groups.csv",
        expand("figures/controlled/{figure}.{format}", figure=CONTROLLED_FIGURES, format=["pdf", "svg"]),


rule controlled_figures:
    """Draw the figures of the controlled experiments from their measures."""
    input:
        "results/controlled/metrics_groups.csv",
    output:
        expand("figures/controlled/{figure}.{format}", figure=CONTROLLED_FIGURES, format=["pdf", "png", "svg", "csv"]),
    shell:
        "uqbench scenario-figures"


rule controlled_metrics:
    """Calibrate and measure the models of every scenario, by group of molecules."""
    input:
        predictions=controlled_predictions,
        manifest="data/reports/controlled/prediction_manifest.csv",
        analysis=ANALYSIS,
        scenarios="config/scenarios.yaml",
    output:
        "results/controlled/metrics_groups.csv",
    shell:
        "uqbench scenario-metrics"
