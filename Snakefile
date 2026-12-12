# The benchmark as a graph of steps. Snakemake runs the steps a requested file
# needs, in order, and only those whose results are missing or out of date:
#
#   uv run snakemake -n data/splits/delaney.csv    # show what would run, and why
#   uv run snakemake data/splits/delaney.csv       # run it
#   uv run snakemake -n                            # the cleaned data and partitions
#   uv run snakemake -n metrics                    # up to the metric tables
#   uv run snakemake -n figures                    # up to the figures
#
# Each step calls `uqbench` for one item (one source file, one dataset, ...).
# A step is repeated when a file it reads is newer than its result, or when
# its own settings changed: the settings of an item are given as `params`, so
# editing one dataset in config/datasets.yaml repeats the steps of that
# dataset only. The checksum checks of the `uqbench` stages still apply.

from pathlib import Path

import re

from uqbench.clean import species_columns
from uqbench.config import load_config, source_path
from uqbench import figures as figure_code
from uqbench.metrics import FORMAT as METRICS_FORMAT, load_analysis
from uqbench.predict import FORMAT as PREDICTION_FORMAT
from uqbench.split import load_split_parameters
from uqbench.train import load_training, model_variants

ROOT = Path(workflow.basedir)
CONFIG = load_config(ROOT)
SOURCES = CONFIG["sources"]
DATASETS = CONFIG["datasets"]
PARTITIONED = [name for name, spec in DATASETS.items() if spec.get("split", True)]
TRAINING = load_training(ROOT)
REPEATS = list(range(TRAINING["repeats"]))
COMMON_OPTIONS = TRAINING.get("chemprop_options", {}) | {"epochs": TRAINING["epochs"]}
# Every model trained for a dataset and repeat: name -> task and options.
MODELS = {name: {"task": task, "options": COMMON_OPTIONS | options} for name, task, options in model_variants(TRAINING)}
# Source files that are downloaded (the others are kept in the repository).
DOWNLOADS = {source["filename"]: name for name, source in SOURCES.items() if "path" not in source}


def relative(path):
    return str(Path(path).relative_to(ROOT))


def source_file(wildcards):
    """The source file a dataset is cleaned from."""
    return relative(source_path(ROOT, SOURCES[DATASETS[wildcards.dataset]["source"]]))


wildcard_constraints:
    dataset="|".join(DATASETS),
    repeat=r"\d+",
    model="|".join(re.escape(name) for name in MODELS),


rule data:
    """All cleaned datasets and their partitions."""
    input:
        expand("data/processed/{dataset}.csv", dataset=DATASETS),
        expand("data/splits/{dataset}.csv", dataset=PARTITIONED),
        "data/reports/cleanup_summary.csv",
        "data/reports/split_summary.csv",


rule models:
    """All trained models and the list of them."""
    input:
        "data/reports/training_manifest.csv",


rule predictions:
    """The predictions of all models for the held-back molecules, and the list of them."""
    input:
        "data/reports/prediction_manifest.csv",


rule metrics:
    """The measures of the uncertainties: the full tables and their summaries."""
    input:
        "data/reports/metrics_sigma_summary.csv",
        "data/reports/metrics_interval_summary.csv",


rule figures:
    """The figures of the manuscript and its Supporting Information."""
    input:
        expand("figures/{figure}.pdf", figure=figure_code.FIGURES),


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
    """Partition one cleaned dataset into cluster-disjoint subsets."""
    input:
        cleaned,
    output:
        table="data/splits/{dataset}.csv",
        row="data/reports/splits/{dataset}.csv",
    params:
        parameters=load_split_parameters(ROOT),
    wildcard_constraints:
        dataset="|".join(PARTITIONED),
    shell:
        "uqbench split --no-summary {wildcards.dataset}"


rule summaries:
    """Assemble the summary reports from the per-dataset report files."""
    input:
        expand("data/reports/cleanup/{dataset}.csv", dataset=DATASETS),
        expand("data/reports/splits/{dataset}.csv", dataset=PARTITIONED),
    output:
        "data/reports/cleanup_summary.csv",
        "data/reports/split_summary.csv",
    shell:
        "uqbench summary"


def partition(wildcards):
    """The partition of a dataset, as the result of its `split` step."""
    return checkpoints.split.get(dataset=wildcards.dataset).output.table


def fold_file(wildcards):
    """The training and validation molecules of a repeat, as the result of its `fold` step."""
    return checkpoints.fold.get(dataset=wildcards.dataset, repeat=wildcards.repeat).output.fold


def held_back(wildcards):
    """The molecules held back in a repeat, as the result of its `fold` step."""
    return checkpoints.fold.get(dataset=wildcards.dataset, repeat=wildcards.repeat).output.held_back


checkpoint fold:
    """Write the training and validation molecules of one repeat, and the list of those held back."""
    input:
        cleaned,
        partition,
    output:
        fold="runs/{dataset}/repeat_{repeat}/fold.csv",
        held_back="runs/{dataset}/repeat_{repeat}/held_back.csv",
    params:
        n_subsets=load_split_parameters(ROOT)["n_subsets"],
    wildcard_constraints:
        dataset="|".join(PARTITIONED),
    shell:
        "uqbench fold {wildcards.dataset} {wildcards.repeat}"


# A model is trained again when its fold file changes in content or when the
# settings below change: Snakemake then removes the model and trains anew.
# Look at the plan (`snakemake -n`) before running after a change of settings.
rule train:
    """Train one model on a free GPU slot."""
    input:
        fold_file,
    output:
        record="runs/{dataset}/repeat_{repeat}/{model}/job.json",
        model="runs/{dataset}/repeat_{repeat}/{model}/model_0/best.pt",
    params:
        model=lambda wildcards: MODELS[wildcards.model],
        targets=lambda wildcards: list(DATASETS[wildcards.dataset]["targets"]),
        descriptors=lambda wildcards: species_columns(DATASETS[wildcards.dataset]),
    resources:
        gpu_slots=1,
    shell:
        "uqbench train-job {wildcards.dataset} {wildcards.repeat} {wildcards.model}"


rule predict:
    """Predict the held-back molecules of one repeat with its models, on a free GPU slot."""
    input:
        cleaned,
        partition,
        held_back,
        records=expand("runs/{{dataset}}/repeat_{{repeat}}/{model}/job.json", model=MODELS),
        models=expand("runs/{{dataset}}/repeat_{{repeat}}/{model}/model_0/best.pt", model=MODELS),
    output:
        table="predictions/{dataset}/repeat_{repeat}.csv",
        record="predictions/{dataset}/repeat_{repeat}.json",
    log:
        "predictions/{dataset}/repeat_{repeat}.log",
    params:
        format=PREDICTION_FORMAT,
        dropout_samples=TRAINING["prediction"]["dropout_samples"],
    resources:
        gpu_slots=1,
    shell:
        "uqbench predict-job {wildcards.dataset} {wildcards.repeat} > {log} 2>&1"


rule manifests:
    """List the finished models and the prediction files."""
    input:
        expand("runs/{dataset}/repeat_{repeat}/{model}/job.json", dataset=PARTITIONED, repeat=REPEATS, model=MODELS),
        expand("predictions/{dataset}/repeat_{repeat}.json", dataset=PARTITIONED, repeat=REPEATS),
    output:
        "data/reports/training_manifest.csv",
        "data/reports/prediction_manifest.csv",
    shell:
        "uqbench manifests"


# No GPU and one thread each: the repeats are evaluated side by side on the
# cores given to Snakemake.
rule evaluate:
    """Calibrate and evaluate the uncertainties of one repeat of a dataset."""
    input:
        table="predictions/{dataset}/repeat_{repeat}.csv",
        record="predictions/{dataset}/repeat_{repeat}.json",
    output:
        sigma="results/metrics/{dataset}/repeat_{repeat}_sigma.csv",
        interval="results/metrics/{dataset}/repeat_{repeat}_interval.csv",
    params:
        format=METRICS_FORMAT,
        analysis=load_analysis(ROOT),
        alphas=TRAINING["methods"]["quantile"]["alphas"],
    shell:
        "OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "
        "uqbench metrics-job {wildcards.dataset} {wildcards.repeat}"


rule metric_tables:
    """Assemble the metric tables from the files of the repeats, and summarize them."""
    input:
        expand("results/metrics/{dataset}/repeat_{repeat}_{table}.csv", dataset=PARTITIONED, repeat=REPEATS, table=["sigma", "interval"]),
    output:
        "results/metrics_sigma.csv",
        "results/metrics_interval.csv",
        "data/reports/metrics_sigma_summary.csv",
        "data/reports/metrics_interval_summary.csv",
    shell:
        "uqbench metrics-tables"


def figure_inputs(wildcards):
    """What a figure is drawn from: the metric table, or the prediction files of its datasets."""
    if figure_code.reads_metric_table(wildcards.figure):
        return ["results/metrics_sigma.csv"]
    return expand("predictions/{dataset}/repeat_{repeat}.csv", dataset=figure_code.figure_datasets(wildcards.figure), repeat=REPEATS)


rule figure:
    """Draw one figure, with the numbers it shows."""
    input:
        figure_inputs,
    output:
        "figures/{figure}.pdf",
        "figures/{figure}.png",
        "figures/{figure}.csv",
    params:
        format=figure_code.FORMAT,
        figure=lambda wildcards: str(figure_code.FIGURES[wildcards.figure]),
        analysis=load_analysis(ROOT),
        alphas=TRAINING["methods"]["quantile"]["alphas"],
    wildcard_constraints:
        figure="|".join(re.escape(name) for name in figure_code.FIGURES),
    shell:
        "OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uqbench figures {wildcards.figure}"
