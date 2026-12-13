# The benchmark as a graph of steps. Snakemake runs the steps a requested file
# needs, in order, and only those whose results are missing or out of date:
#
#   uv run snakemake -n data/splits/cluster/delaney.csv    # show what would run, and why
#   uv run snakemake data/splits/cluster/delaney.csv       # run it
#   uv run snakemake -n                                    # the cleaned data and partitions
#   uv run snakemake -n metrics                            # up to the metric tables
#   uv run snakemake -n figures                            # up to the figures
#   uv run snakemake -n figures_random                     # the same for one split scheme
#
# Everything from the partitions on is done once per split scheme
# (config/splits.yaml), under directories named after the scheme:
# data/splits/<scheme>, runs/<scheme>, predictions/<scheme>, results/<scheme>,
# figures/<scheme> and data/reports/<scheme>.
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
from uqbench.split import load_split_parameters, scheme_parameters
from uqbench.train import dataset_sizes, load_training, model_variants

ROOT = Path(workflow.basedir)
CONFIG = load_config(ROOT)
SOURCES = CONFIG["sources"]
DATASETS = CONFIG["datasets"]
PARTITIONED = [name for name, spec in DATASETS.items() if spec.get("split", True)]
SPLITS = load_split_parameters(ROOT)
SCHEMES = SPLITS["schemes"]
TRAINING = load_training(ROOT)
REPEATS = list(range(TRAINING["repeats"]))
COMMON_OPTIONS = TRAINING.get("chemprop_options", {}) | {"epochs": TRAINING["epochs"]}
# Every model that can be trained for a dataset and repeat: name -> task and options.
MODELS = {name: {"task": task, "options": COMMON_OPTIONS | options} for name, task, options in model_variants(TRAINING)}
# The models of each dataset: the quantile levels depend on its size (config/training.yaml).
SIZES = dataset_sizes(ROOT)
DATASET_MODELS = {
    dataset: [name for name, _, _ in model_variants(TRAINING, SIZES[dataset])] for dataset in PARTITIONED
}
# Source files that are downloaded (the others are kept in the repository).
DOWNLOADS = {source["filename"]: name for name, source in SOURCES.items() if "path" not in source}


def relative(path):
    return str(Path(path).relative_to(ROOT))


def source_file(wildcards):
    """The source file a dataset is cleaned from."""
    return relative(source_path(ROOT, SOURCES[DATASETS[wildcards.dataset]["source"]]))


wildcard_constraints:
    scheme="|".join(SCHEMES),
    dataset="|".join(DATASETS),
    repeat=r"\d+",
    model="|".join(re.escape(name) for name in MODELS),


rule data:
    """All cleaned datasets and their partitions in every scheme."""
    input:
        expand("data/processed/{dataset}.csv", dataset=DATASETS),
        expand("data/splits/{scheme}/{dataset}.csv", scheme=SCHEMES, dataset=PARTITIONED),
        "data/reports/cleanup_summary.csv",
        expand("data/reports/{scheme}/split_summary.csv", scheme=SCHEMES),


# The targets below are for every scheme; add `_<scheme>` for one scheme only,
# as in `snakemake figures_random`.
STAGES = {
    "models": ["data/reports/{scheme}/training_manifest.csv"],
    "predictions": ["data/reports/{scheme}/prediction_manifest.csv"],
    "metrics": ["data/reports/{scheme}/metrics_sigma_summary.csv", "data/reports/{scheme}/metrics_interval_summary.csv"],
    "figures": expand("figures/{{scheme}}/{figure}.pdf", figure=figure_code.FIGURES),
}


rule models:
    """All trained models and the list of them."""
    input:
        expand(STAGES["models"], scheme=SCHEMES),


rule predictions:
    """The predictions of all models for the held-back molecules, and the list of them."""
    input:
        expand(STAGES["predictions"], scheme=SCHEMES),


rule metrics:
    """The measures of the uncertainties: the full tables and their summaries."""
    input:
        expand(STAGES["metrics"], scheme=SCHEMES),


rule figures:
    """The figures of the manuscript and its Supporting Information."""
    input:
        expand(STAGES["figures"], scheme=SCHEMES),


for _stage, _files in STAGES.items():
    for _scheme in SCHEMES:

        rule:
            name:
                f"{_stage}_{_scheme}"
            input:
                expand(_files, scheme=_scheme),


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
        expand("data/reports/{scheme}/splits/{dataset}.csv", scheme=SCHEMES, dataset=PARTITIONED),
    output:
        "data/reports/cleanup_summary.csv",
        expand("data/reports/{scheme}/split_summary.csv", scheme=SCHEMES),
    shell:
        "uqbench summary"


def partition(wildcards):
    """The partition of a dataset, as the result of its `split` step."""
    return checkpoints.split.get(scheme=wildcards.scheme, dataset=wildcards.dataset).output.table


def fold_file(wildcards):
    """The training and validation molecules of a repeat, as the result of its `fold` step."""
    return checkpoints.fold.get(scheme=wildcards.scheme, dataset=wildcards.dataset, repeat=wildcards.repeat).output.fold


def held_back(wildcards):
    """The molecules held back in a repeat, as the result of its `fold` step."""
    fold = checkpoints.fold.get(scheme=wildcards.scheme, dataset=wildcards.dataset, repeat=wildcards.repeat)
    return fold.output.held_back


checkpoint fold:
    """Write the training and validation molecules of one repeat, and the list of those held back."""
    input:
        cleaned,
        partition,
    output:
        fold="runs/{scheme}/{dataset}/repeat_{repeat}/fold.csv",
        held_back="runs/{scheme}/{dataset}/repeat_{repeat}/held_back.csv",
    params:
        n_subsets=SPLITS["n_subsets"],
    wildcard_constraints:
        dataset="|".join(PARTITIONED),
    shell:
        "uqbench --scheme {wildcards.scheme} fold {wildcards.dataset} {wildcards.repeat}"


# A model is trained again when its fold file changes in content or when the
# settings below change: Snakemake then removes the model and trains anew.
# Look at the plan (`snakemake -n`) before running after a change of settings.
rule train:
    """Train one model on a free GPU slot."""
    input:
        fold_file,
    output:
        record="runs/{scheme}/{dataset}/repeat_{repeat}/{model}/job.json",
        model="runs/{scheme}/{dataset}/repeat_{repeat}/{model}/model_0/best.pt",
    params:
        model=lambda wildcards: MODELS[wildcards.model],
        targets=lambda wildcards: list(DATASETS[wildcards.dataset]["targets"]),
        descriptors=lambda wildcards: species_columns(DATASETS[wildcards.dataset]),
    resources:
        gpu_slots=1,
    shell:
        "uqbench --scheme {wildcards.scheme} train-job {wildcards.dataset} {wildcards.repeat} {wildcards.model}"


rule predict:
    """Predict the held-back molecules of one repeat with its models, on a free GPU slot."""
    input:
        cleaned,
        partition,
        held_back,
        records=lambda w: expand(
            "runs/{scheme}/{dataset}/repeat_{repeat}/{model}/job.json",
            scheme=w.scheme,
            dataset=w.dataset,
            repeat=w.repeat,
            model=DATASET_MODELS[w.dataset],
        ),
        models=lambda w: expand(
            "runs/{scheme}/{dataset}/repeat_{repeat}/{model}/model_0/best.pt",
            scheme=w.scheme,
            dataset=w.dataset,
            repeat=w.repeat,
            model=DATASET_MODELS[w.dataset],
        ),
    output:
        table="predictions/{scheme}/{dataset}/repeat_{repeat}.csv",
        record="predictions/{scheme}/{dataset}/repeat_{repeat}.json",
    log:
        "predictions/{scheme}/{dataset}/repeat_{repeat}.log",
    params:
        format=PREDICTION_FORMAT,
        dropout_samples=TRAINING["prediction"]["dropout_samples"],
    resources:
        gpu_slots=1,
    shell:
        "uqbench --scheme {wildcards.scheme} predict-job {wildcards.dataset} {wildcards.repeat} > {log} 2>&1"


rule manifests:
    """List the finished models and the prediction files of a scheme."""
    input:
        [
            f"runs/{{scheme}}/{dataset}/repeat_{repeat}/{model}/job.json"
            for dataset in PARTITIONED
            for repeat in REPEATS
            for model in DATASET_MODELS[dataset]
        ],
        expand("predictions/{{scheme}}/{dataset}/repeat_{repeat}.json", dataset=PARTITIONED, repeat=REPEATS),
    output:
        "data/reports/{scheme}/training_manifest.csv",
        "data/reports/{scheme}/prediction_manifest.csv",
    shell:
        "uqbench --scheme {wildcards.scheme} manifests"


# No GPU and one thread each: the repeats are evaluated side by side on the
# cores given to Snakemake.
rule evaluate:
    """Calibrate and evaluate the uncertainties of one repeat of a dataset."""
    input:
        table="predictions/{scheme}/{dataset}/repeat_{repeat}.csv",
        record="predictions/{scheme}/{dataset}/repeat_{repeat}.json",
    output:
        sigma="results/{scheme}/metrics/{dataset}/repeat_{repeat}_sigma.csv",
        interval="results/{scheme}/metrics/{dataset}/repeat_{repeat}_interval.csv",
    params:
        format=METRICS_FORMAT,
        analysis={key: value for key, value in load_analysis(ROOT).items() if key != "figure_alphas"},
    shell:
        "OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "
        "uqbench --scheme {wildcards.scheme} metrics-job {wildcards.dataset} {wildcards.repeat}"


rule metric_tables:
    """Assemble the metric tables of a scheme from the files of the repeats, and summarize them."""
    input:
        expand(
            "results/{{scheme}}/metrics/{dataset}/repeat_{repeat}_{table}.csv",
            dataset=PARTITIONED,
            repeat=REPEATS,
            table=["sigma", "interval"],
        ),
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
        datasets = figure_code.figure_datasets(wildcards.figure)
        inputs += expand(f"predictions/{wildcards.scheme}/{{dataset}}/repeat_{{repeat}}.csv", dataset=datasets, repeat=REPEATS)
    return inputs


rule figure:
    """Draw one figure, with the numbers it shows."""
    input:
        figure_inputs,
    output:
        "figures/{scheme}/{figure}.pdf",
        "figures/{scheme}/{figure}.png",
        "figures/{scheme}/{figure}.csv",
    params:
        format=figure_code.FORMAT,
        figure=lambda wildcards: str(figure_code.FIGURES[wildcards.figure]),
        analysis=load_analysis(ROOT),
    wildcard_constraints:
        figure="|".join(re.escape(name) for name in figure_code.FIGURES),
    shell:
        "OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "
        "uqbench --scheme {wildcards.scheme} figures {wildcards.figure}"
