"""Tests of the Snakemake workflow: it analyses stored predictions and can never train or predict."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from uqbench import store

REPOSITORY = Path(__file__).parents[1]
SNAKEMAKE = [sys.executable, "-m", "snakemake"]


def run(root: Path, *arguments: str) -> subprocess.CompletedProcess:
    return subprocess.run([*SNAKEMAKE, *arguments], cwd=root, capture_output=True, text=True)


@pytest.fixture
def copy(tmp_path):
    """The files of the repository that a clone has: no data, models, predictions or Snakemake records."""
    tracked = subprocess.run(["git", "ls-files"], cwd=REPOSITORY, capture_output=True, text=True, check=True).stdout.split()
    for name in tracked:
        if (REPOSITORY / name).exists() and not name.startswith(("tests/", "figures/")):
            (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(REPOSITORY / name, tmp_path / name)
    return tmp_path


def with_predictions(root: Path) -> Path:
    """Replace the manifests by one small repeat of one dataset and write its prediction files."""
    from test_metrics import predictions

    from uqbench.train import list_jobs

    configured = [job.model for job in list_jobs(root, ["delaney"], [0])]
    alphas = [float(model.removeprefix("quantile_")) for model in configured if model.startswith("quantile_")]
    table = predictions(n=400, alphas=alphas)
    table.insert(2, "target", "logSolubility")
    keys = ["id", "subset", "target", "y"]
    models = list(dict.fromkeys(store.model_of_column(name) for name in table if name not in keys))
    for scheme in ("cluster", "random"):
        (root / store.manifest_path(scheme)).unlink()
        store.write_keys(root, scheme, "delaney", 0, table[keys], {})
        for model in models:
            columns = table[[name for name in table if name not in keys and store.model_of_column(name) == model]]
            store.write_model(root, scheme, "delaney", 0, model, columns, {})
        store.write_manifest(root, scheme, [("delaney", 0, model) for model in models])
    assert set(models) == set(configured)
    return root


def planned(output: str) -> dict[str, int]:
    """Return the number of jobs per rule in the plan that a dry run prints."""
    lines = output.split("Job stats:")[-1].splitlines() if "Job stats:" in output else []
    counts = {}
    for line in lines[3:]:
        parts = line.split()
        if len(parts) != 2 or not parts[1].isdigit():
            break
        counts[parts[0]] = int(parts[1])
    counts.pop("total", None)
    return counts


def test_the_workflow_has_no_rule_that_trains_or_predicts():
    rules = [line.split()[0] for line in run(REPOSITORY, "--list-rules").stdout.splitlines() if line.strip()]
    assert {"all", "evaluate", "metric_tables", "figure", "clean", "split"} <= set(rules)
    assert not {"train", "predict", "fold", "manifests", "models", "predictions"} & set(rules)


def test_a_copy_without_predictions_plans_nothing_and_says_how_to_get_them(copy):
    for arguments in ([], ["metrics"], ["--forcerun", "evaluate", "metrics"]):  # the last one is a mistyped command
        result = run(copy, "-n", *arguments)
        assert result.returncode != 0, arguments
        assert "uqbench results pull" in result.stdout + result.stderr, arguments
        assert planned(result.stdout) == {}, arguments


def test_only_the_analysis_is_planned_and_a_change_of_settings_is_noticed_without_records(copy):
    with_predictions(copy)
    assert planned(run(copy, "-n", "metrics").stdout) == {"evaluate": 2, "metric_tables": 2, "metrics": 1}
    done = run(copy, "metrics")
    assert done.returncode == 0, done.stderr[-2000:]
    summary = pd.read_csv(copy / "data" / "reports" / "cluster" / "metrics_sigma_summary.csv")
    assert set(summary["dataset"]) == {"delaney"} and set(summary["repeats"]) == {1}
    assert planned(run(copy, "-n", "metrics").stdout) == {}

    shutil.rmtree(copy / ".snakemake")  # as in a copy made elsewhere: no record of what was run
    assert planned(run(copy, "-n", "metrics").stdout) == {}
    settings = copy / "config" / "analysis.yaml"
    settings.write_text(settings.read_text().replace("redraws: 1", "redraws: 2"))
    later = (copy / "results" / "cluster" / "metrics_sigma.csv").stat().st_mtime + 10
    os.utime(settings, (later, later))
    assert planned(run(copy, "-n", "metrics").stdout)["evaluate"] == 2


def test_the_parts_of_the_predictions_are_not_inputs_of_the_analysis(copy):
    """A manifest that lists a validation part plans the same analysis, with or without the files of the part."""
    with_predictions(copy)
    before = planned(run(copy, "-n", "metrics").stdout)
    manifest = store.read_manifest(copy, "cluster")
    models = [model for model in manifest["model"] if model != "keys"]
    keys = pd.DataFrame({"id": ["a"], "subset": [2], "target": ["logSolubility"], "y": ["1"]})
    store.write_keys(copy, "cluster", "delaney", 0, keys, {}, "validation")
    store.write_model(copy, "cluster", "delaney", 0, models[0], pd.DataFrame({f"{models[0]}_mean": ["1"]}), {}, "validation")
    store.write_manifest(copy, "cluster", [("delaney", 0, model) for model in models] + [("delaney", 0, f"validation/{models[0]}")])
    assert len(store.read_manifest(copy, "cluster")) == len(manifest) + 2
    assert planned(run(copy, "-n", "metrics").stdout) == before == {"evaluate": 2, "metric_tables": 2, "metrics": 1}
    shutil.rmtree(copy / "predictions" / "cluster" / "delaney" / "repeat_0" / "validation")  # a copy that has the held-back files only
    result = run(copy, "-n", "metrics")
    assert result.returncode == 0 and planned(result.stdout) == before, result.stderr[-1500:]


def test_training_and_prediction_have_one_command_each(capsys):
    from uqbench.cli import main

    with pytest.raises(SystemExit):
        main(["--help"])
    commands = capsys.readouterr().out.split("{")[1].split("}")[0].split(",")
    assert {"train", "predict", "results", "migrate-predictions", "metrics", "figures"} <= set(commands)
    assert not {"train-job", "predict-job", "fold"} & set(commands)  # they served the workflow only


def test_the_controlled_experiments_are_analysed_only_on_request(copy):
    plan = run(copy, "-n")
    assert "controlled_metrics" not in plan.stdout + plan.stderr  # a copy without their predictions builds the rest
    asked = run(copy, "-n", "controlled")
    said = asked.stdout + asked.stderr  # the manifests are in a copy, the prediction files are not
    assert asked.returncode != 0 and "predictions/controlled/" in said and "is not here" in said and "uqbench results pull" in said
    assert "train" not in {line.split()[-1] for line in (asked.stdout + asked.stderr).splitlines() if line.startswith("rule ")}


def with_empty_files(root: Path, scheme: str = "cluster", parts: bool = True) -> list[Path]:
    """Create empty prediction files for what the manifest lists (the planning looks for the files, it does not read them)."""
    paths = []
    for row in store.read_manifest(root, scheme).itertuples():
        if parts or not store.part_of(row.model):
            path = root / store.model_file(scheme, row.dataset, int(row.repeat), row.model)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
            paths.append(path)
    return paths


def test_the_calibration_procedures_are_planned_on_request_from_the_predictions_with_the_validation_ones(copy):
    with_empty_files(copy)
    assert planned(run(copy, "-n", "procedures").stdout) == {"procedure_tables": 1, "procedure_figures": 1, "procedures": 1}
    assert "procedure_tables" not in planned(run(copy, "-n").stdout)  # the default target does not need the validation predictions


def test_the_calibration_procedures_stop_and_say_how_to_get_what_is_missing(copy):
    result = run(copy, "-n", "procedures")  # no prediction files at all
    assert result.returncode != 0 and "uqbench results pull" in result.stdout + result.stderr and planned(result.stdout) == {}
    with_empty_files(copy, parts=False)  # the held-back predictions only, as in a copy that predates the validation ones
    result = run(copy, "-n", "procedures")
    assert result.returncode != 0 and "--part validation" in result.stdout + result.stderr and planned(result.stdout) == {}
