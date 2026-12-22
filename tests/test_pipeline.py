"""Tests of the checks that link the stages: raw file -> cleaned file -> partition."""

import hashlib

import pandas as pd
import pytest
import yaml

from uqbench.clean import clean_all
from uqbench.download import ChecksumError, install_verified, verify
from uqbench.fetch import fetch_source
from uqbench.split import split_all

RAW = "SMILES,value\nCCO,1.0\nOCC,3.0\nc1ccccc1,5.0\nCCCCCCCCO,2.0\nCCCCCCCCCO,2.5\nN#CCC#N,4.0\n"


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


@pytest.fixture
def root(tmp_path):
    (tmp_path / "config").mkdir()
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "example.csv").write_text(RAW)
    config = {
        "sources": {"example": {"path": "data/example.csv", "sha256": sha256(RAW)}},
        "datasets": {"example": {"source": "example", "smiles": "SMILES", "targets": {"y": "value"}}},
    }
    (tmp_path / "config" / "datasets.yaml").write_text(yaml.safe_dump(config))
    parameters = {
        "schemes": ["cluster", "random"], "n_subsets": 10, "similarity_report": [0.35, 0.7],
        "cluster": {"cutoff": 0.65}, "random": {"seed": 0}, "fingerprint": {"radius": 2, "n_bits": 2048},
    }  # fmt: skip
    (tmp_path / "config" / "splits.yaml").write_text(yaml.safe_dump(parameters))
    return tmp_path


def test_verify_and_install_verified(tmp_path):
    partial, final = tmp_path / "file.part", tmp_path / "file"
    partial.write_text("content")
    with pytest.raises(ChecksumError):
        install_verified(partial, final, sha256("other"))
    assert not partial.exists() and not final.exists()

    partial.write_text("content")
    install_verified(partial, final, sha256("content"))
    assert final.read_text() == "content" and not partial.exists()
    verify(final, sha256("content"))


def test_fetch_verifies_a_file_kept_in_the_repository(root):
    source = {"path": "data/example.csv", "sha256": sha256(RAW)}
    assert fetch_source(root, source) == "verified (in repository)"
    with pytest.raises(ChecksumError):
        fetch_source(root, source | {"sha256": sha256("other")})


def test_clean_refuses_an_altered_raw_file(root):
    (root / "data" / "example.csv").write_text(RAW.replace("5.0", "6.0"))
    with pytest.raises(ChecksumError):
        clean_all(root)


def test_clean_check_detects_a_changed_processed_file(root):
    assert clean_all(root)
    assert clean_all(root, check=True)
    processed = root / "data" / "processed" / "example.csv"
    processed.write_text(processed.read_text().replace("5.0", "6.0"))
    assert not clean_all(root, check=True)


def test_clean_check_writes_nothing(root):
    assert not clean_all(root, check=True)
    assert not (root / "data" / "processed").exists()
    assert not (root / "data" / "reports").exists()


def test_split_refuses_a_stale_processed_file(root):
    clean_all(root)
    processed = root / "data" / "processed" / "example.csv"
    processed.write_text(processed.read_text().replace("5.0", "6.0"))
    with pytest.raises(ChecksumError):
        split_all(root)


def test_split_check_matches_then_detects_changes(root):
    clean_all(root)
    assert not split_all(root, check=True)  # nothing written yet
    assert split_all(root)
    assert split_all(root, check=True)

    path = root / "data" / "splits" / "cluster" / "example.csv"
    split = pd.read_csv(path)
    split["subset"] = 1 - split["subset"]
    original = path.read_bytes()
    split.to_csv(path, index=False, lineterminator="\n")
    assert not split_all(root, check=True)

    path.write_bytes(original)
    (root / "data" / "splits" / "cluster" / "stray.csv").write_text("id,cluster,subset\n")
    assert not split_all(root, check=True)
    assert split_all(root, ["example"], check=True)  # named datasets only


def test_split_check_detects_a_changed_summary(root):
    clean_all(root)
    split_all(root)
    report = root / "data" / "reports" / "cluster" / "split_summary.csv"
    summary = pd.read_csv(report)
    summary["clusters"] += 1
    summary.to_csv(report, index=False, lineterminator="\n")
    assert not split_all(root, check=True)


def test_finished_jobs_are_done_until_their_plan_changes(root, monkeypatch, capsys):
    import json

    from uqbench import train

    clean_all(root)
    split_all(root)
    (root / "config" / "training.yaml").write_text(
        yaml.safe_dump({"repeats": 1, "epochs": 3, "methods": {"mve": {"task": "regression-mve"}}})
    )
    (job,) = train.list_jobs(root)
    train.write_fold(root, "example", 0)
    assert train.job_state(root, job) == "pending"
    held_back = pd.read_csv(root / "runs" / "cluster" / "example" / "repeat_0" / "held_back.csv")["id"]
    fold = pd.read_csv(root / "runs" / "cluster" / "example" / "repeat_0" / "fold.csv")
    assert not set(held_back) & set(fold["id"]) and len(held_back) + len(fold) == 5

    output = root / job.path
    output.mkdir(parents=True)
    (output / "job.json").write_text(json.dumps(train.job_plan(root, job) | {"model_sha256": "0"}))
    assert train.job_state(root, job) == "done"

    # The same model, trained where the programs were installed elsewhere, is still done.
    saved = train.job_plan(root, job) | {"model_sha256": "0"}
    saved["command"] = [".venv/bin/chemprop", *saved["command"][1:]]
    (output / "job.json").write_text(json.dumps(saved))
    assert train.job_state(root, job) == "done"

    (root / "config" / "training.yaml").write_text(
        yaml.safe_dump({"repeats": 1, "epochs": 4, "methods": {"mve": {"task": "regression-mve"}}})
    )
    (changed,) = train.list_jobs(root)
    assert train.job_state(root, changed) == "stale"
    monkeypatch.setattr(train, "run_job", lambda *args: pytest.fail("nothing may be trained while jobs are stale"))
    assert not train.train_all(root)

    # The training file of a repeat is a record: if the data no longer give it, it is kept and reported.
    (root / "config" / "training.yaml").write_text(
        yaml.safe_dump({"repeats": 1, "epochs": 3, "methods": {"mve": {"task": "regression-mve"}}})
    )
    files = [output.parent / "fold.csv", output.parent / "held_back.csv"]
    for file in files:
        file.write_text(file.read_text() + "from,other,data\n")
    record = json.loads((output / "job.json").read_text()) | {"fold_sha256": train.sha256_of(files[0])}
    (output / "job.json").write_text(json.dumps(record))
    kept = [file.read_bytes() for file in files]
    capsys.readouterr()
    assert not train.train_all(root, dry_run=True) and not train.train_all(root)
    assert [file.read_bytes() for file in files] == kept
    assert "runs/cluster/example/repeat_0" in capsys.readouterr().out


def test_held_back_molecules_are_the_ones_predicted(root):
    from uqbench import predict, train

    clean_all(root)
    split_all(root)
    (root / "config" / "training.yaml").write_text(
        yaml.safe_dump(
            {
                "repeats": 1,
                "epochs": 3,
                "methods": {"mve": {"task": "regression-mve"}},
                "prediction": {"dropout_samples": 10},
            }
        )
    )
    train.write_fold(root, "example", 0)
    frame = predict.held_back_frame(root, "example", 0)
    fold = pd.read_csv(root / "runs" / "cluster" / "example" / "repeat_0" / "fold.csv")
    assert set(frame["subset"]) <= {0, 1} and not set(frame["id"]) & set(fold["id"])
    assert len(frame) + len(fold) == 5
    assert predict.fold_state(root, "example", 0) == "untrained"  # no models yet


def test_schemes_are_kept_apart(root):
    """Each scheme has its own partition, folds and job directories; the seeds of a job are shared."""
    from uqbench import train

    clean_all(root)
    assert split_all(root) and split_all(root, scheme="random")
    assert split_all(root, check=True) and split_all(root, check=True, scheme="random")
    cluster = pd.read_csv(root / "data" / "splits" / "cluster" / "example.csv")
    random = pd.read_csv(root / "data" / "splits" / "random" / "example.csv")
    assert "cluster" in cluster and "cluster" not in random
    assert sorted(cluster["id"]) == sorted(random["id"])
    assert (root / "data" / "reports" / "random" / "split_summary.csv").exists()
    (root / "config" / "training.yaml").write_text(
        yaml.safe_dump({"repeats": 1, "epochs": 3, "methods": {"mve": {"task": "regression-mve"}}})
    )
    (first,) = train.list_jobs(root)
    (second,) = train.list_jobs(root, scheme="random")
    assert first.seed == second.seed and first.path != second.path
    assert train.write_fold(root, "example", 0, "random") == root / "runs" / "random" / "example" / "repeat_0" / "fold.csv"
    with pytest.raises(ValueError):
        train.list_jobs(root, scheme="scaffold")


def test_predictions_are_added_model_by_model_and_never_redone(root, monkeypatch, capsys):
    """A new model adds a prediction file; the files of the other models are left as they are."""
    import json

    import numpy as np

    from uqbench import predict, store, train

    clean_all(root)
    split_all(root)
    methods = {"mve": {"task": "regression-mve"}}
    settings = {"repeats": 1, "epochs": 3, "prediction": {"dropout_samples": 10}}

    def configure():
        (root / "config" / "training.yaml").write_text(yaml.safe_dump(settings | {"methods": methods}))
        jobs = {job.model: job for job in train.list_jobs(root)}
        for job in jobs.values():  # as if every model had been trained
            (root / job.path).mkdir(parents=True, exist_ok=True)
            record = root / job.path / "job.json"
            if not record.exists():
                record.write_text(json.dumps(train.job_plan(root, job) | {"model_sha256": job.model}))
        return jobs

    (root / "config" / "training.yaml").write_text(yaml.safe_dump(settings | {"methods": methods}))
    train.write_fold(root, "example", 0)
    (job,) = train.list_jobs(root)
    assert predict.model_state(root, job) == "untrained"
    jobs = configure()
    assert predict.model_state(root, jobs["mve"]) == "pending"

    asked = []

    def fake_models(root, jobs, frame, targets, dropout_samples, part=""):
        for job in jobs:
            asked.append(job.model)
            yield job, {name: np.full((len(frame), len(targets)), 0.5) for name in predict.output_columns(job)}

    monkeypatch.setattr(predict, "predict_models", fake_models)
    predict.predict_fold(root, "example", 0)
    mve = root / store.model_file("cluster", "example", 0, "mve")
    assert asked == ["mve"] and predict.model_state(root, jobs["mve"]) == "done"
    assert pd.read_csv(mve).columns.tolist() == ["mve_mean", "mve_var"]
    assert len(pd.read_csv(mve)) == len(pd.read_csv(root / store.model_file("cluster", "example", 0, "keys"))) > 0
    before = (mve.read_bytes(), mve.stat().st_mtime_ns)

    methods["dropout"] = {"task": "regression", "options": {"dropout": 0.1}}
    jobs = configure()
    assert predict.fold_state(root, "example", 0) == "pending"
    from uqbench import metrics

    predict.write_manifest(root)
    capsys.readouterr()  # a repeat that lacks a model of the configuration is not analysed
    assert not metrics.metrics_job(root, "example", 0) and "dropout" in capsys.readouterr().out
    predict.predict_fold(root, "example", 0)
    assert asked == ["mve", "dropout"]  # the new model only
    assert (mve.read_bytes(), mve.stat().st_mtime_ns) == before
    assert predict.fold_state(root, "example", 0) == "done"
    # The files are listed in the order of the configuration (written here in alphabetical order).
    assert predict.write_manifest(root)["model"].tolist() == ["keys", "dropout", "mve"]
    table = store.load_predictions(root, "cluster", "example", 0)
    assert list(table) == ["id", "subset", "target", "y", "dropout_mean", "dropout_var", "mve_mean", "mve_var"]

    # Another model under the same name: its predictions are a conflict, and are neither redone nor listed.
    record = root / jobs["mve"].path / "job.json"
    record.write_text(json.dumps(json.loads(record.read_text()) | {"model_sha256": "retrained"}))
    assert predict.model_state(root, jobs["mve"]) == "conflict" and predict.fold_state(root, "example", 0) == "conflict"
    predict.predict_fold(root, "example", 0)
    assert asked == ["mve", "dropout"] and (mve.read_bytes(), mve.stat().st_mtime_ns) == before
    listed = predict.write_manifest(root)  # the manifest keeps what it said about that file
    assert listed["model"].tolist() == ["keys", "dropout", "mve"]
    assert listed["sha256"].tolist()[2] == json.loads(mve.with_suffix(".json").read_text())["sha256"]
    assert not predict.predict_all(root, dry_run=True)


def test_manifests_keep_what_is_not_on_this_machine(root, monkeypatch, capsys):
    """Where the models or the predictions are absent (a clone), writing the manifests loses nothing."""
    import json
    import shutil

    from uqbench import predict, store, train

    clean_all(root)
    split_all(root)
    settings = {"repeats": 1, "epochs": 3, "prediction": {"dropout_samples": 10}, "methods": {"mve": {"task": "regression-mve"}}}
    (root / "config" / "training.yaml").write_text(yaml.safe_dump(settings))
    train.write_fold(root, "example", 0)
    (job,) = train.list_jobs(root)
    (root / job.path).mkdir(parents=True)
    record = train.job_plan(root, job) | {"model_sha256": "m", "chemprop": "c", "torch": "t"}
    (root / job.path / "job.json").write_text(json.dumps(record))
    keys = pd.DataFrame({"id": ["a"], "subset": [0], "target": ["y"], "y": [1.0]})
    store.write_keys(root, "cluster", "example", 0, keys, {})
    columns = pd.DataFrame({"mve_mean": [1.0], "mve_var": [0.5]})
    store.write_model(root, "cluster", "example", 0, "mve", columns, predict.model_plan(root, job))
    models, predictions = train.write_manifest(root), predict.write_manifest(root)
    assert len(models) == 1 and predictions["model"].tolist() == ["keys", "mve"]
    files = [root / train.manifest_path("cluster"), root / store.manifest_path("cluster")]
    written = [file.read_bytes() for file in files]

    # Predictions that the manifest lists and that are not here are not predicted again.
    shutil.rmtree(root / "predictions")
    assert predict.model_state(root, job) == "elsewhere"
    monkeypatch.setattr(predict, "predict_models", lambda *args: pytest.fail("the predictions exist elsewhere"))
    predict.predict_fold(root, "example", 0)
    assert predict.predict_all(root, dry_run=True) and "uqbench results pull" in capsys.readouterr().out
    assert not (root / "predictions").exists()

    # Nor are models that the manifest lists and that are not here trained again.
    shutil.rmtree(root / "runs")
    monkeypatch.setattr(train, "run_job", lambda *args: pytest.fail("the model exists elsewhere"))
    assert train.train_all(root) and "uqbench results pull" in capsys.readouterr().out
    assert not (root / job.path).exists()
    pd.testing.assert_frame_equal(train.write_manifest(root).astype(str), models.astype(str))
    pd.testing.assert_frame_equal(predict.write_manifest(root).astype(str), predictions.astype(str))
    assert [file.read_bytes() for file in files] == written

    settings["methods"] = {"dropout": {"task": "regression", "options": {"dropout": 0.1}}}  # mve is retired
    (root / "config" / "training.yaml").write_text(yaml.safe_dump(settings))
    assert train.write_manifest(root).empty and predict.write_manifest(root).empty


def test_the_validation_molecules_are_predicted_apart_from_the_held_back_ones(root, monkeypatch):
    """The part ``validation`` has the molecules that selected the epoch; the held-back files are left as they are."""
    import json

    import numpy as np

    from uqbench import predict, store, train

    clean_all(root)
    split_all(root)
    settings = {"repeats": 1, "epochs": 3, "prediction": {"dropout_samples": 10}, "methods": {"mve": {"task": "regression-mve"}}}
    (root / "config" / "training.yaml").write_text(yaml.safe_dump(settings))
    train.write_fold(root, "example", 0)
    (job,) = train.list_jobs(root)
    (root / job.path).mkdir(parents=True)
    (root / job.path / "job.json").write_text(json.dumps(train.job_plan(root, job) | {"model_sha256": "m"}))
    fold = pd.read_csv(root / "runs" / "cluster" / "example" / "repeat_0" / "fold.csv")
    validation = predict.prediction_frame(root, "example", 0, "cluster", part="validation")
    assert set(validation["id"]) == set(fold.loc[fold["split"] == "val", "id"]) and len(validation) > 0
    assert not set(validation["id"]) & set(predict.held_back_frame(root, "example", 0)["id"])
    assert predict.prediction_frame(root, "example", 0, "cluster").equals(predict.held_back_frame(root, "example", 0))

    def fake_models(root, jobs, frame, targets, dropout_samples, part=""):
        for job in jobs:
            yield job, {name: np.full((len(frame), len(targets)), 0.5) for name in predict.output_columns(job)}

    monkeypatch.setattr(predict, "predict_models", fake_models)
    predict.predict_fold(root, "example", 0)
    held_back = root / store.model_file("cluster", "example", 0, "mve")
    before = held_back.read_bytes()
    assert predict.model_state(root, job, part="validation") == "pending" and predict.model_state(root, job) == "done"
    predict.predict_fold(root, "example", 0, part="validation")
    assert predict.model_state(root, job, part="validation") == "done"
    assert held_back.read_bytes() == before
    assert predict.write_manifest(root)["model"].tolist() == ["keys", "mve", "validation/keys", "validation/mve"]
    default = store.load_predictions(root, "cluster", "example", 0)
    part = store.load_predictions(root, "cluster", "example", 0, part="validation")
    assert set(default["id"]) | set(part["id"]) == set(pd.read_csv(root / "data" / "processed" / "example.csv")["id"])
    assert set(part["id"]) == set(validation["id"]) and set(part["subset"]) == set(validation["subset"])
    # the same part again changes nothing and asks nothing
    monkeypatch.setattr(predict, "predict_models", lambda *args: pytest.fail("the validation predictions exist"))
    predict.predict_fold(root, "example", 0, part="validation")


def test_the_discovery_molecules_of_a_dataset_are_those_of_the_dataset_it_names(root):
    from uqbench import predict, train

    extra = "SMILES,value\nCCCC,0.5\nCCCCC,0.7\n"
    (root / "data" / "extra.csv").write_text(extra)
    config = yaml.safe_load((root / "config" / "datasets.yaml").read_text())
    config["sources"]["extra"] = {"path": "data/extra.csv", "sha256": sha256(extra)}
    config["datasets"]["extra"] = {"source": "extra", "smiles": "SMILES", "targets": {"y": "value"}, "split": False}
    config["datasets"]["example"]["discovery"] = "extra"
    (root / "config" / "datasets.yaml").write_text(yaml.safe_dump(config))
    clean_all(root)
    split_all(root)
    (root / "config" / "training.yaml").write_text(
        yaml.safe_dump({"repeats": 1, "epochs": 3, "methods": {"mve": {"task": "regression-mve"}}, "prediction": {"dropout_samples": 10}})
    )
    train.write_fold(root, "example", 0)
    assert predict.available_parts(root, "cluster", "example") == ["validation", "discovery"]
    assert predict.available_parts(root, "cluster", "extra") == ["validation"]  # a dataset without the key has no discovery set
    frame = predict.prediction_frame(root, "example", 0, "cluster", part="discovery")
    assert dict(zip(frame["smiles"], frame["y"])) == {"CCCC": 0.5, "CCCCC": 0.7} and set(frame["subset"]) == {predict.DISCOVERY_SUBSET}
    with pytest.raises(ValueError, match="no part"):
        predict.prediction_frame(root, "extra", 0, "cluster", part="discovery")


# ---- parts of the predictions: states, input files and the command of a worker ---------------------------------


def trained_example(root, methods, discovery: bool = False):
    """Clean and split the example dataset and give it finished (fake) models of the named methods in repeat 0."""
    import json

    from uqbench import train

    if discovery:
        extra = "SMILES,value\nCCCC,0.5\nCCCCC,0.7\n"
        (root / "data" / "extra.csv").write_text(extra)
        config = yaml.safe_load((root / "config" / "datasets.yaml").read_text())
        config["sources"]["extra"] = {"path": "data/extra.csv", "sha256": sha256(extra)}
        config["datasets"]["extra"] = {"source": "extra", "smiles": "SMILES", "targets": {"y": "value"}, "split": False}
        config["datasets"]["example"]["discovery"] = "extra"
        (root / "config" / "datasets.yaml").write_text(yaml.safe_dump(config))
    clean_all(root)
    split_all(root)
    tasks = {"mve": {"task": "regression-mve"}, "dropout": {"task": "regression", "options": {"dropout": 0.1}}}
    settings = {"repeats": 1, "epochs": 3, "prediction": {"dropout_samples": 10}, "methods": {name: tasks[name] for name in methods}}
    (root / "config" / "training.yaml").write_text(yaml.safe_dump(settings))
    train.write_fold(root, "example", 0)
    jobs = train.list_jobs(root)
    for job in jobs:
        (root / job.path).mkdir(parents=True)
        (root / job.path / "job.json").write_text(json.dumps(train.job_plan(root, job) | {"model_sha256": "m"}))
    return jobs


def fake_predictions(monkeypatch):
    import numpy as np

    from uqbench import predict

    def fake_models(root, jobs, frame, targets, dropout_samples, part=""):
        for job in jobs:
            yield job, {name: np.full((len(frame), len(targets)), 0.5) for name in predict.output_columns(job)}

    monkeypatch.setattr(predict, "predict_models", fake_models)


def test_a_part_that_no_longer_matches_is_a_conflict_and_not_an_error(root, monkeypatch):
    from uqbench import predict, store

    (job,) = trained_example(root, ["mve"])
    fake_predictions(monkeypatch)
    predict.predict_fold(root, "example", 0)
    predict.predict_fold(root, "example", 0, part="validation")
    assert predict.model_state(root, job, part="validation") == "done"
    assert len(predict.write_manifest(root)) == 4
    with open(root / "data" / "processed" / "example.csv", "a") as file:  # the cleaned file changes
        file.write("x\n")
    for part in ("", "validation"):
        assert predict.model_state(root, job, part=part) == "conflict"
    manifest = predict.write_manifest(root)  # keeps the lines it has and does not stop
    assert manifest["model"].tolist() == ["keys", "mve", "validation/keys", "validation/mve"]
    assert store.listed(root, "cluster") == {("example", 0, name) for name in ("keys", "mve", "validation/keys", "validation/mve")}


def test_the_molecules_of_a_part_are_built_once_for_all_the_models_of_a_repeat(root, monkeypatch):
    from uqbench import predict

    jobs = trained_example(root, ["mve", "dropout"])
    fake_predictions(monkeypatch)
    predict.predict_fold(root, "example", 0, part="validation")
    calls = []
    original = predict.prediction_frame
    monkeypatch.setattr(predict, "prediction_frame", lambda *args, **kwargs: calls.append(args) or original(*args, **kwargs))
    states = predict.fold_states(root, "example", 0, "cluster", "validation")
    assert set(states.values()) == {"done"} and len(states) == len(jobs) == 2
    assert len(calls) == 1
    calls.clear()
    predict.write_manifest(root)
    assert len(calls) <= 2  # the validation part of the repeat, once for all its models (and nothing else)


def test_two_parts_of_a_repeat_do_not_share_their_input_file(root):
    from uqbench import predict

    (job,) = trained_example(root, ["mve"])
    paths = {part: predict.input_file(root, job, part) for part in ("", "validation", "discovery")}
    assert len(set(paths.values())) == 3
    assert all(path.name == "molecules.input.csv" for path in paths.values())


def test_a_discovery_set_that_shares_a_molecule_with_its_dataset_is_refused(root):
    from uqbench import predict

    trained_example(root, ["mve"], discovery=True)
    assert len(predict.prediction_frame(root, "example", 0, "cluster", part="discovery")) == 2
    extra = "SMILES,value\nCCCC,0.5\nOCC,1.0\n"  # OCC is also in the dataset, written as CCO
    (root / "data" / "extra.csv").write_text(extra)
    config = yaml.safe_load((root / "config" / "datasets.yaml").read_text())
    config["sources"]["extra"]["sha256"] = sha256(extra)
    (root / "config" / "datasets.yaml").write_text(yaml.safe_dump(config))
    clean_all(root, ["extra"])
    with pytest.raises(ValueError, match="share"):
        predict.prediction_frame(root, "example", 0, "cluster", part="discovery")


def test_the_discovery_set_of_the_antibiotic_dataset_shares_no_molecule_with_it():
    """The files of the repository: no Broad molecule is a Stokes molecule, by the identifier of the benchmark."""
    import shutil
    import tempfile
    from pathlib import Path

    repository = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        shutil.copytree(repository / "config", root / "config")
        shutil.copytree(repository / "data" / "external", root / "data" / "external")
        clean_all(root, ["stokes", "stokes_discovery"], summary=False)
        stokes = pd.read_csv(root / "data" / "processed" / "stokes.csv")
        broad = pd.read_csv(root / "data" / "processed" / "stokes_discovery.csv")
    assert len(broad) == 162 and len(stokes) == 341
    assert not set(stokes["id"]) & set(broad["id"])


def test_a_worker_is_given_the_part_and_the_featurizers_of_the_model_are_the_ones_it_was_trained_with(monkeypatch):
    from pathlib import Path

    from uqbench import predict

    calls = []
    monkeypatch.setattr(predict, "predict_fold", lambda *args: calls.append(args))
    for part in ("", "validation"):
        command = predict.fold_command(Path("/r"), "d", 3, "random", part)
        predict.main(command[command.index("uqbench.predict") + 1 :])
    assert calls == [(Path("/r"), "d", 3, "random", ""), (Path("/r"), "d", 3, "random", "validation")]
    assert predict.featurizers_of({"options": {"molecule-featurizers": "v1_rdkit_2d_normalized"}}) == ["v1_rdkit_2d_normalized"]
    assert predict.featurizers_of({"options": {"dropout": 0.1}}) == []


def test_predicting_a_part_is_planned_only_for_the_datasets_that_have_it(root, monkeypatch, capsys):
    from uqbench import predict

    trained_example(root, ["mve"])
    assert predict.predict_all(root, part="validation", dry_run=True) is False  # the validation molecules wait for their predictions
    assert "1 to predict" in capsys.readouterr().out
    assert predict.predict_all(root, part="discovery", dry_run=True) is True  # the example has no discovery set
    assert "0 models in 0 repeats" in capsys.readouterr().out


# ---- a dataset that exists in some schemes only ---------------------------------------------------------------


def test_a_dataset_restricted_to_some_schemes_is_partitioned_and_trained_only_there(root):
    from uqbench import split, train
    from uqbench.config import load_config, partitioned

    config = yaml.safe_load((root / "config" / "datasets.yaml").read_text())
    config["datasets"]["example"]["schemes"] = ["random"]
    (root / "config" / "datasets.yaml").write_text(yaml.safe_dump(config))
    datasets = load_config(root)["datasets"]
    assert partitioned(datasets, "random") == ["example"] and partitioned(datasets, "cluster") == []
    clean_all(root)
    (root / "config" / "training.yaml").write_text(yaml.safe_dump({"repeats": 1, "epochs": 3, "methods": {"mve": {"task": "regression-mve"}}}))
    assert len(train.list_jobs(root, scheme="random")) == 1 and train.list_jobs(root, scheme="cluster") == []
    assert split.split_all(root, scheme="cluster", check=True)  # nothing to compare: the check does not fail
    with pytest.raises(ValueError, match="not partitioned by this stage"):
        split.split_all(root, ["example"], scheme="cluster")
    with pytest.raises(ValueError, match="not trained by this stage"):
        train.list_jobs(root, ["example"], scheme="cluster")
    split.split_all(root, scheme="random")
    assert (root / "data" / "splits" / "random" / "example.csv").exists() and not (root / "data" / "splits" / "cluster" / "example.csv").exists()


def test_the_antibiotic_datasets_of_the_repository_are_in_the_random_scheme_only():
    from pathlib import Path

    from uqbench import train

    repository = Path(__file__).resolve().parents[1]
    assert any(job.dataset == "stokes" for job in train.list_jobs(repository, scheme="random"))
    assert not any(job.dataset == "stokes" for job in train.list_jobs(repository, scheme="cluster"))


# ---- mistakes in the configuration are reported ---------------------------------------------------------------


def test_settings_for_a_dataset_that_is_not_configured_are_an_error(root):
    from uqbench import train

    clean_all(root)
    settings = {"repeats": 1, "epochs": 3, "methods": {"mve": {"task": "regression-mve"}}, "datasets": {"exmaple": {"chemprop_options": {"depth": 2}}}}
    (root / "config" / "training.yaml").write_text(yaml.safe_dump(settings))
    with pytest.raises(ValueError, match="exmaple"):
        train.list_jobs(root)


def test_predicting_a_part_that_a_named_dataset_does_not_have_is_an_error(root):
    from uqbench import predict

    trained_example(root, ["mve"])
    with pytest.raises(ValueError, match="no part 'discovery'"):
        predict.predict_all(root, ["example"], part="discovery", dry_run=True)


def test_cleaning_says_that_a_dataset_was_downsampled(root, capsys):
    config = yaml.safe_load((root / "config" / "datasets.yaml").read_text())
    config["datasets"]["example"]["downsample"] = {"target": "y", "above": 2.0, "fraction": 0.5, "seed": 0}
    (root / "config" / "datasets.yaml").write_text(yaml.safe_dump(config))
    clean_all(root)
    assert "downsampled: every molecule with y at or below 2.0 and 50% of the others" in capsys.readouterr().out
