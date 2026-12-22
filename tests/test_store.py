"""Tests of the prediction store: one file per model, checked against the manifest, never overwritten."""

import hashlib
import json

import pandas as pd
import pytest

from uqbench import store
from uqbench.store import PredictionError

KEYS = pd.DataFrame({"id": ["a", "b", "c"], "subset": ["0", "1", "0"], "target": ["y"] * 3, "y": ["1.5", "2", "-0.25"]})
MVE = pd.DataFrame({"mve_mean": ["1.25", "2.5", "0"], "mve_var": ["0.1", "0.2", "0.30000001"]})
DROPOUT = pd.DataFrame({"dropout_mean": ["1", "2", "3"], "dropout_var": ["0.5", "0.5", "0.5"]})


def filled(root, models=(("mve", MVE), ("dropout", DROPOUT))):
    """Write one repeat with the given models and list it in the manifest."""
    store.write_keys(root, "cluster", "example", 0, KEYS, {"format": store.FORMAT})
    for name, columns in models:
        store.write_model(root, "cluster", "example", 0, name, columns, {"model_sha256": name})
    store.write_manifest(root, "cluster", [("example", 0, name) for name, _ in models])
    return root


@pytest.mark.parametrize(
    ("column", "model"),
    [
        ("ensemble_3", "ensemble_3"),
        ("dropout_var", "dropout"),
        ("mve_mean", "mve"),
        ("evidential_alpha", "evidential"),
        ("evidential_v", "evidential"),
        ("quantile_0.3173_lower", "quantile_0.3173"),
        ("quantile_0.05_upper", "quantile_0.05"),
    ],
)
def test_model_of_column(column, model):
    assert store.model_of_column(column) == model


def test_the_wide_table_is_rebuilt_in_the_order_of_the_manifest(tmp_path):
    table = store.load_predictions(filled(tmp_path), "cluster", "example", 0)
    assert list(table) == [*KEYS, *MVE, *DROPOUT]
    assert table["mve_var"].tolist() == [0.1, 0.2, 0.30000001] and table["y"].tolist() == [1.5, 2.0, -0.25]
    manifest = pd.read_csv(tmp_path / store.manifest_path("cluster"))
    assert manifest["model"].tolist() == ["keys", "mve", "dropout"] and manifest["rows"].tolist() == [3, 3, 3]
    assert store.manifest_folds(tmp_path, "cluster") == [("example", 0)]


def test_a_written_file_is_never_overwritten(tmp_path):
    filled(tmp_path)
    path = tmp_path / store.model_file("cluster", "example", 0, "mve")
    before = path.read_bytes()
    store.write_model(tmp_path, "cluster", "example", 0, "mve", MVE, {"model_sha256": "mve"})  # the same again
    with pytest.raises(PredictionError, match="nothing is overwritten"):
        store.write_model(tmp_path, "cluster", "example", 0, "mve", DROPOUT.set_axis(list(MVE), axis=1), {"model_sha256": "mve"})
    with pytest.raises(PredictionError, match="nothing is overwritten"):
        store.write_model(tmp_path, "cluster", "example", 0, "mve", MVE, {"model_sha256": "another model"})
    with pytest.raises(PredictionError, match="nothing is overwritten"):
        store.write_keys(tmp_path, "cluster", "example", 0, KEYS.iloc[::-1], {"format": store.FORMAT})
    assert path.read_bytes() == before


def test_a_model_file_must_have_one_row_per_key(tmp_path):
    store.write_keys(tmp_path, "cluster", "example", 0, KEYS, {})
    with pytest.raises(PredictionError, match="rows"):
        store.write_model(tmp_path, "cluster", "example", 0, "mve", MVE.iloc[:2], {})


def test_an_altered_or_missing_file_is_refused(tmp_path):
    filled(tmp_path)
    path = tmp_path / store.model_file("cluster", "example", 0, "dropout")
    original = path.read_text()
    path.write_text(original.replace("0.5", "0.6"))
    with pytest.raises(PredictionError, match="differs from the manifest"):
        store.load_predictions(tmp_path, "cluster", "example", 0)
    path.unlink()
    with pytest.raises(PredictionError, match="uqbench results pull"):
        store.load_predictions(tmp_path, "cluster", "example", 0)
    with pytest.raises(PredictionError, match="uqbench results pull"):
        store.load_predictions(tmp_path, "cluster", "example", 1)  # a repeat the manifest does not list


def old_layout(root, scheme="cluster"):
    """Write a repeat the way the benchmark did before: one file for all its models."""
    table = pd.concat([KEYS, MVE, DROPOUT], axis=1)
    path = root / "predictions" / scheme / "example" / "repeat_0.csv"
    path.parent.mkdir(parents=True)
    path.write_text(table.to_csv(index=False, lineterminator="\n"))
    sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    record = {"dataset": "example", "repeat": 0, "format": 2, "dropout_samples": 10, "held_back_sha256": "h", "processed_sha256": "p",
              "models": {"mve": "m1", "dropout": "m2"}, "rows": 3, "sha256": sha256, "chemprop": "2.3.1", "torch": "2.10.0"}  # fmt: skip
    path.with_suffix(".json").write_text(json.dumps(record))
    manifest = root / store.manifest_path(scheme)
    manifest.parent.mkdir(parents=True)
    manifest.write_text(f"dataset,repeat,rows,sha256\nexample,0,3,{sha256}\n")
    return path


def test_migration_keeps_every_value_and_the_original_file(tmp_path):
    old = old_layout(tmp_path)
    content = old.read_bytes()
    assert store.migrate(tmp_path, "cluster") == 1
    rebuilt = pd.concat(
        [pd.read_csv(tmp_path / store.model_file("cluster", "example", 0, name), dtype=str) for name in ("keys", "mve", "dropout")],
        axis=1,
    )
    assert rebuilt.to_csv(index=False, lineterminator="\n").encode() == content
    kept = tmp_path / "predictions" / "_superseded" / "cluster" / "example" / "repeat_0.csv"
    assert kept.read_bytes() == content and not old.exists()
    record = json.loads((tmp_path / store.model_file("cluster", "example", 0, "dropout")).with_suffix(".json").read_text())
    assert record["model_sha256"] == "m2" and record["dropout_samples"] == 10 and record["chemprop"] == "2.3.1"
    assert "dropout_samples" not in json.loads((tmp_path / store.model_file("cluster", "example", 0, "mve")).with_suffix(".json").read_text())
    assert pd.read_csv(tmp_path / store.manifest_path("cluster"))["model"].tolist() == ["keys", "mve", "dropout"]
    assert store.load_predictions(tmp_path, "cluster", "example", 0)["dropout_mean"].tolist() == [1, 2, 3]
    assert store.migrate(tmp_path, "cluster") == 0  # nothing left to do


def test_migration_refuses_a_file_that_differs_from_the_old_manifest(tmp_path):
    old = old_layout(tmp_path)
    old.write_text(old.read_text().replace("2.5", "2.6"))
    with pytest.raises(PredictionError, match="differs from the manifest"):
        store.migrate(tmp_path, "cluster")
    assert old.exists() and not (tmp_path / store.repeat_dir("cluster", "example", 0)).exists()


def test_an_interrupted_migration_can_be_finished(tmp_path):
    old = old_layout(tmp_path)
    content = old.read_bytes()
    store.migrate(tmp_path, "cluster")
    old.write_bytes(content)  # as if the original had not been moved yet
    assert store.migrate(tmp_path, "cluster") == 1 and not old.exists()
    old.write_bytes(content.replace(b"2.5", b"2.6"))
    with pytest.raises(PredictionError, match="differs from the manifest"):
        store.migrate(tmp_path, "cluster")
    assert old.exists()


def test_the_migration_command(tmp_path, capsys):
    from uqbench.cli import main

    old_layout(tmp_path)
    main(["--root", str(tmp_path), "migrate-predictions"])
    assert "1 repeats divided" in capsys.readouterr().out
    assert store.manifest_folds(tmp_path, "cluster") == [("example", 0)]


def test_the_old_files_are_divided_where_the_manifest_is_already_the_new_one(tmp_path):
    """On a second machine, the repository brings the new manifest and the old files are still in place."""
    import shutil

    old = old_layout(tmp_path)
    content, record = old.read_bytes(), old.with_suffix(".json").read_bytes()
    store.migrate(tmp_path, "cluster")
    manifest = (tmp_path / store.manifest_path("cluster")).read_bytes()
    table = store.load_predictions(tmp_path, "cluster", "example", 0)
    shutil.rmtree(tmp_path / "predictions")
    old.parent.mkdir(parents=True)
    old.write_bytes(content.replace(b"2.5", b"2.6"))  # not the file that the manifest describes
    old.with_suffix(".json").write_bytes(record)
    with pytest.raises(PredictionError, match="differs from the manifest"):
        store.migrate(tmp_path, "cluster")
    assert not (tmp_path / store.repeat_dir("cluster", "example", 0)).exists()

    old.write_bytes(content)
    assert store.migrate(tmp_path, "cluster") == 1 and not old.exists()
    assert (tmp_path / store.manifest_path("cluster")).read_bytes() == manifest
    pd.testing.assert_frame_equal(store.load_predictions(tmp_path, "cluster", "example", 0), table)


VALIDATION_KEYS = pd.DataFrame({"id": ["d", "e"], "subset": ["2", "2"], "target": ["y"] * 2, "y": ["0.5", "7"]})
VALIDATION_MVE = pd.DataFrame({"mve_mean": ["0.5", "6"], "mve_var": ["1", "2"]})


def with_validation(root):
    """The repeat of :func:`filled`, and the predictions of another set of molecules in the part ``validation``."""
    filled(root)
    store.write_keys(root, "cluster", "example", 0, VALIDATION_KEYS, {"format": store.FORMAT}, part="validation")
    store.write_model(root, "cluster", "example", 0, "mve", VALIDATION_MVE, {"model_sha256": "mve"}, part="validation")
    store.write_manifest(root, "cluster", [("example", 0, "mve"), ("example", 0, "dropout"), ("example", 0, "validation/mve")])
    return root


def test_a_part_is_kept_in_its_own_folder_and_listed_under_its_own_names(tmp_path):
    with_validation(tmp_path)
    assert (tmp_path / "predictions" / "cluster" / "example" / "repeat_0" / "validation" / "mve.csv").exists()
    manifest = pd.read_csv(tmp_path / store.manifest_path("cluster"), dtype={"model": str})
    assert manifest["model"].tolist() == ["keys", "mve", "dropout", "validation/keys", "validation/mve"]
    assert manifest["rows"].tolist() == [3, 3, 3, 2, 2]


def test_the_predictions_of_a_part_are_read_apart_and_do_not_change_the_default_table(tmp_path):
    with_validation(tmp_path)
    default = store.load_predictions(tmp_path, "cluster", "example", 0)
    assert list(default) == [*KEYS, *MVE, *DROPOUT] and len(default) == 3  # as before the part was added
    part = store.load_predictions(tmp_path, "cluster", "example", 0, part="validation")
    assert list(part) == [*VALIDATION_KEYS, *VALIDATION_MVE] and part["id"].tolist() == ["d", "e"]
    assert store.manifest_folds(tmp_path, "cluster") == [("example", 0)]
    assert store.listed(tmp_path, "cluster") >= {("example", 0, "mve"), ("example", 0, "validation/mve")}


def test_a_part_without_files_in_the_manifest_is_an_error_and_an_altered_file_is_refused(tmp_path):
    filled(tmp_path)
    with pytest.raises(PredictionError, match="no predictions"):
        store.load_predictions(tmp_path, "cluster", "example", 0, part="validation")
    with_validation(tmp_path)
    path = tmp_path / store.model_file("cluster", "example", 0, "validation/mve")
    path.write_text(path.read_text().replace("0.5", "0.6"))
    with pytest.raises(PredictionError, match="differs from the manifest"):
        store.load_predictions(tmp_path, "cluster", "example", 0, part="validation")


def test_a_repeat_that_has_only_a_part_in_the_manifest_has_no_held_back_predictions(tmp_path):
    store.write_keys(tmp_path, "cluster", "example", 0, VALIDATION_KEYS, {}, "validation")
    store.write_model(tmp_path, "cluster", "example", 0, "mve", VALIDATION_MVE, {}, "validation")
    store.write_manifest(tmp_path, "cluster", [("example", 0, "validation/mve")])
    assert len(store.read_manifest(tmp_path, "cluster")) == 2
    assert store.manifest_folds(tmp_path, "cluster") == []
