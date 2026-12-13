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


def test_finished_jobs_are_done_until_their_plan_changes(root, monkeypatch):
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

    (root / "config" / "training.yaml").write_text(
        yaml.safe_dump({"repeats": 1, "epochs": 4, "methods": {"mve": {"task": "regression-mve"}}})
    )
    (changed,) = train.list_jobs(root)
    assert train.job_state(root, changed) == "stale"
    monkeypatch.setattr(train, "run_job", lambda *args: pytest.fail("nothing may be trained while jobs are stale"))
    assert not train.train_all(root)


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
