import pandas as pd
import pytest

from uqbench.train import Job, chemprop_command, fold_frame, model_variants, subset_roles

TRAINING = {
    "methods": {
        "ensemble": {"task": "regression", "members": 2},
        "dropout": {"task": "regression", "options": {"dropout": 0.1}},
        "quantile": {"task": "regression-quantile", "alphas": [0.3173, 0.1]},
    }
}


def test_roles_in_each_repeat():
    assert subset_roles(0, 10) == {0: "held_back", 1: "held_back", 2: "val"} | dict.fromkeys(range(3, 10), "train")
    last = subset_roles(4, 10)
    assert [subset for subset, role in last.items() if role == "held_back"] == [8, 9]
    assert last[0] == "val"
    with pytest.raises(ValueError):
        subset_roles(5, 10)


def test_every_subset_is_held_back_exactly_once():
    held = [subset for repeat in range(5) for subset, role in subset_roles(repeat, 10).items() if role == "held_back"]
    assert sorted(held) == list(range(10))
    for repeat in range(5):
        roles = list(subset_roles(repeat, 10).values())
        assert (roles.count("train"), roles.count("val"), roles.count("held_back")) == (7, 1, 2)


def test_fold_leaves_out_the_held_back_molecules():
    molecules = pd.DataFrame({"id": list("abcdefghij"), "smiles": ["C"] * 10, "y": range(10)})
    split = pd.DataFrame({"id": list("jihgfedcba"), "subset": range(10)})  # a is in subset 9
    fold = fold_frame(molecules, split, 0, 10)
    assert set(molecules["id"]) - set(fold["id"]) == {"j", "i"}  # subsets 0 and 1
    assert fold.loc[fold["split"] == "val", "id"].tolist() == ["h"]  # subset 2
    assert (fold["split"] == "train").sum() == 7


def test_model_variants():
    assert [(name, options) for name, _, options in model_variants(TRAINING)] == [
        ("ensemble_0", {}),
        ("ensemble_1", {}),
        ("dropout", {"dropout": 0.1}),
        ("quantile_0.3173", {"alpha": 0.3173}),
        ("quantile_0.1", {"alpha": 0.1}),
    ]


def test_seed_depends_only_on_the_job_name():
    first = Job("delaney", 0, "ensemble_0", "regression", ())
    assert first.seed == Job("delaney", 0, "ensemble_0", "regression", (("epochs", "5"),)).seed
    others = {Job("delaney", 0, f"ensemble_{member}", "regression", ()).seed for member in range(5)}
    assert len(others) == 5
    assert first.seed != Job("delaney", 1, "ensemble_0", "regression", ()).seed


def test_command(tmp_path):
    job = Job("qm9", 1, "quantile_0.1", "regression-quantile", (("epochs", "100"), ("alpha", "0.1")))
    command = chemprop_command(job, tmp_path / "fold.csv", ["mu", "alpha"], tmp_path / "out")
    text = " ".join(command[1:])
    assert text.startswith(f"train --data-path {tmp_path}/fold.csv --smiles-columns smiles --target-columns mu alpha ")
    assert "--splits-column split --task-type regression-quantile" in text
    assert text.endswith("--epochs 100 --alpha 0.1")
    assert f"--pytorch-seed {job.seed}" in text
    assert "--descriptors-columns" not in text

    with_species = " ".join(
        chemprop_command(job, tmp_path / "fold.csv", ["y"], tmp_path / "out", ["species_rat", "species_human"])
    )
    assert "--descriptors-columns species_rat species_human --no-descriptor-scaling" in with_species
