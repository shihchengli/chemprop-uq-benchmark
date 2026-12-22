import pandas as pd
import pytest

from pathlib import Path

from uqbench.train import Job, chemprop_command, dataset_training, fold_frame, list_jobs, loss_settings, model_variants, subset_roles

TRAINING = {
    "methods": {
        "ensemble": {"task": "regression", "members": 2},
        "dropout": {"task": "regression", "options": {"dropout": 0.1}},
        "quantile": {"task": "regression-quantile", "options": {"loss-function": "quantile"}, "alphas": [0.3173, 0.1]},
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
        ("quantile_0.3173", {"loss-function": "quantile", "alpha": 0.3173}),
        ("quantile_0.1", {"loss-function": "quantile", "alpha": 0.1}),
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


def test_loss_settings_are_read_from_the_log():
    log = "Using class default: QuantileLoss(alpha=0.1)\n... QuantileLoss(task_weights=[[1.0]], alpha=0.3173)"
    assert loss_settings(log) == {"alpha": 0.3173}
    assert loss_settings("EvidentialLoss(task_weights=[[1.0]], v_kl=0.2, eps=1e-08)") == {"v-kl": 0.2}
    assert loss_settings("MSE(task_weights=[[1.0]])") == {}


def test_configured_quantile_and_evidential_models_name_their_loss():
    from pathlib import Path

    from uqbench.train import load_training

    variants = {name: options for name, _, options in model_variants(load_training(Path(__file__).parents[1]))}
    for name, options in variants.items():
        if "alpha" in options or "v-kl" in options:
            assert "loss-function" in options, name  # Chemprop ignores alpha and v-kl otherwise
    assert {"quantile_0.3173", "quantile_0.1", "quantile_0.05"} <= {name for name in variants if name.startswith("quantile")}


def test_quantile_levels_depend_on_the_size_of_the_dataset():
    from uqbench.train import usable_alphas

    spec = {"alphas": [0.99, 0.9, 0.5, 0.3173, 0.1, 0.05, 0.01], "always": [0.3173], "min_outside": 5}
    assert usable_alphas(spec, None) == spec["alphas"]
    # 168 data points: calibration sets of 16; min(alpha, 1 - alpha) x 17 >= 5 only near the middle.
    assert usable_alphas(spec, 168) == [0.5, 0.3173]
    # 1117: 111 molecules; 0.05 x 112 = 5.6 is kept, 0.01 x 112 = 1.12 is not.
    assert usable_alphas(spec, 1117) == [0.9, 0.5, 0.3173, 0.1, 0.05]
    assert usable_alphas(spec, 6830) == spec["alphas"]
    names = [name for name, _, _ in model_variants(TRAINING, 168)]
    assert names == ["ensemble_0", "ensemble_1", "dropout", "quantile_0.3173", "quantile_0.1"]  # no min_outside: all kept


def test_number_of_targets_is_read_from_the_log():
    from uqbench.train import n_targets_in_log

    assert n_targets_in_log("INFO - Train data: mean = [-2.869] | std = [2.02]") == 1
    assert n_targets_in_log("Train data: mean = [  2.122125   299.56565742] | std = [ 1.36 11.94]") == 2
    assert n_targets_in_log("nothing") is None


def test_a_dataset_can_change_the_options_of_all_its_models_or_of_one_method():
    training = TRAINING | {
        "chemprop_options": {"batch-size": 50},
        "datasets": {"x": {"chemprop_options": {"molecule-featurizers": "f"}, "methods": {"dropout": {"options": {"dropout": 0.3}}}}},
    }
    changed = dataset_training(training, "x")
    assert changed["chemprop_options"] == {"batch-size": 50, "molecule-featurizers": "f"}
    assert changed["methods"]["dropout"] == {"task": "regression", "options": {"dropout": 0.3}}
    assert changed["methods"]["ensemble"] == TRAINING["methods"]["ensemble"]
    assert training["methods"]["dropout"]["options"] == {"dropout": 0.1}  # the configuration itself is not changed
    other = dataset_training(training, "y")
    assert other["chemprop_options"] == {"batch-size": 50} and other["methods"] == TRAINING["methods"]


def test_the_antibiotic_dataset_is_trained_with_the_rdkit_features_and_the_study_evidential_regularization():
    root = Path(__file__).resolve().parent.parent
    jobs = {job.model: dict(job.options) for job in list_jobs(root, ["stokes"], [0], "random")}
    assert set(jobs) == {f"ensemble_{member}" for member in range(5)} | {"dropout", "mve", "evidential"} | {
        f"quantile_{alpha}" for alpha in (0.8, 0.6, 0.4, 0.3173, 0.2)  # the levels a calibration set of 34 molecules supports
    }
    assert all(options["molecule-featurizers"] == "v1_rdkit_2d_normalized" for options in jobs.values())
    assert jobs["evidential"]["v-kl"] == "0.1" and jobs["evidential"]["loss-function"] == "evidential-v1"
    other = {job.model: dict(job.options) for job in list_jobs(root, ["delaney"], [0], "random")}
    assert "molecule-featurizers" not in other["mve"] and other["evidential"]["v-kl"] == "0.2"  # the other datasets are as before


def test_a_dataset_cannot_set_its_epochs_apart_from_the_top_level_setting():
    training = {"epochs": 100, "methods": {"mve": {"task": "regression-mve"}}, "datasets": {"d": {"chemprop_options": {"epochs": 30}}}}
    with pytest.raises(ValueError, match="epochs"):
        dataset_training(training, "d")
