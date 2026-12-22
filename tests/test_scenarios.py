import pandas as pd
import pytest

from uqbench.scenarios import assign_roles


def frame(n_in: int, n_out: int) -> pd.DataFrame:
    n = n_in + n_out
    return pd.DataFrame({"id": [f"m{i:05d}" for i in range(n)], "eligible": [True] * n_in + [False] * n_out})


SHIFT = {"train_val": 100, "val_fraction": 0.2, "cal": "eighth", "cal_pool": "eligible", "test_size": None, "seed": 3}


def roles(table: pd.DataFrame, spec: dict) -> pd.Series:
    return assign_roles(table, spec).set_axis(table["id"])


def test_shift_roles_hold_out_a_calibration_set_of_an_eighth_of_training_and_validation():
    table = frame(300, 40)
    counts = roles(table, SHIFT).value_counts()
    assert counts["train"] == 80 and counts["val"] == 20
    assert counts["cal"] == 12  # 100 // 8
    assert counts["test"] == 300 - 100 - 12 + 40


def test_out_of_domain_molecules_are_all_test_and_never_calibration_or_training():
    table = frame(300, 40)
    out = roles(table, SHIFT)[~table["eligible"].to_numpy()]
    assert (out.to_numpy() == "test").all()


def test_roles_are_deterministic_and_depend_on_the_seed():
    table = frame(300, 40)
    assert roles(table, SHIFT).equals(roles(table, SHIFT))
    assert not roles(table, SHIFT).equals(roles(table, SHIFT | {"seed": 4}))


def test_roles_do_not_depend_on_the_order_of_the_rows():
    table = frame(300, 40)
    shuffled = table.sample(frac=1, random_state=0)
    assert roles(table, SHIFT).sort_index().equals(roles(shuffled, SHIFT).sort_index())


def test_all_rows_pool_splits_every_molecule_into_four_roles():
    table = frame(200, 0)
    spec = {"train_val": 0.8, "val_fraction": 0.125, "cal": "eighth", "cal_pool": "eligible", "test_size": None, "seed": 1}
    counts = roles(table, spec).value_counts()
    assert counts.to_dict() == {"train": 140, "val": 20, "cal": 20, "test": 20}


def test_group_one_trains_on_the_pool_and_calibrates_and_tests_on_the_other_file():
    table = frame(80, 300)
    spec = {"train_val": 1.0, "val_fraction": 0.2, "cal": "eighth", "cal_pool": "ineligible", "test_size": 100, "seed": 2}
    result = roles(table, spec)
    assert result.value_counts().to_dict() == {"train": 64, "val": 16, "cal": 10, "test": 100, "": 190}
    assert (result[table["eligible"].to_numpy()].isin(["train", "val"])).all()
    assert (result[~table["eligible"].to_numpy()].isin(["cal", "test", ""])).all()


def test_calibration_and_test_sets_as_large_as_the_validation_set_give_four_equal_parts_after_training():
    table = frame(80, 300)
    spec = {"train_val": 1.0, "val_fraction": 0.2, "cal": "val", "cal_pool": "ineligible", "test_size": "cal", "seed": 2}
    result = roles(table, spec)
    assert result.value_counts().to_dict() == {"train": 64, "val": 16, "cal": 16, "test": 16, "": 268}  # 4:1:1:1


def test_a_larger_calibration_set_keeps_the_training_molecules_and_contains_the_smaller_one():
    table = frame(80, 300)
    base = {"train_val": 1.0, "val_fraction": 0.2, "cal_pool": "ineligible", "test_size": "cal", "seed": 2}
    eighth, val = roles(table, base | {"cal": "eighth"}), roles(table, base | {"cal": "val"})
    for role in ("train", "val"):
        assert set(eighth.index[eighth == role]) == set(val.index[val == role])
    assert set(eighth.index[eighth == "cal"]) < set(val.index[val == "cal"])


def test_a_smaller_test_set_is_a_subset_of_a_larger_one_and_the_training_molecules_do_not_change():
    """Changing the size of the test set changes neither the models' molecules nor the calibration set nor the part of the test set that is kept."""
    table = frame(80, 300)
    base = {"train_val": 1.0, "val_fraction": 0.2, "cal": "eighth", "cal_pool": "ineligible", "seed": 2}
    large, small = roles(table, base | {"test_size": 100}), roles(table, base | {"test_size": "cal"})
    for role in ("train", "val", "cal"):
        assert set(large.index[large == role]) == set(small.index[small == role])
    assert set(small.index[small == "test"]) < set(large.index[large == "test"])


def test_too_few_molecules_for_the_requested_pool_is_an_error():
    with pytest.raises(ValueError, match="pool"):
        assign_roles(frame(50, 0), SHIFT)


def test_no_molecule_has_two_roles():
    table = frame(300, 40)
    assert len(roles(table, SHIFT)) == len(table) and table["id"].is_unique


from uqbench.scenarios import held_back_table, scenario_table  # noqa: E402

ROLES = {"train_val": 4, "val_fraction": 0.25, "cal": "eighth", "cal_pool": "eligible", "test_size": None, "seed": 5}
LARGE = "CCCCCCC"  # seven heavy atoms


def qm9_like(smiles: list[str], h298: list[float]) -> pd.DataFrame:
    return pd.DataFrame({"id": [f"m{i}" for i in range(len(smiles))], "smiles": smiles, "h298": h298})


def shift(domain: dict, **roles) -> dict:
    return {"kind": "shift", "target": "h298", "domain": domain, "roles": ROLES | roles}


def test_the_heavy_atom_domain_is_the_molecules_with_seven_or_more_heavy_atoms():
    base = qm9_like(["C", "CC", LARGE, "CCCCCCCN"], [-40.0, -79.0, -270.0, -300.0])
    table = scenario_table(base, shift({"heavy_atoms": {"min": 7}}, train_val=2))
    assert table["in_domain"].tolist() == [False, False, True, True]
    assert table["heavy_atoms"].tolist() == [1, 2, 7, 8]


def test_the_value_domain_is_the_molecules_with_h298_below_the_threshold():
    base = qm9_like(["C", "CC", "CCC", "CCCC"], [-40.0, -351.0, -349.0, -360.0])
    table = scenario_table(base, shift({"h298": {"max": -350.0}}, train_val=2))
    assert table["in_domain"].tolist() == [False, True, False, True]


def test_the_nitrogen_free_domain_excludes_molecules_with_a_nitrogen_atom():
    base = qm9_like(["C", "CN", "CCO", "c1ccncc1"], [-40.0, -95.0, -154.0, -248.0])
    table = scenario_table(base, shift({"has_nitrogen": False}, train_val=2))
    assert table["in_domain"].tolist() == [True, False, True, False]
    assert table["has_nitrogen"].tolist() == [False, True, False, True]


def test_out_of_domain_molecules_are_only_ever_held_back_for_testing():
    base = qm9_like(["CCCCCCC"] * 40 + ["C"] * 10, [-270.0] * 40 + [-40.0] * 10)
    table = scenario_table(base, shift({"heavy_atoms": {"min": 7}}, train_val=16, val_fraction=0.25))
    assert set(table.loc[~table["in_domain"], "role"]) == {"test"}
    assert (table["role"] == "cal").sum() == 2 and (table["role"] == "train").sum() == 12


def noise_spec(high: float, low: float) -> dict:
    rule = {"target": "h298", "high_if": "has_nitrogen", "high": high, "low": low, "seed": 7}
    return {"kind": "noise_all", "target": "h298_noisy", "noise": rule, "roles": ROLES | {"train_val": 0.8}}


def test_noise_on_all_molecules_changes_every_label_and_keeps_the_clean_one():
    base = qm9_like(["CN", "CC"] * 200, [-95.0, -79.0] * 200)
    table = scenario_table(base, noise_spec(5.0, 5.0))
    assert (table["y_clean"] == base["h298"]).all()
    assert (table["h298_noisy"] != table["y_clean"]).all()
    assert (table["h298_noisy"] - table["y_clean"]).std() == pytest.approx(5.0, rel=0.1)


def test_noise_on_nitrogen_only_leaves_the_other_labels_clean():
    base = qm9_like(["CN", "CC"] * 200, [-95.0, -79.0] * 200)
    table = scenario_table(base, noise_spec(5.0, 0.0))
    assert (table.loc[~table["has_nitrogen"], "h298_noisy"] == table.loc[~table["has_nitrogen"], "y_clean"]).all()
    assert (table.loc[table["has_nitrogen"], "h298_noisy"] != table.loc[table["has_nitrogen"], "y_clean"]).all()


def test_the_noise_does_not_depend_on_the_order_of_the_rows():
    base = qm9_like(["CN", "CC"] * 50, [-95.0, -79.0] * 50)
    a = scenario_table(base, noise_spec(5.0, 5.0)).set_index("id")["h298_noisy"]
    b = scenario_table(base.sample(frac=1, random_state=1), noise_spec(5.0, 5.0)).set_index("id")["h298_noisy"]
    assert a.sort_index().equals(b.sort_index())


def pool_like() -> tuple[pd.DataFrame, dict]:
    n = 40
    base = pd.DataFrame(
        {
            "id": [f"m{i:03d}" for i in range(2 * n)],
            "smiles": ["CN", "CC"] * n,
            "h298": [10.0, -3.0] * n,
            "heid_subset": ["train"] * n + ["test"] * n,
            "h298_noise_nitrogen": [11.0, -2.0] * n,
        }
    )
    roles = {"train_val": 1.0, "val_fraction": 0.2, "cal": "eighth", "cal_pool": "ineligible", "test_size": 20, "seed": 9}
    return base, {"kind": "noise_pool", "target": "h298_noise_nitrogen", "clean": "h298", "high_noise": "has_nitrogen", "roles": roles}


def test_group_one_calibrates_on_noisy_labels_and_tests_on_clean_ones():
    base, spec = pool_like()
    table = scenario_table(base, spec)
    held = held_back_table(table, spec)
    cal, test = held[held["subset"] == 0], held[held["subset"] == 1]
    assert (cal["h298_noise_nitrogen"] != cal["y_clean"]).all() and len(cal) == 5
    assert (test["h298_noise_nitrogen"] == test["y_clean"]).all() and len(test) == 20


def test_the_training_file_keeps_the_noisy_labels_and_no_held_back_molecule():
    base, spec = pool_like()
    table = scenario_table(base, spec)
    train = table[table["role"].isin(["train", "val"])]
    assert train["id"].isin(base.loc[base["heid_subset"] == "train", "id"]).all()
    assert (train["h298_noise_nitrogen"] == base.set_index("id").loc[train["id"], "h298_noise_nitrogen"].to_numpy()).all()


def test_noise_by_sign_marks_the_molecules_with_a_positive_clean_enthalpy():
    base, spec = pool_like()
    table = scenario_table(base, spec | {"high_noise": "positive"})
    assert (table["high_noise"] == (table["y_clean"] > 0)).all()


def test_held_back_molecules_have_the_group_columns_of_the_analysis():
    base, spec = pool_like()
    held = held_back_table(scenario_table(base, spec), spec)
    assert {"id", "subset", "y_clean", "has_nitrogen", "heavy_atoms", "high_noise", "in_domain"} <= set(held)
    assert set(held["subset"]) == {0, 1}


def test_validation_molecules_of_a_pool_scenario_have_the_group_columns_and_the_training_molecules_do_not_need_them():
    from uqbench.scenarios import validation_table

    base, spec = pool_like()
    for high_noise in ("has_nitrogen", "positive"):
        table = scenario_table(base, spec | {"high_noise": high_noise})
        validation = validation_table(table)
        assert len(validation) > 0 and set(validation["subset"]) == {2}
        assert validation[["heavy_atoms", "has_nitrogen", "high_noise"]].notna().all().all()
        assert table.loc[table["role"] == "train", ["heavy_atoms", "has_nitrogen"]].isna().all().all()  # the pool is not analysed


# ---- a scenario in a small repository -------------------------------------------------------------------------

import shutil  # noqa: E402
from pathlib import Path  # noqa: E402

import yaml  # noqa: E402

from uqbench.clean import clean_all  # noqa: E402
from uqbench.train import FoldError, job_plan, list_jobs, write_fold  # noqa: E402

REPOSITORY = Path(__file__).resolve().parent.parent
SCENARIO = {
    "base": "qm9",
    "kind": "shift",
    "target": "h298",
    "domain": {"heavy_atoms": {"min": 7}},
    "methods": ["mve", "quantile"],
    "roles": {"train_val": 24, "val_fraction": 0.25, "cal": "eighth", "cal_pool": "eligible", "test_size": None, "seed": 5},
}


@pytest.fixture
def scenario_root(tmp_path):
    (tmp_path / "config").mkdir()
    (tmp_path / "data").mkdir()
    smiles = ["C" * k for k in range(1, 31)] + ["C" * k + "N" for k in range(1, 31)]
    raw = "smiles,h298\n" + "".join(f"{text},{-10.0 * len(text)}\n" for text in smiles)
    (tmp_path / "data" / "qm9.csv").write_text(raw)
    import hashlib

    source = {"path": "data/qm9.csv", "sha256": hashlib.sha256(raw.encode()).hexdigest()}
    config = {"sources": {"qm9": source}, "datasets": {"qm9": {"source": "qm9", "smiles": "smiles", "targets": {"h298": "h298"}}}}
    (tmp_path / "config" / "datasets.yaml").write_text(yaml.safe_dump(config))
    for name in ("training.yaml", "splits.yaml"):
        shutil.copy(REPOSITORY / "config" / name, tmp_path / "config" / name)
    scenarios = {
        "training": yaml.safe_load((REPOSITORY / "config" / "scenarios.yaml").read_text())["training"],
        "scenarios": {"small_shift": SCENARIO},
    }
    (tmp_path / "config" / "scenarios.yaml").write_text(yaml.safe_dump(scenarios))
    assert clean_all(tmp_path)
    return tmp_path


def test_a_scenario_trains_the_models_it_names_with_its_own_settings(scenario_root):
    jobs = list_jobs(scenario_root, scheme="controlled")
    assert [(job.dataset, job.repeat, job.model) for job in jobs] == [
        ("small_shift", 0, "mve"),
        ("small_shift", 0, "quantile_0.3173"),
    ]
    options = dict(jobs[0].options)
    assert options["epochs"] == "50"
    assert {key: options[key] for key in ("message-hidden-dim", "depth", "ffn-hidden-dim", "ffn-num-layers", "batch-size")} == {
        "message-hidden-dim": "1000", "depth": "4", "ffn-hidden-dim": "1000", "ffn-num-layers": "1", "batch-size": "50",
    }  # fmt: skip
    assert dict(jobs[1].options)["alpha"] == "0.3173" and dict(jobs[1].options)["loss-function"] == "quantile"


def test_the_fold_file_has_only_training_and_validation_molecules(scenario_root):
    path = write_fold(scenario_root, "small_shift", 0, "controlled")
    fold = pd.read_csv(path)
    held_back = pd.read_csv(path.with_name("held_back.csv"))["id"]
    assert list(fold.columns) == ["id", "smiles", "h298", "split"]
    assert fold["split"].value_counts().to_dict() == {"train": 18, "val": 6}
    assert not set(fold["id"]) & set(held_back)
    assert len(held_back) == 3 + (49 - 24 - 3 + 11)  # calibration, test in the domain, test outside it


def test_calibration_and_test_molecules_never_reach_the_training_command(scenario_root):
    job = list_jobs(scenario_root, scheme="controlled")[0]
    write_fold(scenario_root, "small_shift", 0, "controlled")
    plan = job_plan(scenario_root, job)
    assert plan["targets"] == ["h298"] and plan["descriptors"] == []
    assert plan["command"][plan["command"].index("--data-path") + 1].endswith("runs/controlled/small_shift/repeat_0/fold.csv")
    assert plan["command"][plan["command"].index("--ffn-num-layers") + 1] == "1"


def test_a_fold_that_exists_is_compared_and_never_replaced(scenario_root):
    path = write_fold(scenario_root, "small_shift", 0, "controlled")
    assert write_fold(scenario_root, "small_shift", 0, "controlled") == path
    path.write_text(path.read_text().replace("train", "val", 1))
    with pytest.raises(FoldError):
        write_fold(scenario_root, "small_shift", 0, "controlled")


def test_a_scenario_has_only_repeat_zero(scenario_root):
    assert list_jobs(scenario_root, repeats=[1], scheme="controlled") == []


def test_an_unknown_scenario_is_refused(scenario_root):
    with pytest.raises(ValueError, match="not_a_scenario"):
        list_jobs(scenario_root, ["not_a_scenario"], scheme="controlled")


def test_the_scenario_names_of_the_repository_are_valid_and_use_known_methods():
    from uqbench.scenarios import load_scenarios
    from uqbench.train import load_training

    methods = set(load_training(REPOSITORY)["methods"])
    scenarios = load_scenarios(REPOSITORY)["scenarios"]
    assert len(scenarios) == 7
    for spec in scenarios.values():
        assert set(spec["methods"]) <= methods


def test_the_held_back_molecules_of_a_scenario_are_those_of_its_fold_directory(scenario_root):
    from uqbench.predict import held_back_frame

    path = write_fold(scenario_root, "small_shift", 0, "controlled")
    frame = held_back_frame(scenario_root, "small_shift", 0, "controlled")
    assert set(frame["id"]) == set(pd.read_csv(path.with_name("held_back.csv"))["id"])
    assert set(frame["subset"]) == {0, 1} and (frame["subset"] == 0).sum() == 3


def test_the_keys_of_a_scenario_carry_the_group_columns(scenario_root):
    from uqbench.predict import held_back_frame, keys_table
    from uqbench.scenarios import GROUP_COLUMNS

    write_fold(scenario_root, "small_shift", 0, "controlled")
    frame = held_back_frame(scenario_root, "small_shift", 0, "controlled")
    keys = keys_table(frame, ["h298"], GROUP_COLUMNS)
    assert list(keys.columns[:5]) == ["id", "subset", "target", "y", "y_clean"]
    assert {"in_domain", "heavy_atoms", "has_nitrogen"} <= set(keys.columns)
    assert list(keys_table(frame, ["h298"]).columns) == ["id", "subset", "target", "y"]  # the benchmark's keys are unchanged


def test_the_plan_of_a_scenario_model_records_the_checksum_of_its_data(scenario_root):
    import json

    from uqbench.predict import model_plan
    from uqbench.scenarios import scenario_sha256

    job = list_jobs(scenario_root, scheme="controlled")[0]
    write_fold(scenario_root, "small_shift", 0, "controlled")
    (scenario_root / job.path).mkdir(parents=True)
    (scenario_root / job.path / "job.json").write_text(json.dumps({"model_sha256": "abc"}))
    plan = model_plan(scenario_root, job)
    assert plan["processed_sha256"] == scenario_sha256(scenario_root, "small_shift")
    assert plan["dataset"] == "small_shift" and plan["model_sha256"] == "abc"


def test_the_validation_molecules_of_a_scenario_are_those_of_its_fold_file_with_subset_two(scenario_root):
    from uqbench.predict import held_back_frame, prediction_frame

    path = write_fold(scenario_root, "small_shift", 0, "controlled")
    fold = pd.read_csv(path)
    frame = prediction_frame(scenario_root, "small_shift", 0, "controlled", part="validation")
    assert set(frame["id"]) == set(fold.loc[fold["split"] == "val", "id"]) and len(frame) > 0
    assert set(frame["subset"]) == {2}
    assert not set(frame["id"]) & set(held_back_frame(scenario_root, "small_shift", 0, "controlled")["id"])
    # the label of a validation molecule is the one the model was validated with
    labels = fold.set_index("id")["h298"]
    assert frame["h298"].tolist() == labels.loc[frame["id"]].tolist()
