"""The controlled experiments: models trained and calibrated under a designed change of the data.

Each scenario trains a few models (see ``config/scenarios.yaml``) on molecules
of one cleaned dataset, with a calibration set that is disjoint from the
training and validation molecules, and tests them on molecules that may come
from another distribution than the training ones: noise added to the labels of
some molecules, or molecules outside the domain the models were trained on
(Sec. "Systematic noise", "Domain shift" and "Aleatoric and epistemic
uncertainty" of the manuscript).

A scenario is stored like a dataset of the benchmark, in the scheme
``controlled`` (the scenario's name takes the place of the dataset's), as repeat
0: ``runs/controlled/<scenario>/repeat_0/`` holds its fold file (training and
validation molecules, the only ones Chemprop reads) and the list of the
molecules held back, and ``predictions/controlled/<scenario>/repeat_0/`` holds
the predictions of the held-back molecules. The roles of the molecules are not
files of their own: they follow from the cleaned data and the scenario's
configuration and seed (:func:`assign_roles`), and are recomputed and compared
when needed. In the predictions, ``subset`` is 0 for a calibration and 1 for a
test molecule.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from rdkit import Chem

from .clean import noisy_target, verify_processed

SCHEME = "controlled"
SCENARIOS_CONFIG = Path("config") / "scenarios.yaml"
# Columns of the held-back molecules that the analysis groups by; they are written next to the predictions.
GROUP_COLUMNS = ("y_clean", "in_domain", "heavy_atoms", "has_nitrogen", "high_noise")
CALIBRATION, TEST, VALIDATION = 0, 1, 2  # the ``subset`` of a molecule in the predictions (a validation molecule is in the part ``validation``)


def assign_roles(frame: pd.DataFrame, spec: dict) -> pd.Series:
    """Return the role of every row: ``train``, ``val``, ``cal``, ``test`` or ``""`` (not used).

    ``frame`` has ``id`` and ``eligible`` (whether the molecule may be used for
    training: it is in the domain of the models, or in the training file).
    Training and validation molecules are ``train_val`` eligible ones (a
    number, or a fraction of the eligible ones), of which ``val_fraction`` are
    for validation. The calibration set has an eighth of the training and
    validation molecules, as in the benchmark (10% of the data points, with 70%
    for training and 10% for validation; ``eighth``), as many as the validation
    set (``val``) or a given number, and comes from ``cal_pool``: the
    eligible molecules that are left (``eligible``) or the ineligible ones
    (``ineligible``). The test set is every molecule that is left, ineligible
    ones included when the calibration set is drawn from the eligible ones, or
    ``test_size`` of them at random (``cal``: as many as the calibration set; the first ones of a random order
    that depends on the size of the calibration set too, so that a smaller test set is a subset of a larger one
    only for the same calibration set). The draws depend on the ids and the
    ``seed``, not on the order of the rows.
    """
    ids = frame["id"].to_numpy()
    eligible = frame["eligible"].to_numpy(dtype=bool)
    order = np.argsort(ids, kind="stable")
    rng = np.random.default_rng(spec["seed"])
    inside = rng.permutation(order[eligible[order]])
    outside = rng.permutation(order[~eligible[order]])
    wanted = spec["train_val"]
    n_train_val = round(wanted * len(inside)) if isinstance(wanted, float) else wanted
    if n_train_val > len(inside):
        raise ValueError(f"the pool has {len(inside)} molecules, fewer than the {n_train_val} to train and validate on")
    n_val = round(n_train_val * spec["val_fraction"])
    n_cal = {"eighth": n_train_val // 8, "val": n_val}.get(spec["cal"], spec["cal"])
    roles = np.full(len(frame), "", dtype=object)
    roles[inside[:n_val]] = "val"
    roles[inside[n_val:n_train_val]] = "train"
    left = inside[n_train_val:]
    if spec["cal_pool"] == "eligible":
        calibration, testing = left[:n_cal], np.concatenate([left[n_cal:], outside])
    elif spec["cal_pool"] == "ineligible":
        calibration, testing = outside[:n_cal], np.concatenate([left, outside[n_cal:]])
    else:
        raise ValueError(f"unknown cal_pool '{spec['cal_pool']}'")
    if len(calibration) < n_cal:
        raise ValueError(f"only {len(calibration)} molecules are left for a calibration set of {n_cal}")
    if spec.get("test_size"):
        n_test = n_cal if spec["test_size"] == "cal" else spec["test_size"]
        testing = rng.permutation(testing)[:n_test]
    roles[calibration] = "cal"
    roles[testing] = "test"
    return pd.Series(roles, index=frame.index)


def molecule_flags(smiles: pd.Series) -> pd.DataFrame:
    """Return ``heavy_atoms`` and ``has_nitrogen`` of every molecule (one parse each)."""
    molecules = [Chem.MolFromSmiles(text) for text in smiles]
    return pd.DataFrame(
        {
            "heavy_atoms": pd.array([mol.GetNumHeavyAtoms() for mol in molecules], dtype="Int64"),
            "has_nitrogen": pd.array([any(atom.GetAtomicNum() == 7 for atom in mol.GetAtoms()) for mol in molecules], dtype="boolean"),
        },
        index=smiles.index,
    )


def in_domain(table: pd.DataFrame, domain: dict) -> pd.Series:
    """Return whether each molecule satisfies every rule of a domain.

    A rule is ``{min: x}`` (the column is at least x), ``{max: x}`` (the column
    is below x) or a bare value (the column equals it).
    """
    inside = pd.Series(True, index=table.index)
    for column, rule in domain.items():
        if isinstance(rule, dict):
            if "min" in rule:
                inside &= table[column] >= rule["min"]
            if "max" in rule:
                inside &= table[column] < rule["max"]
        else:
            inside &= table[column] == rule
    return inside.astype(bool)


def scenario_table(base: pd.DataFrame, spec: dict) -> pd.DataFrame:
    """Return every molecule of a scenario with its role, labels and the columns the analysis groups by.

    ``base`` is the cleaned dataset of the scenario. The columns are ``id``,
    ``smiles``, the training label under the name ``spec['target']``,
    ``y_clean`` (the label without noise), ``role`` (see :func:`assign_roles`),
    ``in_domain``, ``heavy_atoms`` and ``has_nitrogen`` (missing for the training
    molecules of a very large pool, which are not analysed), and, for
    ``noise_pool``, ``high_noise`` (whether the molecule is in the group with
    the larger noise). The rows are in the order of ``base``.

    Kinds of scenario:

    ``shift``
        Training and validation molecules come from the ``domain`` (a clean
        label); the molecules outside it are only tested.
    ``noise_all``
        Gaussian noise (``noise``, see :func:`uqbench.clean.noisy_target`) is
        added to the labels of the molecules, in every role.
    ``noise_pool``
        The training pool is the part of the cleaned dataset called ``train``
        in ``heid_subset``; calibration and test molecules come from the other
        part. The noisy label ``target`` is used for training and calibration,
        the clean label ``clean`` for testing.
    """
    table = base[["id", "smiles"]].copy()
    kind, target = spec["kind"], spec["target"]
    if kind == "shift":
        table[target] = base[target]
        table["y_clean"] = base[target]
        table = table.join(molecule_flags(table["smiles"]))
        table["in_domain"] = in_domain(base.join(table[["heavy_atoms", "has_nitrogen"]]), spec["domain"])
        eligible = table["in_domain"]
    elif kind == "noise_all":
        rule = spec["noise"]
        ordered = base.sort_values("id")
        table[target] = noisy_target(ordered, rule).reindex(base.index)
        table["y_clean"] = base[rule["target"]]
        table = table.join(molecule_flags(table["smiles"]))
        table["in_domain"] = True
        eligible = table["in_domain"]
    elif kind == "noise_pool":
        table[target] = base[target]
        table["y_clean"] = base[spec["clean"]]
        eligible = table["in_domain"] = base["heid_subset"] == "train"
    else:
        raise ValueError(f"unknown kind of scenario '{kind}'")
    table["role"] = assign_roles(table.assign(eligible=eligible), spec["roles"])
    if kind == "noise_pool":
        analysed = table["role"].isin(["cal", "test", "val"])
        flags = molecule_flags(table.loc[analysed, "smiles"]).reindex(table.index)
        table["heavy_atoms"], table["has_nitrogen"] = flags["heavy_atoms"], flags["has_nitrogen"]
        table["high_noise"] = table["has_nitrogen"] if spec["high_noise"] == "has_nitrogen" else (table["y_clean"] > 0).astype("boolean")
    return table


def held_back_table(table: pd.DataFrame, spec: dict) -> pd.DataFrame:
    """Return the calibration and test molecules, with ``subset`` (0: calibration, 1: test) and their evaluation label.

    The label under the name of the target is the one the predictions are
    compared with. In ``noise_pool`` it is the noisy label for the calibration
    molecules and the clean one for the test molecules; in the other kinds, the
    label of the table.
    """
    held = table[table["role"].isin(["cal", "test"])].reset_index(drop=True)
    held.insert(2, "subset", np.where(held["role"] == "cal", CALIBRATION, TEST))
    if spec["kind"] == "noise_pool":
        test = held["subset"] == TEST
        held.loc[test, spec["target"]] = held.loc[test, "y_clean"]
    return held


def validation_table(table: pd.DataFrame) -> pd.DataFrame:
    """Return the validation molecules, with ``subset`` 2 and the label they were validated with (the training label)."""
    validation = table[table["role"] == "val"].reset_index(drop=True)
    validation.insert(2, "subset", VALIDATION)
    return validation


def validation_frame(root: Path, name: str) -> pd.DataFrame:
    """Return the validation molecules of a scenario, with ``subset`` and the group columns."""
    return validation_table(scenario_data(root, name)[0])


def load_scenarios(root: Path) -> dict:
    """Read ``config/scenarios.yaml`` under the repository root."""
    with open(root / SCENARIOS_CONFIG) as file:
        return yaml.safe_load(file)


def scenario_spec(root: Path, name: str) -> dict:
    """Return the configuration of a scenario."""
    scenarios = load_scenarios(root)["scenarios"]
    if name not in scenarios:
        raise ValueError(f"unknown scenario '{name}'; the scenarios are: {', '.join(scenarios)}")
    return scenarios[name]


def scenario_data(root: Path, name: str) -> tuple[pd.DataFrame, dict]:
    """Return the table of a scenario (:func:`scenario_table`) and its configuration."""
    spec = scenario_spec(root, name)
    return scenario_table(pd.read_csv(verify_processed(root, spec["base"])), spec), spec


def scenario_sha256(root: Path, name: str) -> str:
    """A checksum of what defines the molecules and labels of a scenario: its cleaned dataset and its configuration."""
    spec = scenario_spec(root, name)
    digest = hashlib.sha256(Path(verify_processed(root, spec["base"])).read_bytes())
    digest.update(json.dumps(spec, sort_keys=True).encode())
    return digest.hexdigest()


def fold_texts(root: Path, name: str) -> dict[str, str]:
    """Return the text of the files that record what a scenario's models are trained on.

    ``fold.csv`` has the training and validation molecules (``id``,
    ``smiles``, the label and ``split``), and ``held_back.csv`` the ids of the
    calibration and test molecules, which Chemprop never reads.
    """
    table, spec = scenario_data(root, name)
    training = table[table["role"].isin(["train", "val"])]
    fold = training[["id", "smiles", spec["target"]]].assign(split=training["role"])
    held_back = sorted(table.loc[table["role"].isin(["cal", "test"]), "id"])
    return {
        "fold.csv": fold.to_csv(index=False, lineterminator="\n"),
        "held_back.csv": "id\n" + "".join(f"{identifier}\n" for identifier in held_back),
    }


def held_back_frame(root: Path, name: str) -> pd.DataFrame:
    """Return the calibration and test molecules of a scenario, with ``subset`` and the group columns."""
    table, spec = scenario_data(root, name)
    return held_back_table(table, spec)
