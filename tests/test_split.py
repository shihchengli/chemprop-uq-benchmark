import numpy as np
import pandas as pd
import pytest

from uqbench.clean import molecule_id
from uqbench.split import nearest_in_other_subsets, random_subsets, scheme_parameters, split_frame, summarize

PARAMETERS = {
    "scheme": "cluster", "n_subsets": 3, "similarity_report": [0.35, 0.7], "cutoff": 0.65,
    "fingerprint": {"radius": 2, "n_bits": 2048},
}  # fmt: skip
RANDOM = {key: value for key, value in PARAMETERS.items() if key != "cutoff"} | {"scheme": "random", "seed": 0}

# Three families of close analogues plus unrelated molecules.
SMILES = [
    "c1ccccc1C(=O)O", "c1ccccc1C(=O)OC", "c1ccccc1C(=O)OCC", "c1ccccc1C(=O)N",
    "CCCCCCCCO", "CCCCCCCCCO", "CCCCCCCCCCO", "CCCCCCCO",
    "c1ccc2[nH]ccc2c1", "Cc1ccc2[nH]ccc2c1", "Cc1cc2ccccc2[nH]1",
    "C1CCOC1", "N#CCC#N", "ClC(Cl)Cl", "O=S(=O)(O)O", "FC(F)(F)C(F)(F)F",
]  # fmt: skip


def molecules(smiles=SMILES):
    return pd.DataFrame({"id": [molecule_id(text) for text in smiles], "smiles": smiles})


def test_every_molecule_is_assigned_once():
    split = split_frame(molecules(), PARAMETERS)
    assert list(split.columns) == ["id", "cluster", "subset", "nearest_other_subset"]
    assert sorted(split["id"]) == sorted(molecules()["id"])
    assert set(split["subset"]) <= set(range(PARAMETERS["n_subsets"]))


def test_clusters_are_never_divided_between_subsets():
    split = split_frame(molecules(), PARAMETERS)
    assert split.groupby("cluster").size().max() > 1  # the test has real clusters
    assert (split.groupby("cluster")["subset"].nunique() == 1).all()


def test_close_analogues_share_a_cluster():
    split = split_frame(molecules(), PARAMETERS).set_index("id")
    alcohols = [molecule_id(text) for text in ["CCCCCCCCO", "CCCCCCCCCO", "CCCCCCCCCCO"]]
    assert split.loc[alcohols, "cluster"].nunique() == 1


def test_partition_does_not_depend_on_input_order():
    first = split_frame(molecules(), PARAMETERS)
    second = split_frame(molecules().sample(frac=1, random_state=0), PARAMETERS)
    pd.testing.assert_frame_equal(first, second)
    assert list(first["id"]) == sorted(first["id"])


def test_summary_reports_sizes():
    split = pd.DataFrame(
        {
            "id": list("abcdef"), "cluster": [0, 0, 0, 1, 1, 2], "subset": [0, 0, 0, 1, 1, 1],
            "nearest_other_subset": [0.1, 0.2, 0.35, 0.5, 0.7, 0.9],
        }
    )  # fmt: skip
    report = summarize("example", split, PARAMETERS | {"n_subsets": 2})
    assert report == {
        "dataset": "example", "molecules": 6, "clusters": 3, "single_molecule_clusters": 1,
        "largest_cluster": 3, "smallest_subset": 3, "largest_subset": 3,
        "median_nearest_other_subset": 0.425, "near_other_subset_0.35": 4, "near_other_subset_0.7": 2,
    }  # fmt: skip


def test_nearest_neighbour_in_other_subsets():
    fingerprints = np.array([[1, 1, 0, 0], [1, 1, 1, 0], [1, 1, 0, 0], [0, 0, 0, 1]], dtype=np.uint8)
    nearest = nearest_in_other_subsets(fingerprints, np.array([0, 0, 1, 1]))
    # Molecule 0 equals molecule 2 (other subset); molecule 1 shares 2 of 3 bits with it;
    # molecule 3 shares nothing with subset 0.
    assert list(nearest) == [1.0, 0.666667, 1.0, 0.0]


def test_similarity_at_the_threshold_is_counted():
    fingerprints = np.zeros((2, 32), dtype=np.uint8)
    fingerprints[0, :20] = 1  # 20 bits
    fingerprints[1, 13:20] = 1  # 7 bits, all shared: similarity 7/20
    nearest = nearest_in_other_subsets(fingerprints, np.array([0, 1]))
    assert (nearest >= 0.35).all() and list(nearest) == [0.35, 0.35]


def test_stereoisomers_share_a_cluster():
    split = split_frame(molecules(["C[C@H](N)C(=O)O", "C[C@@H](N)C(=O)O", "CCCCCCCCO"]), PARAMETERS)
    assert split["cluster"].value_counts().max() == 2


def test_summary_counts_empty_subsets():
    split = pd.DataFrame({"id": ["a", "b"], "cluster": [0, 0], "subset": [0, 0], "nearest_other_subset": [0.0, 0.0]})
    assert summarize("tiny", split, PARAMETERS)["smallest_subset"] == 0


def test_random_partition_is_balanced_and_does_not_depend_on_input_order():
    first = split_frame(molecules(), RANDOM)
    second = split_frame(molecules().sample(frac=1, random_state=0), RANDOM)
    pd.testing.assert_frame_equal(first, second)
    assert list(first.columns) == ["id", "subset", "nearest_other_subset"]
    sizes = first["subset"].value_counts()
    assert sizes.max() - sizes.min() <= 1 and len(sizes) == 3


def test_random_partition_depends_on_the_seed():
    assert not np.array_equal(random_subsets(100, 10, 0), random_subsets(100, 10, 1))
    assert np.array_equal(random_subsets(100, 10, 0), random_subsets(100, 10, 0))


def test_random_summary_has_no_cluster_columns():
    report = summarize("example", split_frame(molecules(), RANDOM), RANDOM)
    assert "clusters" not in report and report["molecules"] == len(SMILES)


def test_scheme_parameters():
    config = {
        "schemes": ["cluster", "random"], "n_subsets": 10, "similarity_report": [0.35],
        "fingerprint": {"radius": 2, "n_bits": 2048}, "cluster": {"cutoff": 0.65}, "random": {"seed": 0},
    }  # fmt: skip
    assert scheme_parameters(config, "random") == {
        "n_subsets": 10, "fingerprint": {"radius": 2, "n_bits": 2048}, "similarity_report": [0.35],
        "scheme": "random", "seed": 0,
    }  # fmt: skip
    assert scheme_parameters(config, "cluster")["cutoff"] == 0.65
    with pytest.raises(ValueError):
        scheme_parameters(config, "scaffold")
