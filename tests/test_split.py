import pandas as pd

from uqbench.clean import molecule_id
from uqbench.split import split_frame, summarize

PARAMETERS = {"n_subsets": 3, "cutoff": 0.65, "fingerprint": {"radius": 2, "n_bits": 2048}}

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
    assert list(split.columns) == ["id", "cluster", "subset"]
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


def test_subsets_are_balanced_when_clusters_allow():
    split = split_frame(molecules(), PARAMETERS)
    report = summarize("example", split, PARAMETERS["n_subsets"])
    assert report["molecules"] == len(SMILES)
    assert report["largest_subset"] - report["smallest_subset"] <= report["largest_cluster"]


def test_summary_counts_empty_subsets():
    split = pd.DataFrame({"id": ["a", "b"], "cluster": [0, 0], "subset": [0, 0]})
    assert summarize("tiny", split, 3)["smallest_subset"] == 0
