import pandas as pd
import pytest

from uqbench.clean import apply_filters, canonical_smiles, clean_frame, molecule_id

SPEC = {"smiles": "SMILES", "targets": {"y": "value"}}


def test_canonical_smiles_merges_equivalent_notations():
    assert canonical_smiles("OCC") == canonical_smiles("CCO") == "CCO"


def test_canonical_smiles_keeps_stereochemistry():
    assert canonical_smiles("C[C@H](N)O") != canonical_smiles("C[C@@H](N)O")


@pytest.mark.parametrize("smiles", ["not a smiles", "[H]", "[HH].[HH]"])
def test_canonical_smiles_rejects_unusable(smiles):
    assert canonical_smiles(smiles) is None


def test_clean_frame_counts_and_median():
    raw = pd.DataFrame(
        {
            "SMILES": ["CCO ", "OCC", "CCO", "c1ccccc1", "[H]", "bad", "CCN", "[Na+].[Cl-]"],
            "value": [1.0, 2.0, 6.0, 5.0, 9.0, 9.0, None, 3.0],
        }
    )
    frame, counts = clean_frame(raw, SPEC)

    assert counts == {
        "rows_raw": 8,
        "rows_after_filters": 8,
        "rows_with_target": 7,
        "rows_unusable_smiles": 2,
        "molecules_repeated": 1,
        "rows_merged_away": 2,
        "molecules": 3,
        "molecules_multi_fragment": 1,
    }
    values = dict(zip(frame["smiles"], frame["y"]))
    assert values == {"CCO": 2.0, "c1ccccc1": 5.0, "[Cl-].[Na+]": 3.0}
    assert list(frame.columns) == ["id", "smiles", "y"]


def test_clean_frame_is_independent_of_row_order():
    raw = pd.DataFrame({"SMILES": ["CCO", "CCN", "CCC", "OCC"], "value": [1.0, 2.0, 3.0, 4.0]})
    first, _ = clean_frame(raw, SPEC)
    second, _ = clean_frame(raw.iloc[::-1], SPEC)
    pd.testing.assert_frame_equal(first, second)
    assert list(first["id"]) == sorted(first["id"])
    assert list(first["id"]) == [molecule_id(smiles) for smiles in first["smiles"]]


def test_filters_equals_and_is_null():
    raw = pd.DataFrame(
        {
            "SMILES": ["CCO", "CCN", "CCC", "CCCl"],
            "value": [1.0, 2.0, 3.0, 4.0],
            "species": ["human", "rat", "human", "human"],
            "relation": [None, None, "<", None],
        }
    )
    filters = [{"column": "species", "equals": "human"}, {"column": "relation", "is_null": True}]
    assert list(apply_filters(raw, filters)["SMILES"]) == ["CCO", "CCCl"]

    frame, counts = clean_frame(raw, {**SPEC, "filters": filters})
    assert counts["rows_after_filters"] == 2
    assert sorted(frame["smiles"]) == ["CCCl", "CCO"]


def test_extra_columns_are_carried_and_joined_on_merge():
    raw = pd.DataFrame({"SMILES": ["CCO", "OCC", "CCN"], "value": [1.0, 3.0, 5.0], "source_id": ["B2", "A1", "C3"]})
    spec = {**SPEC, "extra_columns": {"chembl_id": "source_id"}}
    frame, _ = clean_frame(raw, spec)
    assert list(frame.columns) == ["id", "smiles", "y", "chembl_id"]
    assert dict(zip(frame["smiles"], frame["chembl_id"])) == {"CCO": "A1;B2", "CCN": "C3"}


def test_multiple_targets_take_per_target_median():
    raw = pd.DataFrame({"SMILES": ["CCO", "OCC"], "a": [1.0, 3.0], "b": [10.0, None]})
    frame, _ = clean_frame(raw, {"smiles": "SMILES", "targets": {"a": "a", "b": "b"}})
    assert frame.loc[0, "a"] == 2.0
    assert frame.loc[0, "b"] == 10.0
