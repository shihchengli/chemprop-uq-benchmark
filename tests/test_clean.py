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
        "data_points": 3,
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


def test_filter_greater_than_drops_the_limit_value():
    frame = pd.DataFrame({"y": [0.5, 0.5, 0.7, None]})
    assert list(apply_filters(frame, [{"column": "y", "greater_than": 0.5}])["y"]) == [0.7]


def test_filter_that_keeps_nothing_is_an_error():
    frame = pd.DataFrame({"species": ["Homo sapiens"]})
    with pytest.raises(ValueError, match="keeps no rows"):
        apply_filters(frame, [{"column": "species", "equals": "Homo Sapiens"}])


@pytest.mark.parametrize(
    "smiles",
    [
        ["CC(=O)O", "CC(=O)[O-]", "CC(=O)[O-].[Na+]"],  # charge state and salt
        ["O=c1cccc[nH]1", "Oc1ccccn1"],  # tautomers
        ["CO", "[2H]C([2H])([2H])O"],  # isotopologues
    ],
)
def test_related_forms_stay_separate_molecules(smiles):
    raw = pd.DataFrame({"SMILES": smiles, "value": range(len(smiles))})
    frame, counts = clean_frame(raw, SPEC)
    assert len(frame) == len(smiles)
    assert counts["rows_merged_away"] == 0


def test_noise_is_seeded_and_scaled_by_rule():
    # A few thousand small molecules: half amines (target 1), half ethers (target -1).
    chains = ["C" * a + "(" + "C" * b + ")" + "C" * c for a in range(1, 11) for b in range(1, 11) for c in range(1, 21)]
    smiles = [chain + hetero for chain in chains for hetero in ("N", "OF")]
    raw = pd.DataFrame({"SMILES": smiles, "value": [1.0, -1.0] * len(chains)})
    noise = {
        "by_nitrogen": {"target": "y", "high_if": "has_nitrogen", "high": 20.0, "low": 2.0, "seed": 1},
        "by_sign": {"target": "y", "high_if": "positive", "high": 20.0, "low": 2.0, "seed": 2},
    }
    frame, _ = clean_frame(raw, {**SPEC, "noise": noise})
    again, _ = clean_frame(raw.sample(frac=1, random_state=0), {**SPEC, "noise": noise})
    pd.testing.assert_frame_equal(frame, again)  # same noise whatever the row order

    for column in noise:
        error = frame[column] - frame["y"]
        nitrogen = frame["smiles"].str.contains("N")  # here, the nitrogen molecules are the positive ones
        assert 18 < error[nitrogen].std() < 22
        assert 1.8 < error[~nitrogen].std() < 2.2
    assert not (frame["by_nitrogen"] == frame["by_sign"]).any()  # different seeds


def test_archive_member_and_row_subsets(tmp_path):
    import zipfile

    from uqbench.clean import read_source

    archive = tmp_path / "source.zip"
    with zipfile.ZipFile(archive, "w") as file:
        file.writestr("d/table.csv", "smiles,h\nC,0\nCC,1\nCCC,2\nCCCC,3\n")
        file.writestr("d/train.csv", "0 2")
        file.writestr("d/test.csv", "3")
    spec = {"member": "d/table.csv"}
    assert len(read_source(archive, spec)) == 4
    spec["row_subsets"] = {"column": "part", "members": {"train": "d/train.csv", "test": "d/test.csv"}}
    table = read_source(archive, spec)
    assert list(table["smiles"]) == ["C", "CCC", "CCCC"]
    assert list(table["part"]) == ["train", "train", "test"]


def test_species_are_kept_apart_and_one_hot_encoded():
    raw = pd.DataFrame(
        {
            "SMILES": ["CCO", "OCC", "CCO", "CCN", "CCN"],
            "value": [1.0, 3.0, 10.0, 5.0, 7.0],
            "kind": ["rat", "rat", "human", "human", "human"],
            "flag": ["<", None, None, None, ">"],
        }
    )
    spec = {
        **SPEC,
        "extra_columns": {"censored": "flag"},
        "species": {"column": "kind", "values": {"rat": "rat", "human": "human"}},
    }
    frame, counts = clean_frame(raw, spec)
    assert list(frame.columns) == ["id", "smiles", "species", "species_rat", "species_human", "y", "censored"]
    assert counts["data_points"] == 3 and counts["molecules"] == 2
    assert counts["molecules_repeated"] == 2 and counts["rows_merged_away"] == 2
    rows = {(row.smiles, row.species): row for row in frame.itertuples()}
    assert rows[("CCO", "rat")].y == 2.0 and rows[("CCO", "human")].y == 10.0  # only repeats within a species merge
    assert rows[("CCO", "rat")].censored == "<" and rows[("CCN", "human")].censored == ">"
    assert (rows[("CCO", "rat")].species_rat, rows[("CCO", "rat")].species_human) == (1, 0)
    assert rows[("CCO", "rat")].id == rows[("CCO", "human")].id  # one id per molecule
    assert list(frame["id"]) == sorted(frame["id"])


def test_unnamed_species_is_an_error():
    raw = pd.DataFrame({"SMILES": ["CCO"], "value": [1.0], "kind": ["cat"]})
    with pytest.raises(ValueError, match="species"):
        clean_frame(raw, {**SPEC, "species": {"column": "kind", "values": {"rat": "rat"}}})


def structure_archive(path, smiles, labels):
    """A tar archive with a structure file (one record per SMILES, hydrogens included) and a file of labels."""
    import io
    import tarfile

    from rdkit import Chem

    blocks = []
    for text in smiles:
        mol = Chem.MolFromSmiles(text, sanitize=False)
        mol.UpdatePropertyCache(strict=False)
        blocks.append(Chem.MolToMolBlock(Chem.AddHs(mol), kekulize=False))
    files = {"./set.sdf": "".join(block + "$$$$\n" for block in blocks), "./set.sdf.csv": "energy\n" + "".join(f"{value}\n" for value in labels)}
    with tarfile.open(path, "w:gz") as archive:
        for name, text in files.items():
            member = tarfile.TarInfo(name)
            member.size = len(text.encode())
            archive.addfile(member, io.BytesIO(text.encode()))
    return {"structures": {"sdf": "./set.sdf", "labels": "./set.sdf.csv"}, "smiles": "smiles", "targets": {"energy": "energy"}}


def test_structure_file_gives_one_row_per_record_with_its_label(tmp_path):
    from uqbench.clean import read_source

    spec = structure_archive(tmp_path / "set.tar.gz", ["CCO", "CC=NO", "c1ccccc1"], [-1.5, -2.5, -3.5])
    table = read_source(tmp_path / "set.tar.gz", spec)
    assert table["energy"].tolist() == [-1.5, -2.5, -3.5]
    assert [canonical_smiles(text) for text in table["smiles"]] == ["CCO", "CC=NO", "c1ccccc1"]


def test_structure_file_records_with_radicals_or_unreadable_are_unusable(tmp_path):
    from uqbench.clean import read_source

    # A radical left by the bond perception, a nitrogen with five bonds, a record with hydrogen only, and a good one.
    spec = structure_archive(tmp_path / "set.tar.gz", ["C[CH][N]O", "[NH5]", "[H][H]", "CCO"], [1.0, 2.0, 3.0, 4.0])
    table = read_source(tmp_path / "set.tar.gz", spec)
    assert table["energy"].tolist() == [1.0, 2.0, 3.0, 4.0]
    assert table["smiles"].tolist()[:2] == ["", ""]
    frame, counts = clean_frame(table, spec)
    assert frame["smiles"].tolist() == ["CCO"] and frame["energy"].tolist() == [4.0]
    assert counts["rows_raw"] == 4 and counts["rows_unusable_smiles"] == 3


def test_structure_file_and_labels_of_different_lengths_are_refused(tmp_path):
    from uqbench.clean import read_source

    spec = structure_archive(tmp_path / "set.tar.gz", ["CCO", "CC"], [1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="2 records.*3 labels"):
        read_source(tmp_path / "set.tar.gz", spec)


def test_targets_can_be_transformed_after_the_merge():
    """A target can be kept per atom (hydrogens included) or as its base-10 logarithm."""
    raw = pd.DataFrame({"SMILES": ["C", "CCO", "OCC", "c1ccccc1"], "value": [10.0, 90.0, 270.0, 1200.0]})
    plain, _ = clean_frame(raw, SPEC)
    per_atom, counts = clean_frame(raw, {**SPEC, "transforms": {"y": "per_atom"}})
    logarithm, _ = clean_frame(raw, {**SPEC, "transforms": {"y": "log10"}})
    assert per_atom[["id", "smiles"]].equals(plain[["id", "smiles"]]) and counts["data_points"] == 3
    by_smiles = lambda frame: frame.set_index("smiles")["y"].to_dict()
    # methane has 5 atoms, ethanol 9 and benzene 12; the two ethanol rows are merged (median 180) first
    assert by_smiles(per_atom) == {"C": 2.0, "CCO": 20.0, "c1ccccc1": 100.0}
    assert by_smiles(logarithm) == pytest.approx({"C": 1.0, "CCO": 2.2552725051, "c1ccccc1": 3.0791812460})


def test_a_transformation_that_cannot_be_applied_is_an_error():
    raw = pd.DataFrame({"SMILES": ["C", "CCO"], "value": [0.0, 90.0]})
    with pytest.raises(ValueError, match="log10.*positive"):
        clean_frame(raw, {**SPEC, "transforms": {"y": "log10"}})
    with pytest.raises(ValueError, match="square"):
        clean_frame(raw, {**SPEC, "transforms": {"y": "square"}})
    with pytest.raises(ValueError, match="another"):  # a mistyped target must not pass unnoticed
        clean_frame(raw, {**SPEC, "transforms": {"another": "log10"}})


def _graded_molecules(count: int) -> pd.DataFrame:
    """Alkanes of growing length: distinct molecules, half of them with a value at or below 0.2."""
    smiles = ["C" * (length + 1) for length in range(count)]
    return pd.DataFrame({"SMILES": smiles, "value": [0.1 if index % 2 else 0.9 for index in range(count)]})


def test_downsampling_keeps_the_low_values_and_a_seeded_fraction_of_the_high_ones():
    raw = _graded_molecules(60)
    rule = {"target": "y", "above": 0.2, "fraction": 0.1, "seed": 7}
    frame, counts = clean_frame(raw, {**SPEC, "downsample": rule})
    assert (frame["y"] <= 0.2).sum() == 30 and (frame["y"] > 0.2).sum() == 3  # 10% of the 30 high ones
    assert counts["data_points"] == counts["molecules"] == 33
    again, _ = clean_frame(raw.sample(frac=1, random_state=1), {**SPEC, "downsample": rule})
    pd.testing.assert_frame_equal(frame, again)  # the same molecules whatever the row order
    other, _ = clean_frame(raw, {**SPEC, "downsample": rule | {"seed": 8}})
    assert set(other["id"]) != set(frame["id"]) and (other["y"] > 0.2).sum() == 3  # the seed chooses which


def test_a_dataset_without_the_rule_is_not_downsampled():
    frame, _ = clean_frame(_graded_molecules(60), SPEC)
    assert len(frame) == 60


def test_downsampling_a_target_the_dataset_does_not_have_is_an_error():
    with pytest.raises(ValueError, match="downsample"):
        clean_frame(_graded_molecules(10), {**SPEC, "downsample": {"target": "nope", "above": 0.2, "fraction": 0.1, "seed": 0}})
