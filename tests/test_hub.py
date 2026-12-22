import pandas as pd
import pytest
import yaml

from uqbench import cli, hub
from uqbench.download import sha256_of

HUB_TEXT = "!source: a test\n!\nbroad_id\tpert_iname\tsmiles\nBRD-A-001\taspirin\tCC(=O)Oc1ccccc1C(=O)O\nBRD-B-001\tethanol\tCCO\nBRD-C-001\tsalt\tCC(=O)[O-].[Na+]\n"
FRAME = pd.DataFrame({"Broad_ID": ["BRD-A-001", "BRD-B-001"], "SMILES": ["CC(=O)Oc1ccccc1C(=O)O", "CCO"]})


def write_hub(tmp_path, text=HUB_TEXT):
    path = tmp_path / "hub.txt"
    path.write_text(text)
    return path


def test_the_hub_is_read_without_its_comment_lines(tmp_path):
    table = hub.read_hub(write_hub(tmp_path))
    assert list(table["broad_id"]) == ["BRD-A-001", "BRD-B-001", "BRD-C-001"]
    assert table.loc[2, "smiles"] == "CC(=O)[O-].[Na+]"  # read as text, not as a comment or a number


def test_molecules_with_the_smiles_of_the_hub_have_no_discrepancy(tmp_path):
    assert hub.discrepancies(FRAME, hub.read_hub(write_hub(tmp_path)), "Broad_ID", "SMILES") == []


def test_a_changed_smiles_is_reported_with_its_id(tmp_path):
    changed = FRAME.assign(SMILES=["CC(=O)Oc1ccccc1C(=O)O", "CCN"])
    found = hub.discrepancies(changed, hub.read_hub(write_hub(tmp_path)), "Broad_ID", "SMILES")
    assert len(found) == 1 and "BRD-B-001" in found[0] and "CCN" in found[0] and "CCO" in found[0]


def test_an_id_that_the_hub_does_not_have_is_reported(tmp_path):
    other = pd.concat([FRAME, pd.DataFrame({"Broad_ID": ["BRD-Z-001"], "SMILES": ["C"]})], ignore_index=True)
    found = hub.discrepancies(other, hub.read_hub(write_hub(tmp_path)), "Broad_ID", "SMILES")
    assert len(found) == 1 and "BRD-Z-001" in found[0] and "not in the Hub" in found[0]


def test_an_id_repeated_in_the_hub_with_other_smiles_is_reported(tmp_path):
    table = hub.read_hub(write_hub(tmp_path, HUB_TEXT + "BRD-B-001\tethanol\tCCC\n"))
    found = hub.discrepancies(FRAME, table, "Broad_ID", "SMILES")
    assert len(found) == 1 and "BRD-B-001" in found[0]


def make_root(tmp_path, frame, hub_text=HUB_TEXT):
    """A repository root with a configuration that has a discovery source checked against a Hub source."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "config").mkdir()
    (tmp_path / "data").mkdir()
    frame.to_csv(tmp_path / "data" / "discovery.csv", index=False)
    (tmp_path / "data" / "hub.txt").write_text(hub_text)
    sources = {
        "discovery": {
            "path": "data/discovery.csv",
            "sha256": sha256_of(tmp_path / "data" / "discovery.csv"),
            "hub": {"source": "hub_samples", "id": "Broad_ID", "smiles": "SMILES"},
        },
        "hub_samples": {"path": "data/hub.txt", "sha256": sha256_of(tmp_path / "data" / "hub.txt")},
        "other": {"path": "data/discovery.csv", "sha256": sha256_of(tmp_path / "data" / "discovery.csv")},
    }
    (tmp_path / "config" / "datasets.yaml").write_text(yaml.safe_dump({"sources": sources, "datasets": {}}))
    return tmp_path


def test_verify_hub_returns_zero_when_every_molecule_matches(tmp_path, capsys):
    root = make_root(tmp_path, FRAME)
    assert hub.verify_hub(root) == 0
    assert "discovery: 2 molecules match hub_samples" in capsys.readouterr().out


def test_verify_hub_returns_one_and_lists_the_differences(tmp_path, capsys):
    root = make_root(tmp_path, FRAME.assign(SMILES=["CC(=O)Oc1ccccc1C(=O)O", "CCN"]))
    assert hub.verify_hub(root) == 1
    assert "BRD-B-001" in capsys.readouterr().out


def test_verify_hub_refuses_a_hub_file_with_another_checksum(tmp_path):
    root = make_root(tmp_path, FRAME)
    (root / "data" / "hub.txt").write_text(HUB_TEXT + "BRD-D-001\tnew\tCCCC\n")
    with pytest.raises(Exception, match="sha256"):
        hub.verify_hub(root)


def test_verify_hub_is_a_command_whose_exit_status_says_whether_the_file_matches(tmp_path):
    root = make_root(tmp_path / "same", FRAME)
    with pytest.raises(SystemExit) as same:
        cli.main(["--root", str(root), "verify-hub"])
    assert same.value.code == 0
    root = make_root(tmp_path / "other", FRAME.assign(SMILES=["CC(=O)Oc1ccccc1C(=O)O", "CCN"]))
    with pytest.raises(SystemExit) as other:
        cli.main(["--root", str(root), "verify-hub"])
    assert other.value.code == 1
