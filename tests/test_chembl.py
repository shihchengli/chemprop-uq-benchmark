import pandas as pd
import pytest

from uqbench import chembl

SPEC = {"assays": ["CHEMBL1"], "release": "ChEMBL_37", "dump_url": "https://example.org/dump.tar.gz", "dump_sha256": "0"}


def activity(molecule, value, relation=None):
    return {
        "molecule_chembl_id": molecule,
        "canonical_smiles": "CCO",
        "standard_relation": relation,
        "standard_value": value,
        "standard_units": "u",
        "assay_chembl_id": "CHEMBL1",
    }


def test_api_refuses_a_different_release(monkeypatch):
    monkeypatch.setattr(chembl, "api_release", lambda: "ChEMBL_38")
    monkeypatch.setattr(chembl, "_get", lambda url: pytest.fail("must not download from the wrong release"))
    with pytest.raises(chembl.ReleaseMismatch):
        chembl.assay_from_api("CHEMBL1", "ChEMBL_37")


def test_api_refuses_a_release_change_during_download(monkeypatch):
    releases = iter(["ChEMBL_37", "ChEMBL_38"])
    monkeypatch.setattr(chembl, "api_release", lambda: next(releases))
    monkeypatch.setattr(chembl, "_get", lambda url: {"activities": [], "page_meta": {"next": None}})
    with pytest.raises(chembl.ReleaseMismatch):
        chembl.assay_from_api("CHEMBL1", "ChEMBL_37")


def test_api_result_is_normalized(monkeypatch):
    page = {"activities": [activity("CHEMBL10", "150.0", ">"), activity("CHEMBL9", "12.02", "=")], "page_meta": {"next": None}}
    monkeypatch.setattr(chembl, "api_release", lambda: "ChEMBL_37")
    monkeypatch.setattr(chembl, "_get", lambda url: page)
    frame = chembl.assay_from_api("CHEMBL1", "ChEMBL_37")
    assert list(frame["molecule_chembl_id"]) == ["CHEMBL9", "CHEMBL10"]  # numeric order
    assert list(frame["standard_value"]) == [12.02, 150.0]
    assert frame["standard_relation"].isna().tolist() == [True, False]  # "=" is not censoring


def test_both_routes_give_the_same_table():
    from_api = pd.DataFrame([activity("CHEMBL2", "3.0", "<"), activity("CHEMBL1", "5.5", None)])
    from_dump = pd.DataFrame([activity("CHEMBL1", 5.5, "="), activity("CHEMBL2", 3.0, "<")])
    pd.testing.assert_frame_equal(chembl._normalize(from_api), chembl._normalize(from_dump))


def test_no_silent_fallback_when_the_api_serves_another_release(monkeypatch, tmp_path):
    monkeypatch.setattr(chembl, "api_release", lambda: "ChEMBL_38")
    monkeypatch.setattr(chembl, "assay_from_dump", lambda *args: pytest.fail("dump must be asked for explicitly"))
    with pytest.raises(chembl.ReleaseMismatch, match="serves ChEMBL_38, but ChEMBL_37 is pinned"):
        chembl.assay_csv(SPEC, tmp_path)


def test_extract_is_compared_with_either_route(monkeypatch, tmp_path):
    page = {"activities": [activity("CHEMBL1", "5.5")], "page_meta": {"next": None}}
    monkeypatch.setattr(chembl, "api_release", lambda: "ChEMBL_37")
    monkeypatch.setattr(chembl, "_get", lambda url: page)
    dump_calls = []

    def fake_dump(assay, dump_url, dump_sha256, cache_dir):
        dump_calls.append((assay, dump_url))
        return chembl._normalize(pd.DataFrame([activity("CHEMBL1", 5.5, "=")]))

    monkeypatch.setattr(chembl, "assay_from_dump", fake_dump)

    extract = tmp_path / "extract.csv"
    extract.write_bytes(chembl.assay_csv(SPEC, tmp_path))
    assert chembl.matches_chembl(SPEC, extract, tmp_path)
    assert dump_calls == []
    assert chembl.matches_chembl(SPEC, extract, tmp_path, from_dump=True)
    assert dump_calls == [(["CHEMBL1"], SPEC["dump_url"])]

    extract.write_text(extract.read_text().replace("5.5", "5.6"))
    assert not chembl.matches_chembl(SPEC, extract, tmp_path)


def test_unexpected_relation_is_refused():
    frame = pd.DataFrame([activity("CHEMBL1", 3.0, "<=")])
    frame["standard_value"] = frame["standard_value"].astype(float)
    with pytest.raises(ValueError, match="unexpected standard_relation"):
        chembl._normalize(frame.reindex(columns=chembl.COLUMNS))


def test_several_assays_are_combined_in_a_fixed_order(monkeypatch, tmp_path):
    monkeypatch.setattr(chembl, "api_release", lambda: "ChEMBL_37")
    pages = {
        "CHEMBL1": [activity("CHEMBL5", "3.0", "<")],
        "CHEMBL2": [dict(activity("CHEMBL5", "3.0", "<"), assay_chembl_id="CHEMBL2"), activity("CHEMBL4", "9.0")],
    }
    monkeypatch.setattr(
        chembl, "_get", lambda url: {"activities": pages[url.split("assay_chembl_id=")[1].split("&")[0]], "page_meta": {"next": None}}
    )
    both = chembl.assay_csv({**SPEC, "assays": ["CHEMBL1", "CHEMBL2"]}, tmp_path).decode().splitlines()
    reversed_order = chembl.assay_csv({**SPEC, "assays": ["CHEMBL2", "CHEMBL1"]}, tmp_path).decode().splitlines()
    assert both == reversed_order  # the order of the assays does not matter
    assert [line.split(",")[0] for line in both[1:]] == ["CHEMBL4", "CHEMBL5", "CHEMBL5"]
    assert [line.split(",")[-1] for line in both[1:]][1:] == ["CHEMBL1", "CHEMBL2"]
