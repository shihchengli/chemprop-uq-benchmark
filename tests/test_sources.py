from uqbench.config import downloadable, source_params

SOURCES = {
    "table": {"url": "https://example.org/t.csv", "filename": "t.csv", "sha256": "aa"},
    "kept": {"path": "data/external/k.csv", "sha256": "bb", "supplement": {"source": "book"}, "hub": {"source": "hub"}},
    "extract": {"path": "data/external/c.csv", "sha256": "cc", "chembl": {"release": "ChEMBL_37"}},
    "book": {"filename": "book.xlsx", "sha256": "dd", "manual": "Download book.xlsx."},
}


def test_the_parameters_that_make_a_dataset_clean_again_are_the_source_without_what_only_verifies_it():
    assert source_params(SOURCES["kept"]) == {"path": "data/external/k.csv", "sha256": "bb"}  # as before the checks were added
    assert source_params(SOURCES["table"]) == SOURCES["table"]
    assert source_params(SOURCES["extract"]) == SOURCES["extract"]  # what the cleanup reads is kept


def test_only_the_files_that_a_script_can_download_have_a_rule_to_fetch_them():
    assert downloadable(SOURCES) == {"t.csv": "table"}  # not the files kept in the repository, nor those placed by hand
