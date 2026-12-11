"""Re-derivation of a ChEMBL assay extract from a pinned ChEMBL release.

The extract itself is kept in the repository, so normal runs never contact
ChEMBL. This module is how the extract was produced and how it can be checked
against ChEMBL, by either of two routes that give the same table:

* the ChEMBL web API, which is quick but serves only the current release, so
  it is refused unless that release is the pinned one;
* the archived SQLite dump of the pinned release, a multi-gigabyte download
  that works for any release.
"""

import json
import sqlite3
import tarfile
import time
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

from .download import download

API = "https://www.ebi.ac.uk"
COLUMNS = [
    "molecule_chembl_id",
    "canonical_smiles",
    "standard_relation",
    "standard_value",
    "standard_units",
    "assay_chembl_id",
]
QUERY = """
    SELECT molecule_dictionary.chembl_id AS molecule_chembl_id,
           compound_structures.canonical_smiles,
           activities.standard_relation,
           activities.standard_value,
           activities.standard_units,
           assays.chembl_id AS assay_chembl_id
    FROM activities
    JOIN assays ON activities.assay_id = assays.assay_id
    JOIN molecule_dictionary ON activities.molregno = molecule_dictionary.molregno
    LEFT JOIN compound_structures ON activities.molregno = compound_structures.molregno
    WHERE assays.chembl_id = ?
"""


class ReleaseMismatch(RuntimeError):
    """The ChEMBL web API is not serving the pinned release."""


def _get(url: str, attempts: int = 5, wait: float = 15.0) -> dict:
    """GET a JSON document, retrying because the ChEMBL servers fail intermittently."""
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(url, timeout=300) as response:
                return json.load(response)
        except (urllib.error.URLError, TimeoutError) as error:
            if attempt == attempts:
                raise
            print(f"ChEMBL request failed ({error}); retrying in {wait:.0f} s")
            time.sleep(wait)


def api_release() -> str:
    """Return the release name the web API is currently serving, e.g. ``ChEMBL_37``."""
    return _get(f"{API}/chembl/api/data/status.json")["chembl_db_version"]


def _normalize(frame: pd.DataFrame) -> pd.DataFrame:
    """Give both routes the same types and row order."""
    frame = frame[COLUMNS].copy()
    frame["standard_value"] = frame["standard_value"].astype(float)
    # "=" (or nothing) marks an exact measurement; "<" and ">" a censored one.
    # Any other relation is refused, so it cannot pass as an exact value.
    unknown = set(frame["standard_relation"].dropna()) - {"=", "<", ">"}
    if unknown:
        raise ValueError(f"unexpected standard_relation values: {sorted(unknown)}")
    frame["standard_relation"] = frame["standard_relation"].where(frame["standard_relation"].isin(["<", ">"]))
    # Order by the numeric part of the molecule id, then by value and by the
    # remaining columns, so the file does not depend on the order in which
    # records are returned.
    frame["_number"] = frame["molecule_chembl_id"].str.removeprefix("CHEMBL").astype(int)
    frame["_relation"] = frame["standard_relation"].fillna("")
    sort_keys = ["_number", "standard_value", "_relation", "canonical_smiles", "assay_chembl_id"]
    frame = frame.sort_values(sort_keys, kind="stable")
    return frame.drop(columns=["_number", "_relation"]).reset_index(drop=True)


def assay_from_api(assay: str, release: str) -> pd.DataFrame:
    """Download an assay through the web API, refusing any other release."""

    def check_release() -> None:
        serving = api_release()
        if serving != release:
            raise ReleaseMismatch(f"ChEMBL web API serves {serving}, but {release} is pinned")

    check_release()
    rows = []
    url = f"{API}/chembl/api/data/activity.json?assay_chembl_id={assay}&limit=1000"
    while url:
        page = _get(url)
        rows += [{column: activity[column] for column in COLUMNS} for activity in page["activities"]]
        next_page = page["page_meta"]["next"]
        url = API + next_page if next_page else None
    check_release()  # the release must not have changed while downloading
    return _normalize(pd.DataFrame(rows, columns=COLUMNS))


def assay_from_dump(assays: list[str], dump_url: str, dump_sha256: str, cache_dir: Path) -> pd.DataFrame:
    """Read assays from the archived SQLite dump of a ChEMBL release.

    The dump is downloaded to ``cache_dir`` (and kept there, verified by
    checksum). The database is unpacked only for the query and then removed.
    """
    archive = cache_dir / dump_url.rsplit("/", 1)[-1]
    download(dump_url, archive, dump_sha256)
    database = cache_dir / (archive.name + ".db")
    try:
        with tarfile.open(archive) as tar:
            member = next(item for item in tar if item.name.endswith(".db"))
            with tar.extractfile(member) as source, open(database, "wb") as target:
                while block := source.read(1 << 24):
                    target.write(block)
        connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
        try:
            frame = pd.concat([pd.read_sql_query(QUERY, connection, params=[assay]) for assay in assays])
        finally:
            connection.close()
    finally:
        database.unlink(missing_ok=True)
    return _normalize(frame)


def assay_csv(spec: dict, cache_dir: Path, from_dump: bool = False) -> bytes:
    """Re-derive the extract (one or more assays) from ChEMBL and return it as CSV bytes.

    Uses the web API, which raises ReleaseMismatch unless it serves the pinned
    release, or the archived database dump if ``from_dump`` is set.
    """
    if from_dump:
        frame = assay_from_dump(spec["assays"], spec["dump_url"], spec["dump_sha256"], cache_dir)
    else:
        frame = _normalize(pd.concat([assay_from_api(assay, spec["release"]) for assay in spec["assays"]]))
    return frame.to_csv(index=False, lineterminator="\n").encode()


def matches_chembl(spec: dict, path: Path, cache_dir: Path, from_dump: bool = False) -> bool:
    """Tell whether the extract kept in the repository is what ChEMBL provides."""
    return path.read_bytes() == assay_csv(spec, cache_dir, from_dump)
