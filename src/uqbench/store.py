"""The prediction files: one per model, checked against the manifest, never overwritten.

The predictions of a repeat of a dataset are kept in one directory,
``predictions/<scheme>/<dataset>/repeat_<r>/``:

``keys.csv``
    One row per held-back molecule (and species) and target: ``id``,
    ``species`` (if the dataset has species), ``subset``, ``target`` and ``y``.
``<model>.csv``
    The output columns of one model (see :mod:`uqbench.predict`), with one row
    per row of ``keys.csv``, in the same order.
``keys.json``, ``<model>.json``
    What each file was made from, its number of rows and its checksum.

A file of this directory is written once. Writing it again with the same
content changes nothing, and with another content it is refused: the
predictions of a trained model are a record, and a new model adds a file
without touching the others.

``data/reports/<scheme>/prediction_manifest.csv`` lists the files with their
checksums (columns ``dataset``, ``repeat``, ``model``, ``rows``, ``sha256``;
``model`` is ``keys`` for ``keys.csv``). It is kept in the repository, and it
is what the later stages trust: :func:`load_predictions` puts the files of a
repeat side by side, in the order of the manifest, after comparing each with
its checksum. Those stages therefore need the prediction files only, not the
trained models.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from .download import sha256_of
from .split import DEFAULT_SCHEME, scheme_reports_dir

PREDICTIONS_DIR = Path("predictions")
SUPERSEDED_DIR = PREDICTIONS_DIR / "_superseded"
FORMAT = 3  # raised when the content or the layout of the prediction files changes
KEYS = "keys"
MANIFEST_COLUMNS = ["dataset", "repeat", "model", "rows", "sha256"]
# Endings of the output columns of a model that has several (see uqbench.predict.output_columns).
ENDINGS = ("_mean", "_var", "_v", "_alpha", "_beta", "_lower", "_upper")
HOW_TO_GET = (
    "Get the published predictions with `uqbench results pull`, "
    "or produce them with `uqbench train` and `uqbench predict`."
)


class PredictionError(RuntimeError):
    """A prediction file is missing, differs from its record, or would be overwritten."""


def manifest_path(scheme: str) -> Path:
    """The list of the prediction files of a scheme."""
    return scheme_reports_dir(scheme) / "prediction_manifest.csv"


def repeat_dir(scheme: str, dataset: str, repeat: int) -> Path:
    """The directory of the predictions of a repeat of a dataset, under the repository root."""
    return PREDICTIONS_DIR / scheme / dataset / f"repeat_{repeat}"


def model_file(scheme: str, dataset: str, repeat: int, model: str) -> Path:
    """The file of one model of a repeat (``keys`` for the molecules)."""
    return repeat_dir(scheme, dataset, repeat) / f"{model}.csv"


def model_of_column(column: str) -> str:
    """Return the model that an output column of the wide table belongs to."""
    for ending in ENDINGS:
        if column.endswith(ending):
            return column[: -len(ending)]
    return column


def _text(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(index=False, lineterminator="\n").encode()


def _write(root: Path, path: Path, frame: pd.DataFrame, record: dict) -> Path:
    """Write a file of the store and its record, unless they exist; refuse if either exists with another content."""
    content = _text(frame)
    record = record | {"rows": len(frame), "sha256": hashlib.sha256(content).hexdigest()}
    files = {root / path: content, (root / path).with_suffix(".json"): (json.dumps(record, indent=2) + "\n").encode()}
    for target, data in files.items():
        if target.exists() and target.read_bytes() != data:
            raise PredictionError(f"{target} exists with another content; nothing is overwritten")
    for target, data in files.items():
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_name(target.name + ".part")
            partial.write_bytes(data)
            partial.replace(target)
    return root / path


def write_keys(root: Path, scheme: str, dataset: str, repeat: int, keys: pd.DataFrame, record: dict) -> Path:
    """Write the molecules of a repeat (``keys.csv``) and their record."""
    return _write(root, model_file(scheme, dataset, repeat, KEYS), keys, record)


def write_model(root: Path, scheme: str, dataset: str, repeat: int, model: str, columns: pd.DataFrame, record: dict) -> Path:
    """Write the outputs of one model for the molecules of a repeat, and their record."""
    keys = root / model_file(scheme, dataset, repeat, KEYS)
    rows = json.loads(keys.with_suffix(".json").read_text())["rows"]
    if len(columns) != rows:
        raise PredictionError(f"{dataset} repeat {repeat}, {model}: {len(columns)} rows for {rows} rows of {keys.name}")
    return _write(root, model_file(scheme, dataset, repeat, model), columns, record | {"keys_sha256": sha256_of(keys)})


def read_manifest(root: Path, scheme: str = DEFAULT_SCHEME) -> pd.DataFrame:
    """Return the manifest of a scheme; empty if there is none (or one of the layout before this one)."""
    path = root / manifest_path(scheme)
    if not path.exists():
        return pd.DataFrame(columns=MANIFEST_COLUMNS)
    manifest = pd.read_csv(path, dtype={"model": str})
    return manifest if "model" in manifest else pd.DataFrame(columns=MANIFEST_COLUMNS)


def write_manifest(root: Path, scheme: str, entries: list[tuple[str, int, str]], kept: set[tuple[str, int, str]] = frozenset()) -> pd.DataFrame:
    """List the files of the given (dataset, repeat, model) in the manifest, each repeat after its ``keys``.

    A file is listed as its record on this machine says. For the entries in
    ``kept``, and for the ``keys`` of a repeat that are not on this machine,
    the line of the present manifest is kept as it is.
    """
    from .reports import write_if_changed

    present = {(row.dataset, int(row.repeat), row.model): row._asdict() for row in read_manifest(root, scheme).itertuples(index=False)}
    rows, listed = [], set()
    for dataset, repeat, model in entries:
        for name in ([] if (dataset, repeat) in listed else [KEYS]) + [model]:
            record = (root / model_file(scheme, dataset, repeat, name)).with_suffix(".json")
            if (dataset, repeat, name) in kept or (name == KEYS and not record.exists()):
                rows.append(present[dataset, repeat, name])
            else:
                saved = json.loads(record.read_text())
                rows.append({"dataset": dataset, "repeat": repeat, "model": name, "rows": saved["rows"], "sha256": saved["sha256"]})
        listed.add((dataset, repeat))
    manifest = pd.DataFrame(rows, columns=MANIFEST_COLUMNS)
    write_if_changed(root / manifest_path(scheme), _text(manifest))
    return manifest


def manifest_folds(root: Path, scheme: str = DEFAULT_SCHEME, datasets: list[str] | None = None) -> list[tuple[str, int]]:
    """Return the (dataset, repeat) that have predictions in the manifest, in its order."""
    manifest = read_manifest(root, scheme)
    folds = dict.fromkeys(zip(manifest["dataset"], manifest["repeat"].astype(int)))
    return [fold for fold in folds if datasets is None or not datasets or fold[0] in datasets]


def repeat_files(root: Path, scheme: str, dataset: str, repeat: int) -> list[Path]:
    """Return the files of a repeat that the manifest lists, in its order (not checked)."""
    manifest = read_manifest(root, scheme)
    chosen = manifest[(manifest["dataset"] == dataset) & (manifest["repeat"] == repeat)]
    return [root / model_file(scheme, dataset, repeat, model) for model in chosen["model"]]


def verified_files(root: Path, scheme: str, dataset: str, repeat: int) -> list[Path]:
    """Return the files of a repeat in the order of the manifest, after comparing each with its checksum."""
    manifest = read_manifest(root, scheme)
    chosen = manifest[(manifest["dataset"] == dataset) & (manifest["repeat"] == repeat)]
    if chosen.empty:
        raise PredictionError(f"{scheme} {dataset} repeat {repeat}: no predictions in {manifest_path(scheme)}. {HOW_TO_GET}")
    files = []
    for model, sha256 in zip(chosen["model"], chosen["sha256"]):
        path = root / model_file(scheme, dataset, repeat, model)
        if not path.exists():
            raise PredictionError(f"{path.relative_to(root)} is not here. {HOW_TO_GET}")
        if sha256_of(path) != sha256:
            raise PredictionError(f"{path.relative_to(root)} differs from the manifest ({manifest_path(scheme)})")
        files.append(path)
    return files


def load_predictions(root: Path, scheme: str, dataset: str, repeat: int) -> pd.DataFrame:
    """Return the predictions of a repeat as one table: the keys, then the columns of every model."""
    return pd.concat([pd.read_csv(path) for path in verified_files(root, scheme, dataset, repeat)], axis=1)


def migrate(root: Path, scheme: str = DEFAULT_SCHEME) -> int:
    """Divide the prediction files of the layout before this one (one file per repeat) into files per model.

    Each file is first compared with the checksum of the old manifest. The new
    files hold the same text, value for value: putting them side by side gives
    the old file again, byte for byte, which is checked before the old file is
    moved to ``predictions/_superseded``. Return the number of repeats done.

    If it is interrupted, it can be run again: once the manifest is the new
    one, an old file that is still in its place is only compared with the
    files it was divided into, and moved.
    """
    path = root / manifest_path(scheme)
    known = pd.read_csv(path) if path.exists() else pd.DataFrame()
    divided_before = "model" in known
    checksums = {} if divided_before else {(row.dataset, int(row.repeat)): row.sha256 for row in known.itertuples()}
    order = list(checksums)
    plans = []
    for old in (root / PREDICTIONS_DIR / scheme).glob("*/repeat_*.csv"):
        dataset, repeat = old.parent.name, int(old.stem.removeprefix("repeat_"))
        if not divided_before and checksums.get((dataset, repeat)) != sha256_of(old):
            raise PredictionError(f"{old.relative_to(root)} differs from the manifest ({manifest_path(scheme)}); nothing was divided")
        plans.append((old, dataset, repeat))
    plans.sort(key=lambda plan: (order.index(plan[1:]) if plan[1:] in order else len(order), plan[1:]))

    entries = [(dataset, repeat, file.stem) for dataset, repeat in manifest_folds(root, scheme) for file in repeat_files(root, scheme, dataset, repeat)[1:]]
    for old, dataset, repeat in plans:
        table = pd.read_csv(old, dtype=str, keep_default_na=False)
        if divided_before:
            models = [file.stem for file in repeat_files(root, scheme, dataset, repeat)[1:]]
        else:
            saved = json.loads(old.with_suffix(".json").read_text())
            models = list(dict.fromkeys(model_of_column(name) for name in table if model_of_column(name) in saved["models"]))
        keys = [name for name in table if model_of_column(name) not in models]
        if list(table) != keys + [name for model in models for name in table if model_of_column(name) == model]:
            raise PredictionError(f"{old.relative_to(root)}: the columns of a model are not together")
        if not divided_before:
            common = {"dataset": dataset, "repeat": repeat, "format": FORMAT}
            common |= {name: saved[name] for name in ("held_back_sha256", "processed_sha256")}
            write_keys(root, scheme, dataset, repeat, table[keys], common)
            for model in models:
                record = common | {"model": model, "model_sha256": saved["models"][model]}
                record |= {"dropout_samples": saved["dropout_samples"]} if model == "dropout" else {}
                record |= {name: saved[name] for name in ("chemprop", "torch")}
                columns = table[[name for name in table if model_of_column(name) == model]]
                write_model(root, scheme, dataset, repeat, model, columns, record)
            entries += [(dataset, repeat, model) for model in models]
        files = [root / model_file(scheme, dataset, repeat, name) for name in [KEYS, *models]]
        parts = [pd.read_csv(file, dtype=str, keep_default_na=False) for file in files if file.exists()]
        if len(parts) != len(files) or _text(pd.concat(parts, axis=1)) != old.read_bytes():
            raise PredictionError(f"{old.relative_to(root)}: the divided files do not give the original back")

    if plans and not divided_before:
        write_manifest(root, scheme, entries)
    for old, dataset, _ in plans:
        kept = root / SUPERSEDED_DIR / scheme / dataset
        kept.mkdir(parents=True, exist_ok=True)
        for file in (old, old.with_suffix(".json"), old.with_suffix(".log")):
            if file.exists():
                file.replace(kept / file.name)
    return len(plans)
