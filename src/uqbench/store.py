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

Predictions of other molecules with the same models are kept in a part: a
folder of the same directory, named after it (``validation/``), with its own
``keys.csv`` and one file per model. In the manifest their names carry the
folder (``validation/keys``, ``validation/mve``). The default part, the
held-back molecules, is the files of the directory itself; the stages that
read it never see the files of another part.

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
    "Get the published predictions with `uqbench results pull <location>`, "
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


def part_name(part: str, name: str) -> str:
    """Return the name of a file in a part (the folder is its prefix); the default part has none."""
    return f"{part}/{name}" if part else name


def part_of(name: str) -> str:
    """Return the part that a name of the manifest belongs to (empty for the default part)."""
    return name.rpartition("/")[0]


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


def write_keys(root: Path, scheme: str, dataset: str, repeat: int, keys: pd.DataFrame, record: dict, part: str = "") -> Path:
    """Write the molecules of a repeat (``keys.csv``, in a part if given) and their record."""
    return _write(root, model_file(scheme, dataset, repeat, part_name(part, KEYS)), keys, record)


def write_model(
    root: Path, scheme: str, dataset: str, repeat: int, model: str, columns: pd.DataFrame, record: dict, part: str = ""
) -> Path:
    """Write the outputs of one model for the molecules of a repeat (or of one of its parts), and their record."""
    keys = root / model_file(scheme, dataset, repeat, part_name(part, KEYS))
    rows = json.loads(keys.with_suffix(".json").read_text())["rows"]
    if len(columns) != rows:
        raise PredictionError(f"{dataset} repeat {repeat}, {model}: {len(columns)} rows for {rows} rows of {keys.name}")
    return _write(root, model_file(scheme, dataset, repeat, part_name(part, model)), columns, record | {"keys_sha256": sha256_of(keys)})


def read_manifest(root: Path, scheme: str = DEFAULT_SCHEME) -> pd.DataFrame:
    """Return the manifest of a scheme; empty if there is none (or one of the layout before this one)."""
    path = root / manifest_path(scheme)
    if not path.exists():
        return pd.DataFrame(columns=MANIFEST_COLUMNS)
    manifest = pd.read_csv(path, dtype={"model": str})
    return manifest if "model" in manifest else pd.DataFrame(columns=MANIFEST_COLUMNS)


def listed(root: Path, scheme: str = DEFAULT_SCHEME) -> set[tuple[str, int, str]]:
    """Return the (dataset, repeat, model) that the manifest lists."""
    manifest = read_manifest(root, scheme)
    return set(zip(manifest["dataset"], manifest["repeat"].astype(int), manifest["model"]))


def write_manifest(root: Path, scheme: str, entries: list[tuple[str, int, str]], kept: set[tuple[str, int, str]] = frozenset()) -> pd.DataFrame:
    """List the files of the given (dataset, repeat, model) in the manifest, each repeat after its ``keys``.

    A file is listed as its record on this machine says. For the entries in
    ``kept``, and for the ``keys`` of a repeat that are not on this machine,
    the line of the present manifest is kept as it is. A model named with a
    part (``validation/mve``) is listed after the ``keys`` of that part.
    """
    from .reports import write_if_changed

    present = {(row.dataset, int(row.repeat), row.model): row._asdict() for row in read_manifest(root, scheme).itertuples(index=False)}
    rows, listed = [], set()
    for dataset, repeat, model in entries:
        keys = part_name(part_of(model), KEYS)
        for name in ([] if (dataset, repeat, keys) in listed else [keys]) + [model]:
            record = (root / model_file(scheme, dataset, repeat, name)).with_suffix(".json")
            if (dataset, repeat, name) in kept or (name == keys and not record.exists()):
                rows.append(present[dataset, repeat, name])
            else:
                saved = json.loads(record.read_text())
                rows.append({"dataset": dataset, "repeat": repeat, "model": name, "rows": saved["rows"], "sha256": saved["sha256"]})
        listed.add((dataset, repeat, keys))
    manifest = pd.DataFrame(rows, columns=MANIFEST_COLUMNS)
    write_if_changed(root / manifest_path(scheme), _text(manifest))
    return manifest


def manifest_folds(root: Path, scheme: str = DEFAULT_SCHEME, datasets: list[str] | None = None) -> list[tuple[str, int]]:
    """Return the (dataset, repeat) that have predictions of the held-back molecules in the manifest, in its order."""
    manifest = read_manifest(root, scheme)
    manifest = manifest[manifest["model"].map(part_of) == ""]
    folds = dict.fromkeys(zip(manifest["dataset"], manifest["repeat"].astype(int)))
    return [fold for fold in folds if datasets is None or not datasets or fold[0] in datasets]


def repeat_files(root: Path, scheme: str, dataset: str, repeat: int) -> list[Path]:
    """Return the files of a repeat that the manifest lists, in its order (not checked)."""
    manifest = read_manifest(root, scheme)
    chosen = manifest[(manifest["dataset"] == dataset) & (manifest["repeat"] == repeat)]
    return [root / model_file(scheme, dataset, repeat, model) for model in chosen["model"]]


def verified_files(root: Path, scheme: str, dataset: str, repeat: int, part: str = "") -> list[Path]:
    """Return the files of a repeat (of one of its parts) in the order of the manifest, after comparing each with its checksum."""
    manifest = read_manifest(root, scheme)
    chosen = manifest[(manifest["dataset"] == dataset) & (manifest["repeat"] == repeat) & (manifest["model"].map(part_of) == part)]
    if chosen.empty:
        where = f"{scheme} {dataset} repeat {repeat}" + (f" ({part})" if part else "")
        raise PredictionError(f"{where}: no predictions in {manifest_path(scheme)}. {HOW_TO_GET}")
    files = []
    for model, sha256 in zip(chosen["model"], chosen["sha256"]):
        path = root / model_file(scheme, dataset, repeat, model)
        if not path.exists():
            raise PredictionError(f"{path.relative_to(root)} is not here. {HOW_TO_GET}")
        if sha256_of(path) != sha256:
            raise PredictionError(f"{path.relative_to(root)} differs from the manifest ({manifest_path(scheme)})")
        files.append(path)
    return files


def load_predictions(root: Path, scheme: str, dataset: str, repeat: int, part: str = "") -> pd.DataFrame:
    """Return the predictions of a repeat (of one of its parts) as one table: the keys, then the columns of every model."""
    return pd.concat([pd.read_csv(path) for path in verified_files(root, scheme, dataset, repeat, part)], axis=1)


def migrate(root: Path, scheme: str = DEFAULT_SCHEME) -> int:
    """Divide the prediction files of the layout before this one (one file per repeat) into files per model.

    The new files hold the same text, value for value: putting them side by
    side gives the old file again, byte for byte. Every file is checked before
    anything is written: against the checksum of the old manifest, or, where
    the manifest is already the new one (it came with the repository, or the
    division was interrupted), each divided file against its line there. The
    old files are then moved to ``predictions/_superseded``. Return the number
    of repeats divided.
    """
    path = root / manifest_path(scheme)
    known = pd.read_csv(path, dtype={"model": str}) if path.exists() else pd.DataFrame()
    new_manifest = "model" in known
    if new_manifest:
        checksums = {(row.dataset, int(row.repeat), row.model): row.sha256 for row in known.itertuples()}
    else:
        checksums = {(row.dataset, int(row.repeat)): row.sha256 for row in known.itertuples()}
    order = list(dict.fromkeys(key[:2] for key in checksums))
    old_files = list((root / PREDICTIONS_DIR / scheme).glob("*/repeat_*.csv"))
    folds = {old: (old.parent.name, int(old.stem.removeprefix("repeat_"))) for old in old_files}
    old_files.sort(key=lambda old: (order.index(folds[old]) if folds[old] in order else len(order), folds[old]))

    plans = []
    for old in old_files:
        dataset, repeat = folds[old]
        refusal = f"{old.relative_to(root)} differs from the manifest ({manifest_path(scheme)}); nothing was divided"
        if not new_manifest and checksums.get((dataset, repeat)) != sha256_of(old):
            raise PredictionError(refusal)
        table = pd.read_csv(old, dtype=str, keep_default_na=False)
        record = old.with_suffix(".json")
        saved = json.loads(record.read_text()) if record.exists() else None  # None: moved already, before an interruption
        if saved is None and not new_manifest:
            raise PredictionError(f"{record.relative_to(root)} is not here; nothing was divided")
        known_models = [key[2] for key in checksums if key[:2] == (dataset, repeat)] if saved is None else saved["models"]
        names = {name: model_of_column(name) for name in table}
        models = list(dict.fromkeys(model for model in names.values() if model in known_models))
        parts = {KEYS: table[[name for name in table if names[name] not in models]]}
        parts |= {model: table[[name for name in table if names[name] == model]] for model in models}
        if _text(pd.concat(parts.values(), axis=1)) != old.read_bytes():
            raise PredictionError(f"{old.relative_to(root)}: the divided files do not give the original back")
        if new_manifest and any(
            checksums.get((dataset, repeat, name)) != hashlib.sha256(_text(part)).hexdigest() for name, part in parts.items()
        ):
            raise PredictionError(refusal)
        files = {name: root / model_file(scheme, dataset, repeat, name) for name in parts}
        if saved is None and any(not file.exists() or file.read_bytes() != _text(parts[name]) for name, file in files.items()):
            raise PredictionError(f"{record.relative_to(root)} is not here and the divided files are not complete; nothing was divided")
        plans.append((old, dataset, repeat, parts, saved))

    for old, dataset, repeat, parts, saved in plans:
        if saved is None:
            continue  # divided before the interruption, and compared above
        common = {"dataset": dataset, "repeat": repeat, "format": FORMAT}
        common |= {name: saved[name] for name in ("held_back_sha256", "processed_sha256")}
        write_keys(root, scheme, dataset, repeat, parts[KEYS], common)
        for model in list(parts)[1:]:
            record = common | {"model": model, "model_sha256": saved["models"][model]}
            record |= {"dropout_samples": saved["dropout_samples"]} if model == "dropout" else {}
            record |= {name: saved[name] for name in ("chemprop", "torch")}
            write_model(root, scheme, dataset, repeat, model, parts[model], record)
    if plans and not new_manifest:
        write_manifest(root, scheme, [(dataset, repeat, model) for _, dataset, repeat, parts, _ in plans for model in list(parts)[1:]])
    for old, dataset, *_ in plans:
        kept = root / SUPERSEDED_DIR / scheme / dataset
        kept.mkdir(parents=True, exist_ok=True)
        for file in (old.with_suffix(".json"), old.with_suffix(".log"), old):  # the predictions last: they mark what is left to do
            if file.exists():
                file.replace(kept / file.name)
    return len(plans)
