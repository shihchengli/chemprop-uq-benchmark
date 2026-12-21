"""Move the results that cannot be recomputed: the prediction files and the trained models.

Training on a GPU is not reproducible bit for bit, so the trained models and
their predictions are records. The repository keeps their checksums
(``data/reports/<scheme>/prediction_manifest.csv`` and
``training_manifest.csv``); the files themselves are large and travel in
bundles, one per split scheme:

``predictions-<scheme>.tar.gz``
    The prediction files of the manifest, with their records.
``models-<scheme>.tar.gz``
    The trained models of the manifest, each with its record (``job.json``),
    and the training and held-back molecules of every repeat.

``uqbench results pack <directory>`` writes the bundles of the files that are
here, after checking them. ``uqbench results pull [<location>]`` takes the
bundles from a directory or from a web address (by default the one in
``config/results.yaml``) and installs their files one by one: a file is
installed only if it is the one the manifest lists, and a file that is already
here is never replaced. ``uqbench results verify`` compares what is here with
the manifests. The models are left out unless ``--models`` is given: the
analysis needs the predictions only.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import shutil
import tarfile
import urllib.request
from pathlib import Path

import pandas as pd
import yaml

from . import store
from .download import USER_AGENT
from .scenarios import SCHEME as CONTROLLED
from .split import load_split_parameters
from .train import MODEL_FILE, fold_dir
from .train import manifest_path as training_manifest_path

RESULTS_CONFIG = Path("config/results.yaml")
KINDS = ("predictions", "models")


class ResultsError(RuntimeError):
    """The results cannot be packed or pulled as asked."""


def bundle_name(kind: str, scheme: str) -> str:
    return f"{kind}-{scheme}.tar.gz"


def expected(root: Path, scheme: str, kind: str) -> dict[Path, tuple[str, object]]:
    """Return the files of a bundle and how each is checked: path under the root -> (check, value).

    ``("sha256", digest)``: the file has this checksum. ``("record", {key: value})``:
    the file is a record (JSON) with these values. ``("any", None)``: no
    checksum of the file is kept.
    """
    files: dict[Path, tuple[str, object]] = {}
    if kind == "predictions":
        for row in store.read_manifest(root, scheme).itertuples():
            path = store.model_file(scheme, row.dataset, int(row.repeat), row.model)
            files[path] = ("sha256", row.sha256)
            files[path.with_suffix(".json")] = ("record", {"sha256": row.sha256})
        return files
    path = root / training_manifest_path(scheme)
    manifest = pd.read_csv(path, dtype={"model": str}) if path.exists() else pd.DataFrame()
    for row in manifest.itertuples():
        repeat = fold_dir(scheme, row.dataset, int(row.repeat))
        files[repeat / row.model / MODEL_FILE] = ("sha256", row.model_sha256)
        files[repeat / row.model / "job.json"] = ("record", {"model_sha256": row.model_sha256, "fold_sha256": row.fold_sha256})
        files[repeat / "fold.csv"] = ("sha256", row.fold_sha256)
        keys = (root / store.model_file(scheme, row.dataset, int(row.repeat), store.KEYS)).with_suffix(".json")
        held_back = json.loads(keys.read_text()).get("held_back_sha256") if keys.exists() else None
        files[repeat / "held_back.csv"] = ("sha256", held_back) if held_back else ("any", None)
    return files


def passes(content: bytes, check: tuple[str, object]) -> bool:
    """Return whether the content of a file is what its check asks for."""
    kind, value = check
    if kind == "sha256":
        return hashlib.sha256(content).hexdigest() == value
    if kind == "record":
        try:
            record = json.loads(content)
        except ValueError:
            return False
        return isinstance(record, dict) and all(record.get(key) == wanted for key, wanted in value.items())
    return True


def schemes_of(root: Path) -> list[str]:
    """The schemes whose results are bundled: those of ``config/splits.yaml``, and ``controlled`` once it has predictions."""
    schemes = list(load_split_parameters(root)["schemes"])
    return [*schemes, CONTROLLED] if not store.read_manifest(root, CONTROLLED).empty else schemes


def problems(root: Path, scheme: str, kind: str) -> tuple[int, list[str]]:
    """Return the number of files of a bundle and what is wrong with those that are here or should be."""
    files = expected(root, scheme, kind)
    found = []
    for path, check in files.items():
        if not (root / path).exists():
            found.append(f"{path} is not here")
        elif not passes((root / path).read_bytes(), check):
            found.append(f"{path} differs from the manifest")
    return len(files), found


def verify(root: Path, models: bool = False, quiet: bool = False) -> bool:
    """Compare the prediction files (and the models) that are here with the manifests. Return whether all match."""
    complete = True
    for scheme in schemes_of(root):
        for kind in KINDS[: 2 if models else 1]:
            count, found = problems(root, scheme, kind)
            complete = complete and bool(count) and not found
            if quiet:
                continue
            print(f"{scheme} {kind}: {count} files in the manifest, {count - len(found)} here and as listed")
            for line in found[:10]:
                print(f"  {line}")
            if len(found) > 10:
                print(f"  ... and {len(found) - 10} more")
    return complete


def pack(root: Path, directory: Path, models: bool = False) -> list[Path]:
    """Write the bundles of every scheme into a directory. Return their paths."""
    kinds = KINDS[: 2 if models else 1]
    for scheme in schemes_of(root):
        for kind in kinds:
            count, found = problems(root, scheme, kind)
            if found or not count:
                reason = f"{len(found)} files are missing or differ from the manifest" if found else "its manifest is empty"
                raise ResultsError(f"{scheme} {kind}: {reason}; nothing was packed (see `uqbench results verify`)")
    directory.mkdir(parents=True, exist_ok=True)
    written = []
    for kind in kinds:
        for scheme in schemes_of(root):
            path = directory / bundle_name(kind, scheme)
            partial = path.with_name(path.name + ".part")
            # No names, numbers or times of this machine: the same files give the same bundle.
            with open(partial, "wb") as file, gzip.GzipFile(filename="", mode="wb", fileobj=file, mtime=0) as packed:
                with tarfile.open(fileobj=packed, mode="w") as bundle:
                    for name in sorted(expected(root, scheme, kind)):
                        bundle.add(root / name, arcname=str(name), recursive=False, filter=_anonymous)
            partial.replace(path)
            print(f"{path}: {len(expected(root, scheme, kind))} files")
            written.append(path)
    return written


def _anonymous(member: tarfile.TarInfo) -> tarfile.TarInfo:
    member.uid = member.gid = member.mtime = 0
    member.uname = member.gname = ""
    member.mode = 0o644
    return member


def location_of(root: Path, location: str | None) -> str:
    """Return the place to pull from: the one given, or the one of ``config/results.yaml``."""
    if location:
        return location
    path = root / RESULTS_CONFIG
    configured = (yaml.safe_load(path.read_text()) or {}).get("location") if path.exists() else None
    if not configured:
        raise ResultsError(f"no location given and none in {RESULTS_CONFIG}: name a directory or a web address that holds the bundles")
    return str(configured)


def fetch_bundle(root: Path, location: str, name: str) -> Path | None:
    """Return the path of a bundle: in its directory, or downloaded under the root. None if it is not there."""
    if not location.startswith(("http://", "https://")):
        path = Path(location).expanduser() / name
        return path if path.exists() else None
    path = root / ".results" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(name + ".part")
    request = urllib.request.Request(f"{location.rstrip('/')}/{name}", headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=300) as response, open(partial, "wb") as file:
            shutil.copyfileobj(response, file)
    except OSError as error:
        print(f"  {name}: could not be downloaded ({error})")
        partial.unlink(missing_ok=True)
        return None
    partial.replace(path)
    return path


def install(root: Path, bundle: Path, files: dict[Path, tuple[str, object]]) -> bool:
    """Install the files of a bundle that the manifest lists and that are not here. Return whether none was refused."""
    accepted = True
    installed = same = ignored = 0
    with tarfile.open(bundle, "r:*") as archive:
        for member in archive:
            name = Path(member.name)
            if not member.isfile() or name not in files:
                ignored += member.isfile()
                continue
            content = archive.extractfile(member).read()
            target = root / name
            if not passes(content, files[name]):
                print(f"  {name} differs from the manifest; not installed")
                accepted = False
            elif target.exists():
                if target.read_bytes() == content:
                    same += 1
                else:
                    print(f"  {name} is here with another content; not replaced")
                    accepted = False
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                partial = target.with_name(target.name + ".part")
                with open(partial, "wb") as file:
                    shutil.copyfileobj(io.BytesIO(content), file)
                partial.replace(target)
                installed += 1
    note = f", {ignored} not in the manifest and left out" if ignored else ""
    print(f"  {bundle.name}: {installed} files installed, {same} already here{note}")
    return accepted


def pull(root: Path, location: str | None = None, models: bool = False) -> bool:
    """Install the prediction files (and the models) from the bundles at a location. Return whether all is here."""
    location = location_of(root, location)
    accepted = True
    for kind in KINDS[: 2 if models else 1]:
        for scheme in schemes_of(root):
            bundle = fetch_bundle(root, location, bundle_name(kind, scheme))
            if bundle is None:
                print(f"  {bundle_name(kind, scheme)} is not at {location}")
                accepted = False
                continue
            accepted = install(root, bundle, expected(root, scheme, kind)) and accepted
    return verify(root, models) and accepted
