"""Predict the held-back molecules of every repeat with every trained model.

For each dataset and repeat, the molecules held back from training (20% of the
dataset, see :mod:`uqbench.train`) are given to the trained models, and the
raw outputs are written to ``predictions/<scheme>/<dataset>/repeat_<r>/``, one
file per model next to the file of the molecules (see :mod:`uqbench.store`),
with one row per molecule (and species) and target:

``keys.csv``: ``id``, ``species`` (if the dataset has species), ``subset``, ``target``, ``y``
    The molecule, the subset of the partition it belongs to, the name of the
    target and its reference value.
``ensemble_<k>.csv``: ``ensemble_<k>``
    The prediction of one member of the ensemble.
``dropout.csv``: ``dropout_mean``, ``dropout_var``
    Mean and variance (divided by the number of samples, not one less) of the
    predictions made with dropout active.
``mve.csv``: ``mve_mean``, ``mve_var``
    The mean and variance given by the mean-variance model.
``evidential.csv``: ``evidential_mean``, ``evidential_v``, ``evidential_alpha``, ``evidential_beta``
    The four outputs of the evidential model. The aleatoric variance is
    ``beta / (alpha - 1)``, the epistemic variance is that divided by ``v``,
    and the total variance is their sum.
``quantile_<alpha>.csv``: ``quantile_<alpha>_lower``, ``quantile_<alpha>_upper``
    The quantiles ``alpha / 2`` and ``1 - alpha / 2`` given by the quantile model.

Nothing is calibrated here: these are the outputs of the models as trained.
All values are in the units of the target. Later stages need no GPU and no
model; they work from these files.

A model is predicted once. Only the models that have no prediction file yet
are predicted, so training a new model adds a file and leaves the others as
they are. Predictions that the manifest lists and that are not on this machine
are kept elsewhere and are not made again. A prediction file that does not
belong to the present model of its name (the model was trained again, or the
molecules changed) is a conflict: it is reported and left in place, the
manifest keeps the line it has, and nothing is predicted in its place until
the file is moved away by hand.

The data are given to the models the way ``chemprop predict`` does, with the
functions of Chemprop itself, and the species columns are given in the order
recorded when each model was trained. Before a model is used, its file is
compared with the checksum recorded after training. The random numbers of the
dropout predictions are seeded with the seed of the model, but predictions on a
GPU are not guaranteed to be the same bit for bit in a rerun, so the checksums
of the prediction files are recorded in
``data/reports/<scheme>/prediction_manifest.csv``.
"""

from __future__ import annotations

import hashlib
import json
import os
import queue
import subprocess
import sys
import threading
from pathlib import Path

import pandas as pd

from . import store
from .clean import verify_processed
from .config import load_config
from .download import sha256_of
from .scenarios import GROUP_COLUMNS, SCHEME as CONTROLLED, scenario_sha256, scenario_spec
from .scenarios import held_back_frame as scenario_held_back
from .scenarios import validation_frame as scenario_validation
from .split import DEFAULT_SCHEME, splits_dir
from .store import FORMAT, manifest_path, model_file, part_name, repeat_dir
from .train import MODEL_FILE, ONE_THREAD, Job, fold_dir, job_state, list_jobs, load_training


def held_back_frame(root: Path, dataset: str, repeat: int, scheme: str = DEFAULT_SCHEME) -> pd.DataFrame:
    """Return the cleaned rows of the molecules held back in a repeat, with their subset.

    For a scenario of the scheme ``controlled`` the subset is 0 for a calibration and 1 for a test
    molecule, and the group columns of the analysis are included.
    """
    if scheme == CONTROLLED:
        frame = scenario_held_back(root, dataset)
        held_back = pd.read_csv(root / fold_dir(scheme, dataset, repeat) / "held_back.csv")["id"]
        if set(frame["id"]) != set(held_back):
            raise RuntimeError(f"{dataset}: the held-back molecules are not those the models were trained without")
        return frame
    held_back = pd.read_csv(root / fold_dir(scheme, dataset, repeat) / "held_back.csv")["id"]
    frame = pd.read_csv(verify_processed(root, dataset))
    subsets = pd.read_csv(root / splits_dir(scheme) / f"{dataset}.csv").set_index("id")["subset"]
    frame = frame[frame["id"].isin(set(held_back))].reset_index(drop=True)
    if set(frame["id"]) != set(held_back):
        raise RuntimeError(f"{dataset}: held-back molecules missing from the cleaned file")
    frame.insert(1, "subset", frame["id"].map(subsets).astype(int))
    return frame


VALIDATION, DISCOVERY = "validation", "discovery"
DISCOVERY_SUBSET = -1  # the ``subset`` of a discovery molecule, which no partition has


def available_parts(root: Path, scheme: str, dataset: str) -> list[str]:
    """Return the parts of the predictions a dataset can have besides the held-back molecules."""
    if scheme != CONTROLLED and "discovery" in load_config(root)["datasets"][dataset]:
        return [VALIDATION, DISCOVERY]
    return [VALIDATION]


def prediction_frame(root: Path, dataset: str, repeat: int, scheme: str = DEFAULT_SCHEME, part: str = "") -> pd.DataFrame:
    """Return the cleaned rows of the molecules a part of the predictions is made for, with their ``subset``.

    The default part is the held-back molecules (:func:`held_back_frame`).
    ``validation`` has the molecules that selected the epoch of the models of
    the repeat, with the subset they are in (2 in a scenario), so that they can
    calibrate the models while every held-back molecule is used for testing.
    ``discovery`` has the molecules of the dataset named by ``discovery`` in
    the configuration, which are in no partition (subset -1); a molecule of the
    dataset in it (the same identifier, so the same canonical SMILES) is an error.
    """
    if not part:
        return held_back_frame(root, dataset, repeat, scheme)
    if part not in (VALIDATION, DISCOVERY) or part not in available_parts(root, scheme, dataset):
        raise ValueError(f"{dataset} has no part '{part}' of predictions")
    if part == DISCOVERY:
        named = load_config(root)["datasets"][dataset]["discovery"]
        frame = pd.read_csv(verify_processed(root, named))
        shared = set(frame["id"]) & set(pd.read_csv(verify_processed(root, dataset), usecols=["id"])["id"])
        if shared:
            raise ValueError(f"{dataset}: {len(shared)} molecules of the discovery set '{named}' are molecules of the dataset; they share an identifier")
        frame.insert(1, "subset", DISCOVERY_SUBSET)
        return frame
    fold = pd.read_csv(root / fold_dir(scheme, dataset, repeat) / "fold.csv", usecols=["id", "split"])
    validation = set(fold.loc[fold["split"] == "val", "id"])
    if scheme == CONTROLLED:
        frame = scenario_validation(root, dataset)
    else:
        frame = pd.read_csv(verify_processed(root, dataset))
        subsets = pd.read_csv(root / splits_dir(scheme) / f"{dataset}.csv").set_index("id")["subset"]
        frame = frame[frame["id"].isin(validation)].reset_index(drop=True)
        frame.insert(1, "subset", frame["id"].map(subsets).astype(int))
    if set(frame["id"]) != validation:
        raise RuntimeError(f"{dataset}: the validation molecules are not those the models were trained with")
    return frame


def output_columns(job: Job) -> list[str]:
    """Return the names of the columns that hold the outputs of a model."""
    if job.task == "regression-quantile":
        return [f"{job.model}_lower", f"{job.model}_upper"]
    if job.task == "regression-mve":
        return [f"{job.model}_mean", f"{job.model}_var"]
    if job.task == "regression-evidential":
        return [f"{job.model}_{name}" for name in ("mean", "v", "alpha", "beta")]
    if job.model == "dropout":
        return ["dropout_mean", "dropout_var"]
    return [job.model]


def molecules_sha256(frame: pd.DataFrame) -> str:
    """Return a checksum of the identifiers and subsets of the molecules of a part."""
    text = "".join(f"{identifier},{subset}\n" for identifier, subset in zip(frame["id"], frame["subset"]))
    return hashlib.sha256(text.encode()).hexdigest()


def model_plan(root: Path, job: Job, part: str = "", checksums: dict | None = None, frame: pd.DataFrame | None = None) -> dict:
    """Return what defines the predictions of a trained model: the model, the molecules and the settings.

    For a part other than the default, the molecules are identified by a
    checksum of their ids and subsets instead of by the held-back list. The
    molecules of a part are the same for all the models of a repeat: give the
    ``frame`` if it is at hand, or a dictionary ``checksums`` that keeps the
    checksum of each (dataset, repeat, part), so that they are built once.
    """
    directory = root / fold_dir(job.scheme, job.dataset, job.repeat)
    plan = {
        "dataset": job.dataset,
        "repeat": job.repeat,
        "model": job.model,
        "format": FORMAT,
        "held_back_sha256": sha256_of(directory / "held_back.csv"),
        "processed_sha256": scenario_sha256(root, job.dataset)
        if job.scheme == CONTROLLED
        else sha256_of(root / "data" / "processed" / f"{job.dataset}.csv"),
        "model_sha256": json.loads((root / job.path / "job.json").read_text())["model_sha256"],
    }
    if part:
        key = (job.dataset, job.repeat, job.scheme, part)
        if checksums is not None and key in checksums:
            checksum = checksums[key]
        else:
            checksum = molecules_sha256(frame if frame is not None else prediction_frame(root, job.dataset, job.repeat, job.scheme, part))
            if checksums is not None:
                checksums[key] = checksum
        plan = {key: value for key, value in plan.items() if key != "held_back_sha256"}
        plan |= {"part": part, "molecules_sha256": checksum}
        if part == DISCOVERY:
            plan["discovery_sha256"] = sha256_of(root / "data" / "processed" / f"{load_config(root)['datasets'][job.dataset]['discovery']}.csv")
    if job.model == "dropout":
        plan["dropout_samples"] = load_training(root)["prediction"]["dropout_samples"]
    return plan


def model_state(root: Path, job: Job, listed: set | None = None, part: str = "", checksums: dict | None = None) -> str:
    """Return ``untrained``, ``pending``, ``elsewhere``, ``done`` or ``conflict``.

    ``untrained``: no prediction file, and no finished model that matches the
    configuration. ``pending``: the model is there and has no prediction file.
    ``elsewhere``: no prediction file here, but the manifest lists one: the
    predictions exist and are not made again.
    ``done``: the prediction file is there, unaltered, and belongs to the
    present model (or the model is not here to compare with). ``conflict``:
    the prediction file is altered or was made with another model, other
    molecules or other settings; it is never replaced. For a ``part`` of the
    predictions, the same for the files of that part. Data that no longer match
    their checksum, or molecules that are no longer those of the models, make a
    ``conflict`` as well. ``checksums`` is given to :func:`model_plan`.
    """
    fold = root / fold_dir(job.scheme, job.dataset, job.repeat) / "fold.csv"
    trained = fold.exists() and job_state(root, job) == "done"
    name = part_name(part, job.model)
    output = root / model_file(job.scheme, job.dataset, job.repeat, name)
    record = output.with_suffix(".json")
    if not (output.exists() or record.exists()):
        if (job.dataset, job.repeat, name) in (store.listed(root, job.scheme) if listed is None else listed):
            return "elsewhere"
        return "pending" if trained else "untrained"
    if not (output.exists() and record.exists()):
        return "conflict"
    saved = json.loads(record.read_text())
    if saved.get("sha256") != sha256_of(output):
        return "conflict"
    if trained:
        try:
            plan = model_plan(root, job, part, checksums)
        except (RuntimeError, ValueError, OSError):  # a cleaned file that changed, molecules that are not those of the models
            return "conflict"
        if any(saved.get(key) != value for key, value in plan.items()):
            return "conflict"
    return "done"


def fold_states(root: Path, dataset: str, repeat: int, scheme: str = DEFAULT_SCHEME, part: str = "") -> dict[str, str]:
    """Return the state of every model of a repeat, for a part of its predictions (see :func:`model_state`)."""
    listed, checksums = store.listed(root, scheme), {}
    return {job.model: model_state(root, job, listed, part, checksums) for job in list_jobs(root, [dataset], [repeat], scheme)}


def fold_state(root: Path, dataset: str, repeat: int, scheme: str = DEFAULT_SCHEME, part: str = "") -> str:
    """Return the state of a repeat: the first of ``conflict``, ``pending``, ``untrained`` and ``elsewhere`` that any model has, else ``done``."""
    states = set(fold_states(root, dataset, repeat, scheme, part).values())
    return next((state for state in ("conflict", "pending", "untrained", "elsewhere") if state in states), "done")


def input_file(root: Path, job: Job, part: str = "") -> Path:
    """Return the file of the molecules given to Chemprop, in the folder of the part, so that two parts do not share it."""
    return root / repeat_dir(job.scheme, job.dataset, job.repeat) / part / "molecules.input.csv"


def featurizers_of(record: dict) -> list[str]:
    """Return the molecule featurizers a model was trained with (from its ``job.json``), to give them to it again."""
    return str(record["options"].get("molecule-featurizers", "")).split()


def predict_models(root: Path, jobs: list[Job], frame: pd.DataFrame, targets: list[str], dropout_samples: int, part: str = ""):
    """Yield, for each job, its outputs for the molecules of ``frame`` (on the visible GPU).

    The outputs are a dictionary: column name -> values of shape (molecules, targets).
    """
    import numpy as np
    import torch
    from chemprop import data
    from chemprop.cli.predict import check_featurizer_matches_model
    from chemprop.cli.utils.parsing import build_data_from_files, make_dataset
    from chemprop.models.utils import load_model, load_output_columns
    from chemprop.uncertainty.estimator import DropoutEstimator
    from lightning import pytorch as pl

    molecules = input_file(root, jobs[0], part)
    molecules.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(molecules, index=False, lineterminator="\n")

    trainer = pl.Trainer(logger=False, enable_progress_bar=False, accelerator="gpu", devices=1)
    loaders: dict[tuple, object] = {}

    def loader_for(descriptors: list[str], featurizers: list[str]):
        """Build the data as ``chemprop predict`` does, once per set of extra input columns and featurizers."""
        key = (tuple(descriptors), tuple(featurizers))
        if key not in loaders:
            datapoints = build_data_from_files(
                molecules,
                no_header_row=False,
                smiles_cols=["smiles"],
                rxn_cols=None,
                target_cols=[],
                ignore_cols=None,
                splits_col=None,
                weight_col=None,
                bounded=False,
                p_descriptors=None,
                p_atom_feats=None,
                p_bond_feats=None,
                p_atom_descs=None,
                descriptor_cols=descriptors or None,
                molecule_featurizers=featurizers or None,
                keep_h=False,
                add_h=False,
                ignore_stereo=False,
                reorder_atoms=False,
                use_cuikmolmaker_featurization=False,
            )
            dataset_ = make_dataset(datapoints[0], multi_hot_atom_featurizer_mode="V2")
            loaders[key] = data.build_dataloader(dataset_, 64, 0, shuffle=False, drop_last=False)
        return loaders[key]

    def predict(model, loader) -> np.ndarray:
        return torch.concat(trainer.predict(model, loader), 0).double().cpu().numpy()

    try:
        for job in jobs:
            record = json.loads((root / job.path / "job.json").read_text())
            path = root / job.path / MODEL_FILE
            if sha256_of(path) != record["model_sha256"]:
                raise RuntimeError(f"{job.name}: the model file differs from the one recorded after training")
            if load_output_columns(path) != targets:
                raise RuntimeError(f"{job.name}: the model was trained on other targets than {targets}")
            model = load_model(path, multicomponent=False)
            featurizers = featurizers_of(record)  # given to the model when it was trained
            loader = check_featurizer_matches_model(loader_for(record["descriptors"], featurizers), model)
            names = output_columns(job)
            if job.model == "dropout":
                torch.manual_seed(job.seed)
                estimator = DropoutEstimator(ensemble_size=dropout_samples, dropout=None)
                means, variances = estimator(loader, [model], trainer)
                values = [means[0].double().cpu().numpy(), variances[0].double().cpu().numpy()]
            else:
                raw = predict(model, loader)
                if job.task == "regression-quantile":  # Chemprop gives the midpoint and the width
                    values = [raw[..., 0] - raw[..., 1] / 2, raw[..., 0] + raw[..., 1] / 2]
                elif raw.ndim == 3:
                    values = [raw[..., index] for index in range(raw.shape[-1])]
                else:
                    values = [raw]
            yield job, dict(zip(names, values, strict=True))
    finally:
        molecules.unlink(missing_ok=True)


def keys_table(frame: pd.DataFrame, targets: list[str], extra: tuple[str, ...] = ()) -> pd.DataFrame:
    """Return the rows of ``keys.csv``: the held-back molecules once per target, with its reference value.

    ``extra`` names further columns of ``frame`` that are kept after ``y`` (those present are written).
    """
    keys = ["id", *(["species"] if "species" in frame else []), "subset"]
    parts = []
    for target in targets:
        part = frame[keys].copy()
        part["target"] = target
        part["y"] = frame[target]
        for column in extra:
            if column in frame:
                part[column] = frame[column]
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def predict_fold(root: Path, dataset: str, repeat: int, scheme: str = DEFAULT_SCHEME, part: str = "") -> Path:
    """Predict the held-back molecules of one repeat (or the molecules of a part) with its models that have no predictions yet."""
    import numpy as np

    directory = root / repeat_dir(scheme, dataset, repeat)
    checksums: dict = {}
    pending = [job for job in list_jobs(root, [dataset], [repeat], scheme) if model_state(root, job, part=part, checksums=checksums) == "pending"]
    if not pending:
        return directory
    targets = [scenario_spec(root, dataset)["target"]] if scheme == CONTROLLED else list(load_config(root)["datasets"][dataset]["targets"])
    frame = prediction_frame(root, dataset, repeat, scheme, part)
    plans = {job.model: model_plan(root, job, part, frame=frame) for job in pending}
    first = plans[pending[0].model]
    common = {key: value for key, value in first.items() if key not in ("model", "model_sha256", "dropout_samples")}
    keys = keys_table(frame, targets, GROUP_COLUMNS if scheme == CONTROLLED else ())
    store.write_keys(root, scheme, dataset, repeat, keys, common, part)

    from importlib.metadata import PackageNotFoundError, version

    def installed(package: str) -> str | None:
        try:
            return version(package)
        except PackageNotFoundError:
            return None

    dropout_samples = load_training(root)["prediction"]["dropout_samples"]
    for job, outputs in predict_models(root, pending, frame, targets, dropout_samples, part):
        if any(values.shape != (len(frame), len(targets)) for values in outputs.values()):
            raise RuntimeError(f"{job.name}: unexpected shape of the model output")
        if not all(np.isfinite(values).all() for values in outputs.values()):
            raise RuntimeError(f"{job.name}: the model gave a value that is not a finite number")
        # Nine digits identify a single-precision number. The evidential outputs are written
        # in full: alpha is often so close to 1 that alpha - 1 would otherwise lose digits.
        digits = 17 if job.model.startswith("evidential") else 9
        columns = pd.DataFrame(
            {name: [f"{value:.{digits}g}" for value in values.T.reshape(-1)] for name, values in outputs.items()}
        )
        versions = {"chemprop": installed("chemprop"), "torch": installed("torch")}
        store.write_model(root, scheme, dataset, repeat, job.model, columns, plans[job.model] | versions, part)
    return directory


def write_manifest(root: Path, scheme: str = DEFAULT_SCHEME) -> pd.DataFrame:
    """List in the manifest the prediction files of the models of the configuration.

    A file that is ``done`` (see :func:`model_state`) is listed as it is. For a
    file that is not on this machine, or is a conflict, the manifest keeps the
    line it has, if any: the manifest also describes predictions that are kept
    elsewhere, and a file that differs from its line is refused by the stages
    that read it. A model that is no longer in the configuration is left out.
    """
    present = store.listed(root, scheme)
    entries, kept = [], set()
    jobs, checksums = list_jobs(root, scheme=scheme), {}
    for part in ("", VALIDATION, DISCOVERY):  # the held-back molecules first, then each part, as in the store
        for job in jobs:
            if part and part not in available_parts(root, scheme, job.dataset):
                continue
            entry = (job.dataset, job.repeat, part_name(part, job.model))
            if model_state(root, job, present, part, checksums) == "done":
                entries.append(entry)
            elif entry in present:
                entries.append(entry)
                kept.add(entry)
    return store.write_manifest(root, scheme, entries, kept)


def fold_command(root: Path, dataset: str, repeat: int, scheme: str, part: str) -> list[str]:
    """Return the command of the worker that predicts one repeat (see :func:`main`)."""
    return [sys.executable, "-m", "uqbench.predict", str(root), dataset, str(repeat), scheme, part]


def main(argv: list[str]) -> None:
    """Predict one repeat: the arguments are the root, the dataset, the repeat, the scheme and the part (empty for the held-back molecules)."""
    root, dataset, repeat, scheme, part = argv
    predict_fold(Path(root), dataset, int(repeat), scheme, part)


def predict_all(
    root: Path,
    datasets: list[str] | None = None,
    repeats: list[int] | None = None,
    gpus: list[str] | None = None,
    per_gpu: int = 1,
    dry_run: bool = False,
    scheme: str = DEFAULT_SCHEME,
    part: str = "",
) -> bool:
    """Predict every trained model of a scheme that has no predictions. Return whether all models are done.

    With a ``part`` (``validation`` or ``discovery``), the predictions of those molecules instead of the held-back ones,
    for the datasets that have that part.
    """
    folds = sorted({(job.dataset, job.repeat) for job in list_jobs(root, datasets, repeats, scheme)})
    if part:
        for name in datasets or []:
            if part not in available_parts(root, scheme, name):
                raise ValueError(f"{name} has no part '{part}' of predictions")
        folds = [fold for fold in folds if part in available_parts(root, scheme, fold[0])]
    states = {fold: fold_states(root, *fold, scheme, part) for fold in folds}
    names = ("done", "pending", "untrained", "conflict", "elsewhere")
    count = {name: sum(state == name for models in states.values() for state in models.values()) for name in names}
    pending = [fold for fold in folds if "pending" in states[fold].values()]
    print(f"{sum(count.values())} models in {len(folds)} repeats: {count['done']} already predicted, {count['pending']} to predict")
    if count["untrained"]:
        print(f"{count['untrained']} models are missing or do not match the configuration; run `uqbench train` first:")
    for (dataset, repeat), models in states.items():
        untrained = [model for model, state in models.items() if state == "untrained"]
        if untrained:
            print(f"  {dataset} repeat {repeat}: {', '.join(untrained)}")
    if count["elsewhere"]:
        print(f"{count['elsewhere']} prediction files are listed in {manifest_path(scheme)} and are not on this machine.")
        print("They are not predicted again; get them with `uqbench results pull <location>`.")
    if count["conflict"]:
        print(f"{count['conflict']} prediction files do not belong to the present models. They are kept as they are;")
        print("move them away by hand to predict the present models:")
    for (dataset, repeat), models in states.items():
        for model, state in models.items():
            if state == "conflict":
                print(f"  {model_file(scheme, dataset, repeat, part_name(part, model))}")
    complete = not (count["untrained"] or count["conflict"])
    if dry_run:
        for dataset, repeat in pending:
            waiting = [model for model, state in states[dataset, repeat].items() if state == "pending"]
            print(f"  {dataset} repeat {repeat}: {', '.join(waiting)}")
        return complete and not pending

    todo: queue.Queue = queue.Queue()
    for fold in pending:
        todo.put(fold)
    failed = []
    lock = threading.Lock()

    def worker(gpu: str) -> None:
        while True:
            try:
                dataset, repeat = todo.get_nowait()
            except queue.Empty:
                return
            log = root / repeat_dir(scheme, dataset, repeat) / "predict.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            command = fold_command(root, dataset, repeat, scheme, part)
            with open(log, "a") as stream:
                status = subprocess.run(
                    command, stdout=stream, stderr=subprocess.STDOUT, env=os.environ | {"CUDA_VISIBLE_DEVICES": gpu} | ONE_THREAD
                ).returncode
            ok = status == 0 and "pending" not in fold_states(root, dataset, repeat, scheme, part).values()
            with lock:
                print(f"{dataset} repeat {repeat}: {'done' if ok else 'FAILED'} (GPU {gpu})", flush=True)
                if not ok:
                    failed.append((dataset, repeat))

    gpus = [gpu.strip() for gpu in gpus or ["0"]]
    workers = [threading.Thread(target=worker, args=(gpu,)) for gpu in gpus for _ in range(per_gpu)]
    for thread in workers:
        thread.start()
    for thread in workers:
        thread.join()
    manifest = write_manifest(root, scheme)
    print(f"{len(manifest)} files in {manifest_path(scheme)}; {len(failed)} repeats failed")
    for dataset, repeat in failed:
        print(f"  FAILED {dataset} repeat {repeat}: see {repeat_dir(scheme, dataset, repeat) / 'predict.log'}")
    return complete and not failed


if __name__ == "__main__":
    main(sys.argv[1:])
