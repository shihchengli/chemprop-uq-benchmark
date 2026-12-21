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
from .split import DEFAULT_SCHEME, splits_dir
from .store import FORMAT, manifest_path, model_file, repeat_dir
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


def model_plan(root: Path, job: Job) -> dict:
    """Return what defines the predictions of a trained model: the model, the molecules and the settings."""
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
    if job.model == "dropout":
        plan["dropout_samples"] = load_training(root)["prediction"]["dropout_samples"]
    return plan


def model_state(root: Path, job: Job, listed: set | None = None) -> str:
    """Return ``untrained``, ``pending``, ``elsewhere``, ``done`` or ``conflict``.

    ``untrained``: no prediction file, and no finished model that matches the
    configuration. ``pending``: the model is there and has no prediction file.
    ``elsewhere``: no prediction file here, but the manifest lists one: the
    predictions exist and are not made again.
    ``done``: the prediction file is there, unaltered, and belongs to the
    present model (or the model is not here to compare with). ``conflict``:
    the prediction file is altered or was made with another model, other
    molecules or other settings; it is never replaced.
    """
    fold = root / fold_dir(job.scheme, job.dataset, job.repeat) / "fold.csv"
    trained = fold.exists() and job_state(root, job) == "done"
    output = root / model_file(job.scheme, job.dataset, job.repeat, job.model)
    record = output.with_suffix(".json")
    if not (output.exists() or record.exists()):
        if (job.dataset, job.repeat, job.model) in (store.listed(root, job.scheme) if listed is None else listed):
            return "elsewhere"
        return "pending" if trained else "untrained"
    if not (output.exists() and record.exists()):
        return "conflict"
    saved = json.loads(record.read_text())
    if saved.get("sha256") != sha256_of(output):
        return "conflict"
    if trained and any(saved.get(key) != value for key, value in model_plan(root, job).items()):
        return "conflict"
    return "done"


def fold_states(root: Path, dataset: str, repeat: int, scheme: str = DEFAULT_SCHEME) -> dict[str, str]:
    """Return the state of every model of a repeat (see :func:`model_state`)."""
    listed = store.listed(root, scheme)
    return {job.model: model_state(root, job, listed) for job in list_jobs(root, [dataset], [repeat], scheme)}


def fold_state(root: Path, dataset: str, repeat: int, scheme: str = DEFAULT_SCHEME) -> str:
    """Return the state of a repeat: the first of ``conflict``, ``pending``, ``untrained`` and ``elsewhere`` that any model has, else ``done``."""
    states = set(fold_states(root, dataset, repeat, scheme).values())
    return next((state for state in ("conflict", "pending", "untrained", "elsewhere") if state in states), "done")


def predict_models(root: Path, jobs: list[Job], frame: pd.DataFrame, targets: list[str], dropout_samples: int):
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

    first = jobs[0]
    directory = root / repeat_dir(first.scheme, first.dataset, first.repeat)
    directory.mkdir(parents=True, exist_ok=True)
    molecules = directory / "molecules.input.csv"
    frame.to_csv(molecules, index=False, lineterminator="\n")

    trainer = pl.Trainer(logger=False, enable_progress_bar=False, accelerator="gpu", devices=1)
    loaders: dict[tuple, object] = {}

    def loader_for(descriptors: list[str]):
        """Build the data as ``chemprop predict`` does, once per set of extra input columns."""
        key = tuple(descriptors)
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
                molecule_featurizers=None,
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
            loader = check_featurizer_matches_model(loader_for(record["descriptors"]), model)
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


def predict_fold(root: Path, dataset: str, repeat: int, scheme: str = DEFAULT_SCHEME) -> Path:
    """Predict the held-back molecules of one repeat with its models that have no predictions yet."""
    import numpy as np

    directory = root / repeat_dir(scheme, dataset, repeat)
    pending = [job for job in list_jobs(root, [dataset], [repeat], scheme) if model_state(root, job) == "pending"]
    if not pending:
        return directory
    targets = [scenario_spec(root, dataset)["target"]] if scheme == CONTROLLED else list(load_config(root)["datasets"][dataset]["targets"])
    frame = held_back_frame(root, dataset, repeat, scheme)
    plans = {job.model: model_plan(root, job) for job in pending}
    common = {key: plans[pending[0].model][key] for key in ("dataset", "repeat", "format", "held_back_sha256", "processed_sha256")}
    store.write_keys(root, scheme, dataset, repeat, keys_table(frame, targets, GROUP_COLUMNS if scheme == CONTROLLED else ()), common)

    from importlib.metadata import PackageNotFoundError, version

    def installed(package: str) -> str | None:
        try:
            return version(package)
        except PackageNotFoundError:
            return None

    dropout_samples = load_training(root)["prediction"]["dropout_samples"]
    for job, outputs in predict_models(root, pending, frame, targets, dropout_samples):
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
        store.write_model(root, scheme, dataset, repeat, job.model, columns, plans[job.model] | versions)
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
    for job in list_jobs(root, scheme=scheme):
        entry = (job.dataset, job.repeat, job.model)
        if model_state(root, job, present) == "done":
            entries.append(entry)
        elif entry in present:
            entries.append(entry)
            kept.add(entry)
    return store.write_manifest(root, scheme, entries, kept)


def predict_all(
    root: Path,
    datasets: list[str] | None = None,
    repeats: list[int] | None = None,
    gpus: list[str] | None = None,
    per_gpu: int = 1,
    dry_run: bool = False,
    scheme: str = DEFAULT_SCHEME,
) -> bool:
    """Predict every trained model of a scheme that has no predictions. Return whether all models are done."""
    folds = sorted({(job.dataset, job.repeat) for job in list_jobs(root, datasets, repeats, scheme)})
    states = {fold: fold_states(root, *fold, scheme) for fold in folds}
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
                print(f"  {model_file(scheme, dataset, repeat, model)}")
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
            command = [sys.executable, "-m", "uqbench.predict", str(root), dataset, str(repeat), scheme]
            with open(log, "a") as stream:
                status = subprocess.run(
                    command, stdout=stream, stderr=subprocess.STDOUT, env=os.environ | {"CUDA_VISIBLE_DEVICES": gpu} | ONE_THREAD
                ).returncode
            ok = status == 0 and "pending" not in fold_states(root, dataset, repeat, scheme).values()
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
    predict_fold(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), *sys.argv[4:5])
