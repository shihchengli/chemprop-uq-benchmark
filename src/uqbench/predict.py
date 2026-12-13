"""Predict the held-back molecules of every repeat with every trained model.

For each dataset and repeat, the molecules held back from training (20% of the
dataset, see :mod:`uqbench.train`) are given to the 11 trained models, and the
raw outputs are written to ``predictions/<scheme>/<dataset>/repeat_<r>.csv``, with one
row per molecule (and species) and target:

``id``, ``species`` (if the dataset has species), ``subset``, ``target``, ``y``
    The molecule, the subset of the partition it belongs to, the name of the
    target and its reference value.
``ensemble_0`` ... ``ensemble_4``
    The prediction of each member of the ensemble.
``dropout_mean``, ``dropout_var``
    Mean and variance (divided by the number of samples, not one less) of the
    predictions made with dropout active.
``mve_mean``, ``mve_var``
    The mean and variance given by the mean-variance model.
``evidential_mean``, ``evidential_v``, ``evidential_alpha``, ``evidential_beta``
    The four outputs of the evidential model. The aleatoric variance is
    ``beta / (alpha - 1)``, the epistemic variance is that divided by ``v``,
    and the total variance is their sum.
``quantile_<alpha>_lower``, ``quantile_<alpha>_upper``
    The quantiles ``alpha / 2`` and ``1 - alpha / 2`` given by the quantile model.

Nothing is calibrated here: these are the outputs of the models as trained.
All values are in the units of the target. Later stages need no GPU; they work
from these files.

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

from .clean import verify_processed
from .config import load_config
from .download import sha256_of
from .split import DEFAULT_SCHEME, scheme_reports_dir, splits_dir
from .train import MODEL_FILE, Job, fold_dir, job_state, list_jobs, load_training

PREDICTIONS_DIR = Path("predictions")
FORMAT = 2  # raised when the content of the prediction files changes


def manifest_path(scheme: str) -> Path:
    """The list of the prediction files of a scheme."""
    return scheme_reports_dir(scheme) / "prediction_manifest.csv"


def predictions_file(scheme: str, dataset: str, repeat: int) -> Path:
    """The predictions of a repeat of a dataset in a scheme, under the repository root."""
    return PREDICTIONS_DIR / scheme / dataset / f"repeat_{repeat}.csv"


def held_back_frame(root: Path, dataset: str, repeat: int, scheme: str = DEFAULT_SCHEME) -> pd.DataFrame:
    """Return the cleaned rows of the molecules held back in a repeat, with their subset."""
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


def fold_plan(root: Path, dataset: str, repeat: int, scheme: str = DEFAULT_SCHEME) -> dict:
    """Return what defines the predictions of a repeat: the models, the molecules and the settings."""
    jobs = list_jobs(root, [dataset], [repeat], scheme)
    records = {job.model: json.loads((root / job.path / "job.json").read_text()) for job in jobs}
    return {
        "dataset": dataset,
        "repeat": repeat,
        "format": FORMAT,
        "dropout_samples": load_training(root)["prediction"]["dropout_samples"],
        "held_back_sha256": sha256_of(root / fold_dir(scheme, dataset, repeat) / "held_back.csv"),
        "processed_sha256": sha256_of(root / "data" / "processed" / f"{dataset}.csv"),
        "models": {model: record["model_sha256"] for model, record in records.items()},
    }


def fold_state(root: Path, dataset: str, repeat: int, scheme: str = DEFAULT_SCHEME) -> str:
    """Return ``untrained`` (models missing or stale), ``pending`` or ``done``."""
    jobs = list_jobs(root, [dataset], [repeat], scheme)
    fold = root / fold_dir(scheme, dataset, repeat) / "fold.csv"
    if not fold.exists() or any(job_state(root, job) != "done" for job in jobs):
        return "untrained"
    output = root / predictions_file(scheme, dataset, repeat)
    record = output.with_suffix(".json")
    if not (output.exists() and record.exists()):
        return "pending"
    saved = json.loads(record.read_text())
    plan = fold_plan(root, dataset, repeat, scheme)
    matches = all(saved.get(key) == value for key, value in plan.items())
    return "done" if matches and saved.get("sha256") == sha256_of(output) else "pending"


def predict_fold(root: Path, dataset: str, repeat: int, scheme: str = DEFAULT_SCHEME) -> Path:
    """Predict the held-back molecules of one repeat with its models (on the visible GPU)."""
    import numpy as np
    import torch
    from chemprop import data
    from chemprop.cli.predict import check_featurizer_matches_model
    from chemprop.cli.utils.parsing import build_data_from_files, make_dataset
    from chemprop.models.utils import load_model, load_output_columns
    from chemprop.uncertainty.estimator import DropoutEstimator
    from lightning import pytorch as pl

    plan = fold_plan(root, dataset, repeat, scheme)
    spec = load_config(root)["datasets"][dataset]
    targets = list(spec["targets"])
    frame = held_back_frame(root, dataset, repeat, scheme)
    output = root / predictions_file(scheme, dataset, repeat)
    output.parent.mkdir(parents=True, exist_ok=True)
    molecules = output.with_suffix(".input.csv")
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

    columns: dict[str, np.ndarray] = {}  # column name -> values of shape (molecules, targets)
    for job in list_jobs(root, [dataset], [repeat], scheme):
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
            estimator = DropoutEstimator(ensemble_size=plan["dropout_samples"], dropout=None)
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
        if len(values) != len(names) or any(value.shape != (len(frame), len(targets)) for value in values):
            raise RuntimeError(f"{job.name}: unexpected shape of the model output")
        columns.update(zip(names, values))

    keys = ["id", *(["species"] if "species" in frame else []), "subset"]
    parts = []
    for index, target in enumerate(targets):
        part = frame[keys].copy()
        part["target"] = target
        part["y"] = frame[target]
        for name, values in columns.items():
            part[name] = values[:, index]
        parts.append(part)
    table = pd.concat(parts, ignore_index=True)
    if not np.isfinite(table[list(columns)].to_numpy()).all():
        raise RuntimeError(f"{dataset} repeat {repeat}: a model gave a value that is not a finite number")
    # Nine digits identify a single-precision number. The evidential outputs are written
    # in full: alpha is often so close to 1 that alpha - 1 would otherwise lose digits.
    for name in columns:
        digits = 17 if name.startswith("evidential_") else 9
        table[name] = table[name].map(lambda value, digits=digits: f"{value:.{digits}g}")
    partial = output.with_suffix(".part")
    table.to_csv(partial, index=False, lineterminator="\n")
    partial.replace(output)
    molecules.unlink()
    from importlib.metadata import version

    extra = {"rows": len(table), "sha256": sha256_of(output), "chemprop": version("chemprop"), "torch": version("torch")}
    output.with_suffix(".json").write_text(json.dumps(plan | extra, indent=2) + "\n")
    return output


def write_manifest(root: Path, scheme: str = DEFAULT_SCHEME) -> pd.DataFrame:
    """List the prediction files of a scheme that match its present models, in its reports directory."""
    rows = []
    training = load_training(root)
    for dataset, spec in load_config(root)["datasets"].items():
        if spec.get("split") is False:
            continue
        for repeat in range(training["repeats"]):
            if fold_state(root, dataset, repeat, scheme) != "done":
                continue
            saved = json.loads((root / predictions_file(scheme, dataset, repeat)).with_suffix(".json").read_text())
            rows.append({"dataset": dataset, "repeat": repeat, "rows": saved["rows"], "sha256": saved["sha256"]})
    manifest = pd.DataFrame(rows, columns=["dataset", "repeat", "rows", "sha256"])
    path = root / manifest_path(scheme)
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(path, index=False, lineterminator="\n")
    return manifest


def predict_job(root: Path, dataset: str, repeat: int, scheme: str = DEFAULT_SCHEME) -> bool:
    """Predict one repeat on a free GPU slot (see :mod:`uqbench.gpu`). Return whether it is done."""
    from .gpu import ONE_THREAD, gpu_slot

    state = fold_state(root, dataset, repeat, scheme)
    if state == "untrained":
        print(f"{dataset} repeat {repeat}: models missing or stale; train them first")
        return False
    if state == "pending":
        with gpu_slot(root) as gpu:
            command = [sys.executable, "-m", "uqbench.predict", str(root), dataset, str(repeat), scheme]
            environment = os.environ | {"CUDA_VISIBLE_DEVICES": gpu} | ONE_THREAD
            if subprocess.run(command, env=environment).returncode != 0:
                return False
    return fold_state(root, dataset, repeat, scheme) == "done"


def predict_all(
    root: Path,
    datasets: list[str] | None = None,
    repeats: list[int] | None = None,
    gpus: list[str] | None = None,
    per_gpu: int = 1,
    dry_run: bool = False,
    scheme: str = DEFAULT_SCHEME,
) -> bool:
    """Predict every repeat of a scheme that has no up-to-date predictions. Return whether all succeeded."""
    folds = sorted({(job.dataset, job.repeat) for job in list_jobs(root, datasets, repeats, scheme)})
    states = {fold: fold_state(root, *fold, scheme) for fold in folds}
    untrained = [fold for fold in folds if states[fold] == "untrained"]
    pending = [fold for fold in folds if states[fold] == "pending"]
    print(f"{len(folds)} repeats, {len(folds) - len(pending) - len(untrained)} already done, {len(pending)} to predict")
    for dataset, repeat in untrained:
        print(f"  {dataset} repeat {repeat}: models missing or stale; run `uqbench train` first")
    if dry_run:
        for dataset, repeat in pending:
            print(f"  {dataset} repeat {repeat}")
        return not untrained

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
            log = (root / predictions_file(scheme, dataset, repeat)).with_suffix(".log")
            log.parent.mkdir(parents=True, exist_ok=True)
            threads = {name: "1" for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")}
            command = [sys.executable, "-m", "uqbench.predict", str(root), dataset, str(repeat), scheme]
            with open(log, "w") as stream:
                status = subprocess.run(
                    command, stdout=stream, stderr=subprocess.STDOUT, env=os.environ | {"CUDA_VISIBLE_DEVICES": gpu} | threads
                ).returncode
            ok = status == 0 and fold_state(root, dataset, repeat, scheme) == "done"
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
    print(f"{len(manifest)} prediction files in {manifest_path(scheme)}; {len(failed)} failed")
    for dataset, repeat in failed:
        print(f"  FAILED {dataset} repeat {repeat}: see {predictions_file(scheme, dataset, repeat).with_suffix('.log')}")
    return not failed and not untrained


if __name__ == "__main__":
    predict_fold(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), *sys.argv[4:5])
