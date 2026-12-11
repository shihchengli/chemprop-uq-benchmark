"""Training of the benchmark models with Chemprop, keeping the trained models.

One job trains one model: a dataset, a repeat and a model name. Each job

1. reads the fold file of its dataset and repeat (the training and validation
   molecules only; the molecules held back for calibration and testing are
   never given to Chemprop),
2. runs ``chemprop train`` with a seed derived from the job's name, and
3. records what was done in ``job.json`` next to the saved model.

Jobs that already have a ``job.json`` are skipped, so an interrupted run can be
restarted with the same command. Jobs run in parallel, a fixed number per GPU.

A dataset that mixes species gives the model its 0/1 species columns as extra
input features (``--descriptors-columns``), switching off Chemprop's scaling
of them. The same columns must be given when the model is used for prediction.

Training on a GPU is not reproducible bit for bit, which is why the models
themselves are kept: later stages use these files and never retrain.
"""

import hashlib
import json
import os
import queue
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yaml

from .clean import species_columns, verify_processed
from .config import load_config
from .download import sha256_of, verify
from .split import SPLIT_REPORT, SPLITS_DIR, load_split_parameters

TRAINING_CONFIG = Path("config") / "training.yaml"
RUNS_DIR = Path("runs")
MANIFEST = Path("data") / "reports" / "training_manifest.csv"
MODEL_FILE = Path("model_0") / "best.pt"


@dataclass(frozen=True)
class Job:
    """One model to train."""

    dataset: str
    repeat: int
    model: str  # e.g. "ensemble_3", "mve", "quantile_0.1"
    task: str
    options: tuple[tuple[str, str], ...]

    @property
    def name(self) -> str:
        return f"{self.dataset}/repeat_{self.repeat}/{self.model}"

    @property
    def seed(self) -> int:
        """A seed that depends only on the job's name."""
        return int(hashlib.sha256(self.name.encode()).hexdigest()[:8], 16) % 2**31


def load_training(root: Path) -> dict:
    """Read ``config/training.yaml`` under the repository root."""
    with open(root / TRAINING_CONFIG) as file:
        return yaml.safe_load(file)


def subset_roles(repeat: int, n_subsets: int) -> dict[int, str]:
    """Return the role of every subset in a repeat: ``held_back``, ``val`` or ``train``."""
    if not 0 <= 2 * repeat + 1 < n_subsets:
        raise ValueError(f"repeat {repeat} needs subsets {2 * repeat} and {2 * repeat + 1} of {n_subsets}")
    roles = dict.fromkeys(range(n_subsets), "train")
    roles[2 * repeat] = roles[2 * repeat + 1] = "held_back"
    roles[(2 * repeat + 2) % n_subsets] = "val"
    return roles


def model_variants(training: dict) -> list[tuple[str, str, dict]]:
    """Return (model name, task, options) for every model trained per dataset and repeat."""
    variants = []
    for method, spec in training["methods"].items():
        options = dict(spec.get("options", {}))
        if "members" in spec:
            variants += [(f"{method}_{member}", spec["task"], options) for member in range(spec["members"])]
        elif "alphas" in spec:
            variants += [(f"{method}_{alpha}", spec["task"], options | {"alpha": alpha}) for alpha in spec["alphas"]]
        else:
            variants.append((method, spec["task"], options))
    return variants


def list_jobs(root: Path, datasets: list[str] | None = None, repeats: list[int] | None = None) -> list[Job]:
    """Return every job of the named datasets and repeats (default: all)."""
    training = load_training(root)
    config = load_config(root)["datasets"]
    split = [name for name, spec in config.items() if spec.get("split", True)]
    unknown = sorted(set(datasets or []) - set(split))
    if unknown:
        raise ValueError(f"not trained by this stage: {', '.join(unknown)}")
    common = training.get("chemprop_options", {}) | {"epochs": training["epochs"]}
    return [
        Job(dataset, repeat, model, task, tuple((key, str(value)) for key, value in (common | options).items()))
        for dataset in datasets or split
        for repeat in (range(training["repeats"]) if repeats is None else repeats)
        for model, task, options in model_variants(training)
    ]


def fold_frame(molecules: pd.DataFrame, split: pd.DataFrame, repeat: int, n_subsets: int) -> pd.DataFrame:
    """Return the training and validation molecules of a repeat, with a ``split`` column."""
    roles = split.set_index("id")["subset"].map(subset_roles(repeat, n_subsets))
    frame = molecules.assign(split=molecules["id"].map(roles))
    if frame["split"].isna().any():
        raise ValueError("some molecules have no subset")
    return frame[frame["split"] != "held_back"].reset_index(drop=True)


def write_fold(root: Path, dataset: str, repeat: int) -> Path:
    """Write the fold file of a dataset and repeat, after verifying its inputs."""
    recorded = pd.read_csv(root / SPLIT_REPORT).set_index("dataset")["sha256"]
    split_path = root / SPLITS_DIR / f"{dataset}.csv"
    verify(split_path, recorded[dataset])
    fold = fold_frame(
        pd.read_csv(verify_processed(root, dataset)),
        pd.read_csv(split_path),
        repeat,
        load_split_parameters(root)["n_subsets"],
    )
    path = root / RUNS_DIR / dataset / f"repeat_{repeat}" / "fold.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    fold.to_csv(path, index=False, lineterminator="\n")
    return path


def chemprop_command(
    job: Job, fold: Path, targets: list[str], output: Path, features: list[str] | None = None
) -> list[str]:
    """Return the ``chemprop train`` command of a job.

    ``features`` are columns of the fold file given to the model as extra inputs.
    """
    command = [
        str(Path(sys.executable).with_name("chemprop")), "train",
        "--data-path", str(fold),
        "--smiles-columns", "smiles",
        "--target-columns", *targets,
        "--splits-column", "split",
        "--task-type", job.task,
        "--pytorch-seed", str(job.seed),
        "--output-dir", str(output),
        "--accelerator", "gpu",
        "--devices", "1",
        "--remove-checkpoints",
    ]  # fmt: skip
    if features:
        command += ["--descriptors-columns", *features, "--no-descriptor-scaling"]
    for key, value in job.options:
        command += [f"--{key}", value]
    return command


def run_job(root: Path, job: Job, gpu: str) -> str:
    """Train one model on one GPU. Return ``done``, ``skipped`` or ``FAILED``."""
    output = root / RUNS_DIR / job.name
    record = output / "job.json"
    if record.exists():
        return "skipped"
    fold = root / RUNS_DIR / job.dataset / f"repeat_{job.repeat}" / "fold.csv"
    spec = load_config(root)["datasets"][job.dataset]
    command = chemprop_command(job, fold, list(spec["targets"]), output, species_columns(spec))
    output.mkdir(parents=True, exist_ok=True)
    started = time.time()
    with open(output / "train.log", "w") as log:
        environment = os.environ | {"CUDA_VISIBLE_DEVICES": gpu}
        status = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=environment).returncode
    model = output / MODEL_FILE
    if status != 0 or not model.exists():
        return "FAILED"
    from importlib.metadata import version

    record.write_text(
        json.dumps(
            {
                "job": job.name,
                "task": job.task,
                "seed": job.seed,
                "command": [str(Path(part).relative_to(root)) if part.startswith(str(root)) else part for part in command],
                "chemprop": version("chemprop"),
                "torch": version("torch"),
                "fold_sha256": sha256_of(fold),
                "model": str(MODEL_FILE),
                "model_sha256": sha256_of(model),
                "seconds": round(time.time() - started),
            },
            indent=2,
        )
        + "\n"
    )
    return "done"


def write_manifest(root: Path) -> pd.DataFrame:
    """List every finished job in ``data/reports/training_manifest.csv``."""
    rows = []
    for record in sorted((root / RUNS_DIR).glob("*/repeat_*/*/job.json")):
        job = json.loads(record.read_text())
        dataset, repeat, model = job["job"].split("/")
        rows.append(
            {
                "dataset": dataset,
                "repeat": int(repeat.removeprefix("repeat_")),
                "model": model,
                "seed": job["seed"],
                "chemprop": job["chemprop"],
                "torch": job["torch"],
                "seconds": job["seconds"],
                "fold_sha256": job["fold_sha256"],
                "model_sha256": job["model_sha256"],
            }
        )
    order = {name: position for position, name in enumerate(load_config(root)["datasets"])}
    manifest = pd.DataFrame(rows)
    if len(manifest):
        manifest = manifest.sort_values(
            ["dataset", "repeat", "model"], key=lambda column: column.map(order) if column.name == "dataset" else column
        )
        path = root / MANIFEST
        path.parent.mkdir(parents=True, exist_ok=True)
        manifest.to_csv(path, index=False, lineterminator="\n")
    return manifest


def train_all(
    root: Path,
    datasets: list[str] | None = None,
    repeats: list[int] | None = None,
    gpus: list[str] | None = None,
    per_gpu: int = 1,
    dry_run: bool = False,
) -> bool:
    """Train every job of the named datasets and repeats. Return True if none failed."""
    jobs = list_jobs(root, datasets, repeats)
    pending = [job for job in jobs if not (root / RUNS_DIR / job.name / "job.json").exists()]
    print(f"{len(jobs)} jobs, {len(jobs) - len(pending)} already done, {len(pending)} to run")
    if dry_run:
        for job in pending:
            print(f"  {job.name}  ({job.task}, seed {job.seed})")
        return True
    for dataset, repeat in sorted({(job.dataset, job.repeat) for job in pending}):
        write_fold(root, dataset, repeat)

    waiting: queue.Queue[Job] = queue.Queue()
    for job in pending:
        waiting.put(job)
    failed, lock = [], threading.Lock()

    def worker(gpu: str) -> None:
        while True:
            try:
                job = waiting.get_nowait()
            except queue.Empty:
                return
            started = time.time()
            result = run_job(root, job, gpu)
            with lock:
                print(f"{job.name}: {result} (GPU {gpu}, {time.time() - started:.0f} s)", flush=True)
                if result == "FAILED":
                    failed.append(job.name)

    workers = [threading.Thread(target=worker, args=(gpu,)) for gpu in gpus or ["0"] for _ in range(per_gpu)]
    for thread in workers:
        thread.start()
    for thread in workers:
        thread.join()
    manifest = write_manifest(root)
    print(f"{len(manifest)} models in {MANIFEST}; {len(failed)} failed")
    for name in failed:
        print(f"  FAILED: {name} (see {RUNS_DIR / name / 'train.log'})")
    return not failed
