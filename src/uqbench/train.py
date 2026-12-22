"""Training of the benchmark models with Chemprop, keeping the trained models.

One job trains one model: a split scheme, a dataset, a repeat and a model
name. Each job

1. reads the fold file of its dataset and repeat (the training and validation
   molecules only; the molecules held back for calibration and testing are
   never given to Chemprop),
2. runs ``chemprop train`` with a seed derived from the job's name, and
3. records what was done in ``job.json`` next to the saved model.

Jobs that already have a ``job.json`` are skipped, so an interrupted run can be
restarted with the same command. A finished job whose record no longer matches
the present configuration or data (its command or its fold file changed) is
stale: it is reported and nothing is trained until it has been removed. Jobs
run in parallel, a fixed number per GPU.

A dataset that mixes species gives the model its 0/1 species columns as extra
input features (``--descriptors-columns``), switching off Chemprop's scaling
of them. The same columns must be given when the model is used for prediction.

The seed of a job depends on its dataset, repeat and model, not on its scheme:
the models of the two schemes start from the same random numbers and differ
only by the molecules they are trained on.

Training on a GPU is not reproducible bit for bit, which is why the models
themselves are kept: later stages use these files and never retrain.
"""

import hashlib
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yaml

from .clean import species_columns, verify_processed
from .config import load_config, partitioned
from .download import sha256_of, verify
from .reports import read_rows
from .scenarios import SCHEME as CONTROLLED
from .scenarios import fold_texts, load_scenarios, scenario_spec
from .split import DEFAULT_SCHEME, load_split_parameters, scheme_reports_dir, split_report_dir, splits_dir

TRAINING_CONFIG = Path("config") / "training.yaml"
RUNS_DIR = Path("runs")
# One thread per job: by default every job starts a thread per CPU core,
# which overloads the machine when many jobs run at once.
ONE_THREAD = {name: "1" for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")}
MODEL_FILE = Path("model_0") / "best.pt"
# Losses defined in uqbench.v1 (named here so that this module does not import Chemprop).
OWN_LOSSES = {"evidential-v1"}


@dataclass(frozen=True)
class Job:
    """One model to train."""

    dataset: str
    repeat: int
    model: str  # e.g. "ensemble_3", "mve", "quantile_0.1"
    task: str
    options: tuple[tuple[str, str], ...]
    scheme: str = DEFAULT_SCHEME

    @property
    def name(self) -> str:
        return f"{self.dataset}/repeat_{self.repeat}/{self.model}"

    @property
    def path(self) -> Path:
        """The directory of the job's model, under ``runs``."""
        return RUNS_DIR / self.scheme / self.name

    @property
    def seed(self) -> int:
        """A seed that depends only on the job's name."""
        return int(hashlib.sha256(self.name.encode()).hexdigest()[:8], 16) % 2**31


def manifest_path(scheme: str) -> Path:
    """The list of the finished models of a scheme."""
    return scheme_reports_dir(scheme) / "training_manifest.csv"


def fold_dir(scheme: str, dataset: str, repeat: int) -> Path:
    """The directory of a repeat of a dataset, under ``runs``: its fold files and its models."""
    return RUNS_DIR / scheme / dataset / f"repeat_{repeat}"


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


def calibration_size(data_points: int) -> int:
    """The size of a calibration set: half of the two held-back subsets, about a tenth of the data points."""
    return data_points // 10


def usable_alphas(spec: dict, data_points: int | None) -> list[float]:
    """Return the levels of a method trained for a dataset with this many data points (all if None).

    A level is kept if at least ``min_outside`` molecules of a calibration set
    are expected on each side of its conformal quantile, or if it is listed
    under ``always``.
    """
    if data_points is None:
        return list(spec["alphas"])
    n = calibration_size(data_points)
    minimum = spec.get("min_outside", 0)
    always = set(spec.get("always", []))
    return [alpha for alpha in spec["alphas"] if alpha in always or min(alpha, 1 - alpha) * (n + 1) >= minimum]


def dataset_training(training: dict, dataset: str) -> dict:
    """Return the training configuration with the settings of one dataset applied.

    ``datasets`` of the configuration may give a dataset ``chemprop_options``
    (for all its models) and ``methods`` (options added to those of a method).
    The configuration itself is not changed.
    """
    own = training.get("datasets", {}).get(dataset, {})
    if "epochs" in own.get("chemprop_options", {}):
        raise ValueError(f"{dataset}: the number of epochs is the same for every dataset; set `epochs` at the top level of the configuration")
    methods = {
        method: spec | {"options": spec.get("options", {}) | own.get("methods", {}).get(method, {}).get("options", {})}
        if method in own.get("methods", {})
        else spec
        for method, spec in training["methods"].items()
    }
    unknown = sorted(set(own.get("methods", {})) - set(training["methods"]))
    if unknown:
        raise ValueError(f"{dataset}: settings for methods that are not trained: {', '.join(unknown)}")
    return training | {"chemprop_options": training.get("chemprop_options", {}) | own.get("chemprop_options", {}), "methods": methods}


def model_variants(training: dict, data_points: int | None = None) -> list[tuple[str, str, dict]]:
    """Return (model name, task, options) for every model trained per dataset and repeat.

    With ``data_points`` (of the cleaned dataset), the levels of the quantile
    models are those this dataset can support (:func:`usable_alphas`);
    without, all levels.
    """
    variants = []
    for method, spec in training["methods"].items():
        options = dict(spec.get("options", {}))
        if "members" in spec:
            variants += [(f"{method}_{member}", spec["task"], options) for member in range(spec["members"])]
        elif "alphas" in spec:
            alphas = usable_alphas(spec, data_points)
            variants += [(f"{method}_{alpha}", spec["task"], options | {"alpha": alpha}) for alpha in alphas]
        else:
            variants.append((method, spec["task"], options))
    return variants


def list_jobs(
    root: Path, datasets: list[str] | None = None, repeats: list[int] | None = None, scheme: str = DEFAULT_SCHEME
) -> list[Job]:
    """Return every job of a scheme for the named datasets and repeats (default: all).

    In the scheme ``controlled`` the datasets are the scenarios of ``config/scenarios.yaml``.
    """
    if scheme == CONTROLLED:
        return scenario_jobs(root, datasets, repeats)
    if scheme not in load_split_parameters(root)["schemes"]:
        raise ValueError(f"unknown split scheme '{scheme}'")
    training = load_training(root)
    config = load_config(root)["datasets"]
    stray = sorted(set(training.get("datasets", {})) - set(config))
    if stray:
        raise ValueError(f"settings for datasets that are not configured: {', '.join(stray)}")
    split = partitioned(config, scheme)
    unknown = sorted(set(datasets or []) - set(split))
    if unknown:
        raise ValueError(f"not trained by this stage in the scheme {scheme}: {', '.join(unknown)}")
    points = dataset_sizes(root)
    jobs = []
    for dataset in datasets or split:
        own = dataset_training(training, dataset)
        common = own["chemprop_options"] | {"epochs": training["epochs"]}
        for repeat in range(training["repeats"]) if repeats is None else repeats:
            for model, task, options in model_variants(own, points[dataset]):
                pairs = tuple((key, str(value)) for key, value in (common | options).items())
                jobs.append(Job(dataset, repeat, model, task, pairs, scheme))
    return jobs


def scenario_variants(root: Path, name: str) -> tuple[dict, list[tuple[str, str, dict]]]:
    """Return the options common to the jobs of a scenario and its (model name, task, options)."""
    settings, spec = load_scenarios(root)["training"], scenario_spec(root, name)
    methods = load_training(root)["methods"]
    chosen = {}
    for method in spec["methods"]:
        entry = dict(methods[method])
        if "alphas" in entry:
            entry |= {"alphas": settings["quantile_alphas"], "always": settings["quantile_alphas"]}
        chosen[method] = entry
    common = dict(settings.get("chemprop_options", {})) | {"epochs": settings["epochs"]}
    return common, model_variants({"methods": chosen})


def scenario_jobs(root: Path, names: list[str] | None = None, repeats: list[int] | None = None) -> list[Job]:
    """Return the jobs of the controlled scenarios (all by default): one repeat, number 0."""
    scenarios = list(load_scenarios(root)["scenarios"])
    unknown = sorted(set(names or []) - set(scenarios))
    if unknown:
        raise ValueError(f"unknown scenarios: {', '.join(unknown)}")
    if repeats is not None and 0 not in repeats:
        return []
    jobs = []
    for name in names or scenarios:
        common, variants = scenario_variants(root, name)
        for model, task, options in variants:
            pairs = tuple((key, str(value)) for key, value in (common | options).items())
            jobs.append(Job(name, 0, model, task, pairs, CONTROLLED))
    return jobs


def dataset_sizes(root: Path) -> dict[str, int]:
    """The number of data points of every cleaned dataset, from its cleanup report."""
    from .config import REPORT_DIR

    return {name: int(row["data_points"]) for name, row in read_rows(root, REPORT_DIR).items()}


def fold_frame(molecules: pd.DataFrame, split: pd.DataFrame, repeat: int, n_subsets: int) -> pd.DataFrame:
    """Return the training and validation molecules of a repeat, with a ``split`` column."""
    roles = split.set_index("id")["subset"].map(subset_roles(repeat, n_subsets))
    frame = molecules.assign(split=molecules["id"].map(roles))
    if frame["split"].isna().any():
        raise ValueError("some molecules have no subset")
    return frame[frame["split"] != "held_back"].reset_index(drop=True)


class FoldError(RuntimeError):
    """The training file of a repeat is not the one the present data and partition give."""


def write_fold(root: Path, dataset: str, repeat: int, scheme: str = DEFAULT_SCHEME) -> Path:
    """Write the fold file of a dataset and repeat in one scheme, after verifying its inputs.

    The fold file and the list of held-back molecules are records of what the
    models of the repeat were trained on. If they are there, they are compared
    with what would be written and never replaced.
    """
    path = root / fold_dir(scheme, dataset, repeat) / "fold.csv"
    if scheme == CONTROLLED:
        files = {path.with_name(name): text for name, text in fold_texts(root, dataset).items()}
    else:
        recorded = read_rows(root, split_report_dir(scheme))
        split_path = root / splits_dir(scheme) / f"{dataset}.csv"
        verify(split_path, recorded[dataset]["sha256"])
        fold = fold_frame(
            pd.read_csv(verify_processed(root, dataset)),
            pd.read_csv(split_path),
            repeat,
            load_split_parameters(root)["n_subsets"],
        )
        held_back = sorted(set(pd.read_csv(split_path)["id"]) - set(fold["id"]))
        files = {
            path: fold.to_csv(index=False, lineterminator="\n"),
            path.with_name("held_back.csv"): "id\n" + "".join(f"{name}\n" for name in held_back),
        }
    path.parent.mkdir(parents=True, exist_ok=True)
    for file, text in files.items():
        if file.exists() and file.read_text() != text:
            raise FoldError(f"{file.relative_to(root)} is not what the present data and partition give")
    for file, text in files.items():
        if not file.exists():
            partial = file.with_name(f"{file.name}.{os.getpid()}.part")
            partial.write_text(text)
            partial.replace(file)
    return path


def chemprop_command(
    job: Job, fold: Path, targets: list[str], output: Path, features: list[str] | None = None
) -> list[str]:
    """Return the ``chemprop train`` command of a job.

    ``features`` are columns of the fold file given to the model as extra inputs.
    """
    # A loss that Chemprop does not have is added by running its command line through uqbench.v1_cli.
    own_loss = dict(job.options).get("loss-function") in OWN_LOSSES
    program = [sys.executable, "-m", "uqbench.v1_cli"] if own_loss else [str(Path(sys.executable).with_name("chemprop"))]
    command = [
        *program, "train",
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


def job_plan(root: Path, job: Job) -> dict:
    """Return what defines a job: its command (paths relative to the root) and its inputs.

    The fold file must exist. Two jobs with the same plan train the same model
    from the same data, up to the randomness of the GPU.
    """
    fold = root / fold_dir(job.scheme, job.dataset, job.repeat) / "fold.csv"
    if job.scheme == CONTROLLED:
        targets, features = [scenario_spec(root, job.dataset)["target"]], []
    else:
        spec = load_config(root)["datasets"][job.dataset]
        targets, features = list(spec["targets"]), species_columns(spec)
    command = chemprop_command(job, fold, targets, root / job.path, features)
    return {
        "job": job.name,
        "task": job.task,
        "seed": job.seed,
        "options": dict(job.options),
        "targets": targets,
        "descriptors": features,  # extra input columns, in the order the model takes them
        "command": [str(Path(part).relative_to(root)) if part.startswith(str(root)) else part for part in command],
        "fold_sha256": sha256_of(fold),
    }


def job_state(root: Path, job: Job) -> str:
    """Return ``pending``, ``done`` or ``stale`` (finished with another command or fold).

    The first word of the command, the path of the program, is not compared:
    it says where the programs were installed, not what was trained.
    """
    record = root / job.path / "job.json"
    if not record.exists():
        return "pending"
    saved = json.loads(record.read_text())
    plan = job_plan(root, job)
    saved["command"], plan["command"] = (saved.get("command") or [None])[1:], plan["command"][1:]
    return "done" if all(saved.get(key) == value for key, value in plan.items()) else "stale"


def loss_settings(log: str) -> dict[str, float]:
    """Read from Chemprop's log the alpha or v_kl that the loss function really had."""
    found = re.findall(r"(?:QuantileLoss|EvidentialLoss)\([^)]*?\b(alpha|v_kl)=([0-9.eE+-]+)", log)
    return {name.replace("_", "-"): float(value) for name, value in found}


def n_targets_in_log(log: str) -> int | None:
    """Read from Chemprop's log how many targets the model was trained on."""
    found = re.search(r"Train data: mean = \[([^\]]*)\]", log)
    return len(found.group(1).split()) if found else None


def run_job(root: Path, job: Job, gpu: str) -> str:
    """Train one model on one GPU. Return ``done``, ``skipped`` or ``FAILED``."""
    output = root / job.path
    record = output / "job.json"
    if record.exists():
        return "skipped"
    plan = job_plan(root, job)
    shutil.rmtree(output, ignore_errors=True)  # leftovers of an interrupted run
    output.mkdir(parents=True)
    started = time.time()
    with open(output / "train.log", "w") as log:
        environment = os.environ | {"CUDA_VISIBLE_DEVICES": gpu} | ONE_THREAD
        # The recorded command has paths relative to the root, so it runs from there.
        status = subprocess.run(
            plan["command"], stdout=log, stderr=subprocess.STDOUT, env=environment, cwd=root
        ).returncode
    model = output / MODEL_FILE
    if status != 0 or not model.exists():
        return "FAILED"
    # Chemprop ignores some options unless others are given; check what it used.
    text = (output / "train.log").read_text()
    if n_targets_in_log(text) != len(plan["targets"]):
        # Without explicit target columns, Chemprop also takes the extra input
        # columns as targets (chemprop issue 1438).
        (output / "train.log").open("a").write(f"\nuqbench: expected {len(plan['targets'])} targets\n")
        return "FAILED"
    used = loss_settings(text)
    for name in ("alpha", "v-kl"):
        if name in plan["options"] and used.get(name) != float(plan["options"][name]):
            (output / "train.log").open("a").write(f"\nuqbench: asked for {name} {plan['options'][name]}, got {used}\n")
            return "FAILED"
    from importlib.metadata import version

    extra = {
        "chemprop": version("chemprop"),
        "torch": version("torch"),
        "model": str(MODEL_FILE),
        "model_sha256": sha256_of(model),
        "seconds": round(time.time() - started),
    }
    record.write_text(json.dumps(plan | extra, indent=2) + "\n")
    return "done"


def write_manifest(root: Path, scheme: str = DEFAULT_SCHEME) -> pd.DataFrame:
    """List the finished jobs of a scheme in ``data/reports/<scheme>/training_manifest.csv``.

    Models of jobs that are stale or no longer in the configuration are left out.
    For a job whose directory is not on this machine (the models are kept
    elsewhere), the manifest keeps the line it has, if any.
    """
    path = root / manifest_path(scheme)
    present = pd.read_csv(path, dtype=str, keep_default_na=False) if path.exists() else pd.DataFrame()
    present = {(row["dataset"], int(row["repeat"]), row["model"]): row for row in present.to_dict("records")}
    rows = []
    for job in list_jobs(root, scheme=scheme):
        if not (root / job.path).exists():
            rows += [present[key] for key in [(job.dataset, job.repeat, job.model)] if key in present]
            continue
        fold = root / fold_dir(scheme, job.dataset, job.repeat) / "fold.csv"
        if not fold.exists() or job_state(root, job) != "done":
            continue
        saved = json.loads((root / job.path / "job.json").read_text())
        rows.append(
            {
                "dataset": job.dataset,
                "repeat": job.repeat,
                "model": job.model,
                "task": job.task,
                "alpha": saved["options"].get("alpha", ""),
                "descriptors": " ".join(saved["descriptors"]),
                "seed": saved["seed"],
                "chemprop": saved["chemprop"],
                "torch": saved["torch"],
                "fold_sha256": saved["fold_sha256"],
                "model_sha256": saved["model_sha256"],
            }
        )
    columns = ["dataset", "repeat", "model", "task", "alpha", "descriptors", "seed", "chemprop", "torch",
               "fold_sha256", "model_sha256"]  # fmt: skip
    manifest = pd.DataFrame(rows, columns=columns)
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
    scheme: str = DEFAULT_SCHEME,
) -> bool:
    """Train every job of a scheme for the named datasets and repeats. Return True if none failed."""
    jobs = list_jobs(root, datasets, repeats, scheme)
    # Models that the manifest lists and that are not on this machine are kept elsewhere: they are not trained again.
    listed = root / manifest_path(scheme)
    listed = pd.read_csv(listed, dtype=str, keep_default_na=False) if listed.exists() else pd.DataFrame()
    listed = {(row["dataset"], int(row["repeat"]), row["model"]) for row in listed.to_dict("records")}
    elsewhere = [job for job in jobs if (job.dataset, job.repeat, job.model) in listed and not (root / job.path).exists()]
    jobs = [job for job in jobs if job not in elsewhere]
    if elsewhere:
        print(f"{len(elsewhere)} models are listed in {manifest_path(scheme)} and are not on this machine.")
        print("They are not trained again; get them with `uqbench results pull <location> --models`.")
    changed = []
    for dataset, repeat in sorted({(job.dataset, job.repeat) for job in jobs}):
        try:
            write_fold(root, dataset, repeat, scheme)
        except FoldError:
            changed.append(fold_dir(scheme, dataset, repeat))
    if changed:
        print(f"The training files of {len(changed)} repeats are not what the present data and partition give.")
        print("They are kept, and nothing is trained. Move these directories away to train on the present data:")
        for directory in changed:
            print(f"  {directory}")
        return False
    states = {job: job_state(root, job) for job in jobs}
    pending = [job for job in jobs if states[job] == "pending"]
    stale = [job for job in jobs if states[job] == "stale"]
    print(f"{len(jobs)} jobs, {len(jobs) - len(pending) - len(stale)} already done, {len(pending)} to run")
    if stale:
        print(f"{len(stale)} finished jobs do not match the present configuration or data. Remove them to retrain:")
        for job in stale:
            print(f"  {job.path}")
        return False
    if dry_run:
        for job in pending:
            print(f"  {job.name}  ({job.task}, seed {job.seed})")
        return True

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
                print(f"{job.path}: {result} (GPU {gpu}, {time.time() - started:.0f} s)", flush=True)
                if result == "FAILED":
                    failed.append(job.path)

    gpus = [gpu.strip() for gpu in gpus or ["0"]]
    workers = [threading.Thread(target=worker, args=(gpu,)) for gpu in gpus for _ in range(per_gpu)]
    for thread in workers:
        thread.start()
    for thread in workers:
        thread.join()
    manifest = write_manifest(root, scheme)
    print(f"{len(manifest)} models in {manifest_path(scheme)}; {len(failed)} failed")
    for path in failed:
        print(f"  FAILED: {path} (see {path / 'train.log'})")
    return not failed
