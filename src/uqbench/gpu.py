"""Sharing of the GPUs among jobs that run at the same time.

Jobs started independently (by Snakemake, each as its own process) take one
slot each: one of ``jobs_per_gpu`` places on one of the ``gpus`` listed in
``config/machine.yaml``. A slot is a lock on a file, held for as long as the
job runs and released by the operating system when the process ends, however
it ends. A job that finds no free slot waits for one.
"""

import fcntl
import os
import time
from contextlib import contextmanager
from pathlib import Path

import yaml

MACHINE_CONFIG = Path("config") / "machine.yaml"
SLOTS_DIR = Path("runs") / ".gpu_slots"
# One thread per job: by default every job starts a thread per CPU core,
# which overloads the machine when many jobs run at once.
ONE_THREAD = {name: "1" for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")}


def slots(root: Path) -> list[tuple[str, int]]:
    """Return the slots as (GPU, place), ordered so that jobs spread over the GPUs."""
    with open(root / MACHINE_CONFIG) as file:
        machine = yaml.safe_load(file)
    return [(str(gpu), place) for place in range(machine["jobs_per_gpu"]) for gpu in machine["gpus"]]


@contextmanager
def gpu_slot(root: Path, wait: float = 5.0):
    """Hold a free slot, waiting for one if necessary, and give the number of its GPU."""
    directory = root / SLOTS_DIR
    directory.mkdir(parents=True, exist_ok=True)
    while True:
        for gpu, place in slots(root):
            lock = os.open(directory / f"gpu{gpu}_{place}.lock", os.O_CREAT | os.O_RDWR)
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                os.close(lock)
                continue
            try:
                yield gpu
            finally:
                os.close(lock)
            return
        time.sleep(wait)
