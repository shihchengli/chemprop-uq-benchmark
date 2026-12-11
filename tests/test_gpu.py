"""Sharing of GPU slots among independent jobs."""

import threading

from uqbench.gpu import gpu_slot, slots


def machine(root, gpus, jobs_per_gpu):
    (root / "config").mkdir()
    (root / "config" / "machine.yaml").write_text(f"gpus: {gpus}\njobs_per_gpu: {jobs_per_gpu}\n")


def test_slots_spread_over_the_gpus_first(tmp_path):
    machine(tmp_path, [3, 5], 2)
    assert slots(tmp_path) == [("3", 0), ("5", 0), ("3", 1), ("5", 1)]


def test_slots_are_exclusive_and_freed(tmp_path):
    machine(tmp_path, [0, 1], 1)
    with gpu_slot(tmp_path) as first, gpu_slot(tmp_path) as second:
        assert {first, second} == {"0", "1"}
        got = []
        waiter = threading.Thread(target=lambda: got.append(gpu_slot(tmp_path, wait=0.05).__enter__()))
        waiter.start()
        waiter.join(0.3)
        assert waiter.is_alive() and not got  # no free slot: the third job waits
    waiter.join(5)
    assert got and got[0] in {"0", "1"}  # and gets one when the others end
