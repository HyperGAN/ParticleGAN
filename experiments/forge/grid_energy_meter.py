"""Direct board-counter readings and process-activity audit for the grid experiment."""

import ctypes
import math
import os
import threading
import time
from itertools import pairwise

from .energy import EnergyMonitor

BOARD = "NVIDIA RTX A6000"


class Unavailable(RuntimeError):
    """The meter or board cannot supply a valid physical cohort."""


class _Process(ctypes.Structure):
    _fields_ = [
        ("pid", ctypes.c_uint),
        ("memory", ctypes.c_ulonglong),
        ("instance", ctypes.c_uint),
        ("compute_instance", ctypes.c_uint),
    ]


class _Util(ctypes.Structure):
    _fields_ = [
        ("pid", ctypes.c_uint),
        ("timestamp", ctypes.c_ulonglong),
        ("sm", ctypes.c_uint),
        ("mem", ctypes.c_uint),
        ("enc", ctypes.c_uint),
        ("dec", ctypes.c_uint),
    ]


class BoardCounter(EnergyMonitor):
    def __init__(self, uuid):
        super().__init__(uuid)
        if not self.available or self.device_name() != BOARD:
            raise Unavailable(f"requires a direct NVML counter on {BOARD}")
        self.uuid = uuid
        self.pid = os.getpid()
        self.cursor = time.time_ns() // 1000
        self.samples = []
        self.error = None
        self.stop_signal = threading.Event()

    def _call(self, name, *args, allow_no_samples=False):
        try:
            status = getattr(self._nvml, name)(self._handle, *args)
        except AttributeError as error:
            raise Unavailable(f"missing NVML function {name}") from error
        if status and not (allow_no_samples and status == 6):  # NVML_ERROR_NOT_FOUND
            raise Unavailable(f"{name} failed with NVML status {status}")
        return status

    def _processes(self, engine):
        rows = (_Process * 128)()
        count = ctypes.c_uint(len(rows))
        self._call(
            f"nvmlDeviceGet{engine}RunningProcesses_v3", ctypes.byref(count), rows
        )
        return {str(row.pid): int(row.memory) for row in rows[: count.value]}

    def poll(self):
        # NVML reports only processes with recorded activity after the supplied timestamp.
        samples = (_Util * 256)()
        count = ctypes.c_uint(len(samples))
        status = self._call(
            "nvmlDeviceGetProcessUtilization",
            samples,
            ctypes.byref(count),
            ctypes.c_ulonglong(self.cursor),
            allow_no_samples=True,
        )
        active = set()
        for row in [] if status else samples[: count.value]:
            self.cursor = max(self.cursor, row.timestamp)
            if any((row.sm, row.mem, row.enc, row.dec)):
                active.add(int(row.pid))
        display = ctypes.c_uint()
        self._call("nvmlDeviceGetDisplayActive", ctypes.byref(display))
        rates = self.gpu_utilization()
        if rates is None:
            raise Unavailable("missing device utilization")
        row = {
            "seconds": time.monotonic(),
            "compute": self._processes("Compute"),
            "graphics": self._processes("Graphics"),
            "active": sorted(active),
            "display_active": int(display.value),
            "gpu_utilization": rates[0],
        }
        self.samples.append(row)
        check_processes(row, self.pid, self.samples[0]["graphics"])
        return row

    def reading(self):
        mj = ctypes.c_ulonglong()
        self._call("nvmlDeviceGetTotalEnergyConsumption", ctypes.byref(mj))
        return {"seconds": time.monotonic(), "millijoules": mj.value}

    def idle(self):
        # Wait for initialization-related utilization samples to age out of NVML.
        limit = time.monotonic() + 10
        quiet = []
        while time.monotonic() < limit:
            row = self.poll()
            if row["gpu_utilization"] == 0 and not row["active"]:
                quiet.append(self.reading())
                if quiet[-1]["seconds"] - quiet[0]["seconds"] >= 2:
                    return [quiet[0], quiet[-1]]
            else:
                quiet.clear()
            time.sleep(0.2)
        raise Unavailable("could not observe two continuous idle seconds")

    def __enter__(self):
        def observe():
            try:
                while not self.stop_signal.wait(0.2):
                    self.poll()
            except (Unavailable, OSError, ValueError, TypeError) as exc:
                self.error = str(exc)

        self.thread = threading.Thread(target=observe, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, exc_type, *unused):
        if exc_type is None:
            time.sleep(
                1.4
            )  # query the delayed per-process engine sample after the last reading
        self.stop_signal.set()
        self.thread.join()
        if exc_type is None:
            if self.error:
                raise Unavailable(self.error)
            self.poll()


def check_processes(row, pid, graphics):
    if (
        row["display_active"] != 0
        or set(row["compute"]) - {str(pid)}
        or set(row["active"]) - {pid}
        or row["graphics"] != graphics
        or any(memory > 8 * 1024**2 for memory in row["graphics"].values())
    ):
        raise Unavailable("foreign process or active display on the measured board")


def audit(trace, steps):
    if (
        trace["backend"] != "nvmlDeviceGetTotalEnergyConsumption"
        or trace["gpu_name"] != BOARD
    ):
        raise Unavailable("board or direct counter backend differs")
    if (
        not trace["gpu_uuid"].startswith("GPU-")
        or trace["gpu_uuid"] != trace["cuda_uuid"]
        or not trace["driver"]
        or not trace["pytorch"]
        or not trace["cuda"]
        or trace["pid"] <= 0
    ):
        raise Unavailable("missing matching CUDA/NVML identity or runtime")
    idle_start, idle_end = trace["idle"]
    start = trace["start"]
    points = trace["checkpoints"]
    if [p["step"] for p in points] != steps:
        raise ValueError("incomplete scheduled energy readings")
    readings = [idle_start, idle_end, start, *points]
    if any(
        type(r["millijoules"]) is not int
        or r["millijoules"] < 0
        or not math.isfinite(r["seconds"])
        for r in readings
    ):
        raise ValueError("invalid counter or time reading")
    for a, b in pairwise(readings):
        if b["seconds"] <= a["seconds"] or b["millijoules"] < a["millijoules"]:
            raise ValueError("clock or raw counter regressed")
    idle_duration = idle_end["seconds"] - idle_start["seconds"]
    idle_w = (idle_end["millijoules"] - idle_start["millijoules"]) / (
        1000 * idle_duration
    )
    if idle_duration < 2 or idle_w <= 0:
        raise Unavailable("missing direct idle baseline")
    samples = trace["occupancy"]
    if (
        not samples
        or samples[0]["seconds"] > idle_start["seconds"]
        or samples[-1]["seconds"] < points[-1]["seconds"] + 1
        or any(not 0 < b["seconds"] - a["seconds"] <= 2 for a, b in pairwise(samples))
    ):
        raise Unavailable("incomplete board occupancy sampling window")
    for sample in samples:
        check_processes(sample, trace["pid"], samples[0]["graphics"])
        if idle_start["seconds"] <= sample["seconds"] <= idle_end["seconds"] and (
            sample["gpu_utilization"] or sample["active"]
        ):
            raise Unavailable("activity during idle baseline")
    if not any(
        trace["pid"] in row["active"] and str(trace["pid"]) in row["compute"]
        for row in samples
        if row["seconds"] >= start["seconds"]
    ):
        raise Unavailable("no observed activity for the measured worker")
    if any(
        b["millijoules"] <= a["millijoules"] for a, b in zip([start, *points], points)
    ):
        raise Unavailable("counter did not advance over a trained interval")
    return idle_w
