"""Shared pieces of the latency study: paths, the methods of Tables 3-5, the CPU budget of a
run (threads, pinned cores, no GPU), process memory, and a description of the platform.

Imported by every script in latency/. It imports only the standard library, psutil and
gwtsfm.config, so that the memory of a timed run is not inflated by this module.
"""

from __future__ import annotations

import os
import platform
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gwtsfm.config import DATA, PAPER_MODELS, RESULTS  # noqa: E402

BUNDLE = DATA / "latency"          # what prepare.py fixes in advance (not in git, like data/)
OUT = RESULTS / "latency"          # runs.jsonl, logs and the tables (not in git, like results/)

TSFM = list(PAPER_MODELS)          # the nine frozen models, by key

# The rows of the three main result tables, by method key, in the order of the paper.
TABLES = {
    3: dict(task="Task 1: damage classification on GW-TCW", decision="one signal (x and -x)",
            methods=TSFM + ["minirocket", "fft_lr", "cnn"]),
    4: dict(task="Task 2: delamination detection on NASA PCoE", decision="one measurement (252 signals)",
            methods=TSFM + ["one_minus_rho", "residual_energy", "raw", "fft"]),
    5: dict(task="Task 3: damage localisation on OGW-1", decision="one damage case, 3 frequencies (108 signals)",
            methods=TSFM + ["residual_energy"]),
}
NAMES = {**PAPER_MODELS, "minirocket": "MiniRocket + ridge", "fft_lr": "|FFT| + logistic reg.",
         "cnn": "1D-CNN", "one_minus_rho": "1 - rho", "residual_energy": "Residual energy",
         "raw": "Raw signal", "fft": "|FFT|"}

# Thread pools of numpy's BLAS, OpenMP (torch), numba (MiniRocket) and Apple's Accelerate.
THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
               "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS")


def cpu_only_env(threads: int, base: dict | None = None) -> dict:
    """Environment for a run: `threads` threads in every pool, and no GPU visible to torch."""
    env = dict(os.environ if base is None else base)
    env.update({v: str(threads) for v in THREAD_VARS})
    env["CUDA_VISIBLE_DEVICES"] = ""      # never use a GPU, even if torch could
    env["TIREX_NO_CUDA"] = "1"            # TiRex: the CPU implementation of its recurrence
    env["PYTHONHASHSEED"] = "0"
    return env


# ------------------------------------------------------------------------------ CPU pinning
def _windows_cores() -> list[tuple[int, int, int]] | None:
    """(efficiency class, core, logical processor) of every logical processor of group 0."""
    import ctypes
    from ctypes import wintypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    n = wintypes.ULONG(0)
    k32.GetSystemCpuSetInformation(None, 0, ctypes.byref(n), None, 0)
    buf = (ctypes.c_ubyte * n.value)()
    if not k32.GetSystemCpuSetInformation(buf, n, ctypes.byref(n), None, 0):
        return None
    raw, off, out = bytes(buf), 0, []
    while off < n.value:
        size, kind = struct.unpack_from("<II", raw, off)
        if kind == 0:                     # CpuSetInformation (SYSTEM_CPU_SET_INFORMATION)
            _, group, logical, core, _, _, efficiency = struct.unpack_from("<IHBBBBB", raw, off + 8)
            if group == 0:
                out.append((efficiency, core, logical))
        off += size
    return out or None


def _linux_cores() -> list[tuple[int, int, int]] | None:
    """(speed class, core, logical cpu) from sysfs: Intel hybrid P-cores and ARM big cores first."""
    base = Path("/sys/devices/system/cpu")
    p_cores = set()
    if (base.parent / "cpu_core" / "cpus").exists():          # Intel hybrid: the performance cores
        for part in (base.parent / "cpu_core" / "cpus").read_text().strip().split(","):
            a, _, b = part.partition("-")
            p_cores |= set(range(int(a), int(b or a) + 1))
    out = []
    for d in base.glob("cpu[0-9]*"):
        try:
            core = int((d / "topology" / "core_id").read_text()) + 10000 * int(
                (d / "topology" / "physical_package_id").read_text())
        except (OSError, ValueError):
            continue
        cpu = int(d.name[3:])
        cap = int((d / "cpu_capacity").read_text()) if (d / "cpu_capacity").exists() else 0
        out.append((cap + (100000 if cpu in p_cores else 0), core, cpu))
    return out or None


def performance_cpus() -> list[int] | None:
    """One logical CPU per physical core, fastest cores first; None where pinning is unsupported.

    Pinning `threads` threads to the first `threads` of these keeps each run on distinct
    performance cores (no hyper-threading siblings, no efficiency cores while P-cores are
    free). macOS has no pinning interface, so runs there are left to the scheduler.
    """
    try:
        found = _windows_cores() if sys.platform == "win32" else (
            _linux_cores() if sys.platform.startswith("linux") else None)
    except Exception:
        return None
    if not found:
        return None
    first = {}
    for speed, core, cpu in sorted(found, key=lambda t: (-t[0], t[1], t[2])):
        first.setdefault(core, (speed, cpu))
    return [cpu for core, (speed, cpu) in sorted(first.items(), key=lambda kv: (-kv[1][0], kv[0]))]


def pick_cpus(threads: int) -> list[int] | None:
    """The logical CPUs a run with `threads` threads is pinned to (None: not pinned)."""
    cpus = performance_cpus()
    return None if cpus is None else cpus[:max(1, threads)]


# ------------------------------------------------------------------------------------ heads
def logistic_params(model) -> dict:
    """The fitted parameters of heads.logistic_regression (StandardScaler + LogisticRegression)."""
    scaler, lr = model[0], model[-1]
    return dict(mean=scaler.mean_, scale=scaler.scale_, coef=lr.coef_, intercept=lr.intercept_,
                classes=lr.classes_)


def logistic_proba(F, p: dict):
    """Class probabilities of that head from its parameters (numpy only, any environment).

    Same arithmetic as sklearn's predict_proba: standardise, linear map, then the logistic
    function (two classes) or the softmax (multinomial).
    """
    import numpy as np
    z = ((np.asarray(F, np.float64) - p["mean"]) / p["scale"]) @ p["coef"].T + p["intercept"]
    if z.shape[1] == 1:
        p1 = 1.0 / (1.0 + np.exp(-z[:, 0]))
        return np.c_[1.0 - p1, p1]
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


# ---------------------------------------------------------------------------------- memory
def rss() -> int:
    """Resident memory of this process now (bytes): working set on Windows, RSS elsewhere."""
    import psutil
    return psutil.Process().memory_info().rss


def os_peak() -> int:
    """Peak resident memory of this process so far, as counted by the operating system (bytes)."""
    if sys.platform == "win32":
        import psutil
        return psutil.Process().memory_info().peak_wset
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024      # macOS: bytes; Linux: KiB


class PeakMemory:
    """Peak resident memory of this process while a block runs.

    A thread samples the resident memory every millisecond. The operating system's own
    peak counter is read before and after: if it rose during the block, the block set a
    new lifetime peak and that exact value is used; otherwise the sampled maximum is.
    """

    def __init__(self, interval: float = 0.001):
        self.interval, self.sampled, self._stop = interval, 0, threading.Event()

    def _run(self):
        while not self._stop.is_set():
            self.sampled = max(self.sampled, rss())
            time.sleep(self.interval)

    def __enter__(self):
        self.before = os_peak()
        self.sampled = rss()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()
        self.sampled = max(self.sampled, rss())
        self.after = os_peak()
        self.peak = max(self.sampled, self.after) if self.after > self.before else self.sampled
        return False


# -------------------------------------------------------------------------------- platform
def cpu_name() -> str:
    """Marketing name of the CPU, e.g. '12th Gen Intel(R) Core(TM) i9-12950HX'."""
    try:
        if sys.platform == "win32":
            import winreg
            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        if sys.platform == "darwin":
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                                  text=True).stdout.strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith(("model name", "hardware")):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or platform.machine()


def platform_info() -> dict:
    """CPU, OS, memory and power state of this machine, stored with every run."""
    import psutil
    battery = psutil.sensors_battery() if hasattr(psutil, "sensors_battery") else None
    return dict(cpu=cpu_name(), os=platform.platform(), machine=platform.machine(),
                python=platform.python_version(), logical_cpus=os.cpu_count(),
                physical_cpus=psutil.cpu_count(logical=False),
                ram_gb=round(psutil.virtual_memory().total / 2 ** 30, 1),
                on_ac_power=None if battery is None else bool(battery.power_plugged))
