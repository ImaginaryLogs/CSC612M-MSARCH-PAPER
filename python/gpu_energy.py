"""!
@brief Energy and power measurement around a solver call: GPU power from nvidia-smi
       (sampled in the background), CPU package energy from Linux RAPL when readable.

nvidia-smi reports power, not energy, on GeForce cards, and its sensor refreshes every few
tens of milliseconds, while one GPU SA kernel can take a millisecond. measure() therefore
runs the call repeatedly for at least `min_seconds`, integrates the sampled power over that
window (trapezoid rule), and divides by the number of calls. It also samples the idle
power first, so it can report the *dynamic* energy, (P_mean - P_idle) * t, which is the
part the work itself costs.

CPU energy comes from /sys/class/powercap/intel-rapl:0/energy_uj (also present on AMD
Zen). It is root-only on most distributions; make it readable for the session with
    sudo chmod o+r /sys/class/powercap/intel-rapl:0/energy_uj
or the CPU columns are left empty.

    with PowerSampler() as ps: ...; ps.samples      # raw samples
    measure(lambda: run_module(inst, cfg))          # dict of energy and power figures
@see docs/modules/cuda-sa.md
"""
from __future__ import annotations

import shutil
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

RAPL_PATH = Path("/sys/class/powercap/intel-rapl:0/energy_uj")
RAPL_MAX_PATH = Path("/sys/class/powercap/intel-rapl:0/max_energy_range_uj")
_FIELDS = ["power", "clocks.sm", "utilization.gpu", "temperature.gpu", "memory.used"]


def on_ac_power() -> bool | None:
    """!
    @brief True on mains power, False on battery, None when the system does not say.
           Laptop GPUs and CPUs drop their clocks on battery (an RTX 3050 Ti Laptop ran the
           same SA kernel ~5x slower), so timing studies must check this.
    """
    supplies = list(Path("/sys/class/power_supply").glob("*"))
    mains = [p for p in supplies if (p / "type").exists() and (p / "type").read_text().strip() == "Mains"]
    if not mains:
        return None
    return any((p / "online").read_text().strip() == "1" for p in mains if (p / "online").exists())


def nvidia_smi_available() -> bool:
    """!@brief True when nvidia-smi is on PATH and lists at least one GPU."""
    if shutil.which("nvidia-smi") is None:
        return False
    out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True)
    return out.returncode == 0 and "GPU" in out.stdout


def _power_field() -> str:
    """!@brief "power.draw.instant" when the driver supports it (less smoothing), else "power.draw"."""
    probe = subprocess.run(["nvidia-smi", "--query-gpu=power.draw.instant", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True)
    value = probe.stdout.strip().splitlines()[0] if probe.stdout.strip() else ""
    try:
        float(value)
        return "power.draw.instant"
    except ValueError:
        return "power.draw"


def gpu_info(index: int = 0) -> dict:
    """!@brief Static GPU facts for the report: name, driver, power limit, max SM clock."""
    q = "name,driver_version,power.limit,clocks.max.sm,memory.total"
    out = subprocess.run(["nvidia-smi", "-i", str(index), f"--query-gpu={q}", "--format=csv,noheader"],
                         capture_output=True, text=True)
    parts = [p.strip() for p in out.stdout.strip().split(",")]
    keys = ["name", "driver", "power_limit", "max_sm_clock", "memory_total"]
    return dict(zip(keys, parts)) if len(parts) == len(keys) else {}


def read_rapl_uj() -> int | None:
    """!@brief CPU package energy counter in microjoules, or None if not readable."""
    try:
        return int(RAPL_PATH.read_text())
    except (OSError, ValueError):
        return None


def _rapl_delta(start: int | None, stop: int | None) -> float | None:
    """!@brief Joules between two RAPL readings, handling one counter wrap."""
    if start is None or stop is None:
        return None
    delta = stop - start
    if delta < 0:
        try:
            delta += int(RAPL_MAX_PATH.read_text())
        except (OSError, ValueError):
            return None
    return delta / 1e6


@dataclass
class PowerSampler:
    """!
    @brief Context manager: samples GPU power every `interval_ms` with `nvidia-smi -lms`
           in a background process; `samples` holds (host time s, watts, sm MHz, util %,
           temperature C, memory MiB) tuples.
    """
    index: int = 0
    interval_ms: int = 20
    samples: list = field(default_factory=list)

    def __enter__(self) -> "PowerSampler":
        fields = [_power_field()] + _FIELDS[1:]
        self._proc = subprocess.Popen(
            ["nvidia-smi", "-i", str(self.index), f"--query-gpu={','.join(fields)}",
             "--format=csv,noheader,nounits", f"-lms={self.interval_ms}"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()
        # wait for the first sample so the window is covered from its start
        deadline = time.perf_counter() + 2.0
        while not self.samples and time.perf_counter() < deadline:
            time.sleep(0.005)
        return self

    def _read(self) -> None:
        for line in self._proc.stdout:
            parts = [p.strip() for p in line.split(",")]
            try:
                values = [float(p) for p in parts]
            except ValueError:
                continue
            self.samples.append((time.perf_counter(), *values))

    def __exit__(self, *exc) -> None:
        self._proc.terminate()
        try:
            self._proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self._proc.kill()

    def window(self, t0: float, t1: float) -> list:
        """!@brief Samples taken between host times t0 and t1."""
        return [s for s in self.samples if t0 <= s[0] <= t1]


def _integrate(samples: list, t0: float, t1: float) -> tuple[float, float]:
    """!@brief (energy J, mean W) of the power samples over [t0, t1], trapezoid rule, ends held flat."""
    if not samples:
        return float("nan"), float("nan")
    pts = [(t0, samples[0][1])] + [(s[0], s[1]) for s in samples] + [(t1, samples[-1][1])]
    energy = sum((b[0] - a[0]) * (a[1] + b[1]) / 2 for a, b in zip(pts, pts[1:]))
    return energy, energy / (t1 - t0)


def idle_power(seconds: float = 3.0, settle: float = 5.0, index: int = 0) -> float:
    """!
    @brief Mean GPU power with nothing running, after `settle` seconds for the clocks to
           drop back. Measure it once, before a study, and pass it to measure(idle_w=...):
           sampled right after a heavy run, "idle" is still the boosted-clock draw.
    """
    time.sleep(settle)
    with PowerSampler(index=index) as ps:
        t0 = time.perf_counter()
        time.sleep(seconds)
        t1 = time.perf_counter()
        _, watts = _integrate(ps.window(t0, t1), t0, t1)
    return watts


def measure(fn: Callable[[], object], min_seconds: float = 2.0, idle_seconds: float = 1.0,
            index: int = 0, interval_ms: int = 20, idle_w: float | None = None) -> dict:
    """!
    @brief Runs fn() back to back for at least min_seconds and reports power and energy.
    @param fn The call to measure, e.g. lambda: run_module(inst, cfg). Its last return
           value is kept under "result".
    @param min_seconds Measurement window; fn() always runs at least once.
    @param idle_seconds Idle baseline sampled just before (skipped when idle_w is given).
    @param idle_w A baseline measured beforehand with idle_power(); preferred.
    @return runs, wall_s, gpu_idle_w, gpu_mean_w, gpu_peak_w, gpu_energy_j (whole window),
            gpu_energy_per_run_j, gpu_dynamic_energy_per_run_j, sm_clock_mhz, gpu_util_pct,
            gpu_temp_c, cpu_energy_per_run_j (None without RAPL), samples, result.
    """
    with PowerSampler(index=index, interval_ms=interval_ms) as ps:
        if idle_w is None:
            idle_start = time.perf_counter()
            time.sleep(idle_seconds)
            idle_stop = time.perf_counter()
            _, idle_w = _integrate(ps.window(idle_start, idle_stop), idle_start, idle_stop)

        runs = 0
        rapl0 = read_rapl_uj()
        start = time.perf_counter()
        result = None
        while True:
            result = fn()
            runs += 1
            if time.perf_counter() - start >= min_seconds:
                break
        stop = time.perf_counter()
        rapl1 = read_rapl_uj()
        time.sleep(2 * interval_ms / 1000)  # let the last sample land
        window = ps.window(start, stop)

    energy, mean_w = _integrate(window, start, stop)
    wall = stop - start
    cpu = _rapl_delta(rapl0, rapl1)

    def avg(col: int) -> float:
        return sum(s[col] for s in window) / len(window) if window else float("nan")

    return {
        "runs": runs,
        "wall_s": wall,
        "time_per_run_s": wall / runs,
        "gpu_idle_w": idle_w,
        "gpu_mean_w": mean_w,
        "gpu_peak_w": max((s[1] for s in window), default=float("nan")),
        "gpu_energy_j": energy,
        "gpu_energy_per_run_j": energy / runs,
        "gpu_dynamic_energy_per_run_j": max(mean_w - idle_w, 0.0) * wall / runs,
        "sm_clock_mhz": avg(2),
        "gpu_util_pct": avg(3),
        "gpu_temp_c": avg(4),
        "cpu_energy_per_run_j": None if cpu is None else cpu / runs,
        "samples": len(window),
        "result": result,
    }


if __name__ == "__main__":
    print("nvidia-smi:", nvidia_smi_available(), gpu_info())
    print("power field:", _power_field() if nvidia_smi_available() else None)
    print("RAPL readable:", read_rapl_uj() is not None)
    m = measure(lambda: time.sleep(0.05), min_seconds=1.0, idle_seconds=0.5)
    print({k: v for k, v in m.items() if k != "result"})
