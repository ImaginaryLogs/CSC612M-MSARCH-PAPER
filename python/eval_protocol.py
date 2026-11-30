"""!
@brief The measuring tools of the evaluation (evaluation.tex): the timing method, the
temperature settings, the machine record, and peak process memory.
@see docs/modules/evaluation.md
"""
from __future__ import annotations

import json
import math
import os
import platform
import shutil
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from data_collectors import Instance, synthetic_instance
from module_interface import ModuleConfig, RunResultsMessage, run_module

REPO_ROOT = Path(__file__).resolve().parent.parent

## The proposal's timing method: this many untimed warm-up runs, then this many timed ones.
WARMUPS = 2
RUNS = 10


# ---- the timing method -----------------------------------------------------------------

def times_of(result: RunResultsMessage) -> dict[str, float]:
    """!
    @brief The times of one run, in seconds, each reported separately.
    kernel: the solver alone (CPU: steady_clock around the core call; GPU: CUDA events).
    copies: GPU copies to and from the device (CUDA events; 0 on the CPU).
    solve: the whole solver call. The GPU annealers measure it directly, including host
    setup and allocation; exact_cuda has no such timer, so it is kernel + copies.
    total: the module call as Python sees it, including converting the instance.
    """
    copies = result.t_h2d + result.t_d2h
    solve = result.extra.get("t_solve_wall")
    if solve is None:
        solve = result.t_kernel + copies
    return {"kernel": result.t_kernel, "copies": copies, "solve": float(solve),
            "total": float(result.extra.get("t_total", solve))}


def spread(values: list[float]) -> dict[str, float]:
    """!@brief Median and quartiles (linear interpolation) of repeated timings."""
    q1, median, q3 = (float(v) for v in np.percentile(values, [25, 50, 75]))
    return {"median": median, "q1": q1, "q3": q3, "iqr": q3 - q1}


## How long wake_gpu() keeps the GPU busy.
GPU_WAKE_SECONDS = 0.5


def wake_gpu(seconds: float = GPU_WAKE_SECONDS) -> None:
    """!
    @brief Keeps the GPU busy for `seconds` so its clocks are at full speed. After idling
           (while the CPU is timed, say), this PC's GPU drops its memory clock to 405 MHz,
           and the proposal's two warm-ups of a millisecond-sized run are too short to
           bring it back: exact search at n = 512 then timed 35% slower.
    """
    work = synthetic_instance(128, 5, seed=0)
    started = time.perf_counter()
    while time.perf_counter() - started < seconds:
        run_module(work, ModuleConfig(platform="exact_cuda"))  # about 30 ms each


def measure(instance: Instance, config: ModuleConfig, warmups: int = WARMUPS,
            runs: int = RUNS, run=run_module, wake=None) -> tuple[dict, list[RunResultsMessage]]:
    """!
    @brief Times one (instance, platform, settings) the way the proposal says: `warmups`
           untimed runs, then `runs` timed ones, all with the same seed.
    @param wake Called once before the warm-ups (wake_gpu for the GPU platforms).
    @return A summary (median and quartiles of each time, throughput from the median
            solve and kernel times, and whether every run gave the same answer) and the
            timed runs' results.
    """
    if runs < 1 or warmups < 0:
        raise ValueError("need runs >= 1 and warmups >= 0")
    if wake is not None:
        wake()
    for _ in range(warmups):
        run(instance, config)
    results = [run(instance, config) for _ in range(runs)]
    first = results[0]
    stats = {name: spread([times_of(r)[name] for r in results]) for name in times_of(first)}
    summary = {
        "instance_id": instance.id, "n": instance.n, "k": instance.k,
        "platform": config.platform, "chains": config.chains, "sweeps": config.sweeps,
        "runs": runs, "warmups": warmups, "proposals": first.proposals,
        "accept_rate": (first.accepts / first.proposals
                        if first.proposals and not config.platform.startswith("exact") else math.nan),
        "same_answer_every_run": all(sorted(r.best) == sorted(first.best) and r.e_solver == first.e_solver
                                     for r in results),
    }
    for name, values in stats.items():
        for key, value in values.items():
            summary[f"{name}_{key}"] = value
    for name in ("solve", "kernel"):
        t = stats[name]["median"]
        summary[f"msteps_per_s_{name}"] = first.proposals / t / 1e6 if t > 0 else math.nan
    return summary, results


def record(result: RunResultsMessage) -> dict:
    """!@brief A run as a JSON-ready dict, with its end-to-end solve time as a column."""
    row = asdict(result)
    row["extra"] = {key: value for key, value in row["extra"].items() if key not in ("trace", "energy_trace")}
    row["t_end_to_end"] = times_of(result)["solve"]
    return row


# ---- CPU speed at other chain counts ----------------------------------------------------

def fit_setup(chains_a: int, t_a: float, chains_b: int, t_b: float) -> tuple[float, float]:
    """!
    @brief Splits a CPU solve time into the setup done once (building lambda*P, O(n^2)) and
           the time per chain: t = setup + chains * per_chain, from two chain counts. The
           CPU runs chains one after another, so the time is linear in their number.
    @return (setup seconds, seconds per chain).
    """
    if chains_a == chains_b:
        raise ValueError("two different chain counts are needed")
    per_chain = (t_b - t_a) / (chains_b - chains_a)
    return max(0.0, t_a - chains_a * per_chain), per_chain


def rate_at(setup: float, per_chain: float, chains: int, proposals_per_chain: int) -> float:
    """!@brief Million proposals per second a CPU solve reaches with `chains` chains."""
    return chains * proposals_per_chain / (setup + chains * per_chain) / 1e6


# ---- temperatures (classical_solvers.tex, "Temperatures and stopping") -----------------

def uphill_deltas(instance: Instance, samples: int = 20000, seed: int = 0) -> np.ndarray:
    """!
    @brief The energy changes of the uphill swaps among `samples` random swaps from random
           teams -- the same delta the solvers compute, g_j - g_i - lambda*P_ij.
    """
    n, k = instance.n, instance.k
    if not 0 < k < n:
        raise ValueError("calibration needs 0 < k < n")
    rng = np.random.default_rng(seed)
    # k + 1 different drugs per sample: draw them all at once, then redraw any sample
    # with a repeat. Every column is a random drug, so column 0 is a random member.
    picks = rng.integers(n, size=(samples, k + 1))
    while True:
        ordered = np.sort(picks, axis=1)
        repeated = (ordered[:, 1:] == ordered[:, :-1]).any(axis=1)
        if not repeated.any():
            break
        picks[repeated] = rng.integers(n, size=(int(repeated.sum()), k + 1))
    team, j = picks[:, :k], picks[:, k]
    i = team[:, 0]
    w = np.asarray(instance.w, dtype=np.float64)
    P = np.asarray(instance.P, dtype=np.float64)
    to_team_j = P[j[:, None], team].sum(axis=1)
    to_team_i = P[i[:, None], team].sum(axis=1)
    delta = w[i] - w[j] + instance.lam * (to_team_j - P[j, i] - to_team_i)
    return delta[delta > 0]


def temperature_for(deltas: np.ndarray, accept: float) -> float:
    """!
    @brief The temperature at which the mean acceptance probability exp(-delta / T) of the
           uphill swaps `deltas` equals `accept` (bisection on log T).
    """
    if not 0 < accept < 1:
        raise ValueError("accept must be in (0, 1)")
    if deltas.size == 0:
        return 1.0  # no uphill swap exists, so the temperature changes nothing
    low, high = 1e-12, 1e12
    for _ in range(200):
        mid = math.sqrt(low * high)
        if np.exp(-deltas / mid).mean() > accept:
            high = mid
        else:
            low = mid
    return math.sqrt(low * high)


def calibrate_temperatures(instance: Instance, start_accept: float = 0.8,
                           end_accept: float = 0.001, seed: int = 0) -> tuple[float, float]:
    """!
    @brief T0 and T1 as the proposal sets them: about 80% of uphill swaps accepted at the
           start and 0.1% at the end, measured on random swaps from random teams.
    """
    deltas = uphill_deltas(instance, seed=seed)
    t0 = temperature_for(deltas, start_accept)
    t1 = temperature_for(deltas, end_accept)
    return t0, min(t1, t0)


# ---- problems ----------------------------------------------------------------------------

## Seed of the synthetic "large" instances (evaluation.tex, family "Large (speed)").
PROBLEM_SEED = 2026


def large_problem(n: int, k: int, lam: float = 1.0) -> Instance:
    """!@brief A "Large (speed)" instance: random, clearly labeled synthetic, lambda = 1."""
    return synthetic_instance(n, k, lam, seed=PROBLEM_SEED)


def sweeps_for(n: int, proposals_per_chain: int) -> int:
    """!@brief Sweeps so each chain proposes about proposals_per_chain swaps (at least 20)."""
    return max(20, proposals_per_chain // n)


# ---- the machine -------------------------------------------------------------------------

def _command(args: list[str]) -> str:
    try:
        return subprocess.run(args, capture_output=True, encoding="utf-8", errors="replace",
                              timeout=60, cwd=REPO_ROOT).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


def in_wsl() -> bool:
    """!@brief True on Linux running inside the Windows Subsystem for Linux."""
    return sys.platform.startswith("linux") and "microsoft" in platform.release().lower()


def _git() -> str:
    """!@brief git, or, in WSL on a checkout on a Windows drive, Windows' git.exe: it
       understands that checkout's line-ending settings and a worktree's Windows paths."""
    if in_wsl() and str(REPO_ROOT).startswith("/mnt/") and shutil.which("git.exe"):
        return "git.exe"
    return "git"


def _power_plan(program: str) -> str:
    """!@brief The name of Windows' active power plan, from `program` (powercfg)."""
    plan = _command([program, "/getactivescheme"])
    return plan.split("(", 1)[1].rstrip(")") if "(" in plan else plan


def _linux_machine() -> dict:
    """!@brief The CPU's name from /proc/cpuinfo; in WSL also Windows' power plan, which
       still sets the CPU's clocks."""
    info = {}
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                info["cpu"] = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    if in_wsl():
        info["wsl"] = True
        if shutil.which("powercfg.exe"):
            info["cpu_power_plan"] = _power_plan("powercfg.exe")
    return info


def gpu_state() -> dict[str, str]:
    """!@brief nvidia-smi's view of the GPU now, or {} without one."""
    fields = ["name", "driver_version", "memory.total", "clocks.max.sm", "clocks.max.memory",
              "clocks.current.sm", "clocks.current.memory", "pstate", "utilization.gpu"]
    out = _command(["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader"])
    if not out:
        return {}
    return dict(zip(fields, (v.strip() for v in out.splitlines()[0].split(","))))


def machine_info() -> dict:
    """!@brief The hardware and settings a timing run depends on."""
    info = {"os": platform.platform(), "python": sys.version.split()[0],
            "cpu": platform.processor(), "logical_cpus": os.cpu_count(), "gpu": gpu_state(),
            "git_commit": _command([_git(), "rev-parse", "--short", "HEAD"]),
            "uncommitted_changes": bool(_command([_git(), "status", "--porcelain", "--untracked-files=no"]))}
    if sys.platform.startswith("linux"):
        info.update(_linux_machine())
    if sys.platform == "win32":
        cpu = _command(["powershell", "-NoProfile", "-Command",
                        "Get-CimInstance Win32_Processor | Select-Object -First 1 Name,MaxClockSpeed,"
                        "CurrentClockSpeed | ConvertTo-Json -Compress"])
        try:
            data = json.loads(cpu)
            info.update(cpu=data["Name"].strip(), cpu_max_mhz=data["MaxClockSpeed"],
                        cpu_current_mhz=data["CurrentClockSpeed"])
        except (ValueError, KeyError):
            pass
        info["cpu_power_plan"] = _power_plan("powercfg")
    return info


def _kernel32():
    import ctypes
    from ctypes import wintypes
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentThread.restype = wintypes.HANDLE
    kernel32.SetThreadAffinityMask.argtypes = [wintypes.HANDLE, ctypes.c_size_t]
    kernel32.SetThreadAffinityMask.restype = ctypes.c_size_t
    kernel32.GetThreadPriority.argtypes = [wintypes.HANDLE]
    kernel32.SetThreadPriority.argtypes = [wintypes.HANDLE, ctypes.c_int]
    return kernel32


def pin_timing_thread() -> tuple[str, tuple | None]:
    """!
    @brief Keeps this thread on logical CPU 0 (a performance core on this PC's hybrid CPU)
           at a raised priority, as sa_cuda_bench does, so CPU timings don't hop cores.
    @return What was done, for the report, and what restore_thread() needs to undo it.
    """
    if sys.platform.startswith("linux"):
        allowed = os.sched_getaffinity(0)  # 0: this thread
        cpu = min(allowed)
        os.sched_setaffinity(0, {cpu})
        virtual = " (a WSL virtual CPU; Windows decides which core runs it)" if in_wsl() else ""
        return f"Timing thread pinned to logical CPU {cpu}{virtual}, priority unchanged", ("linux", allowed)
    if sys.platform != "win32":
        return "Timing thread not pinned (Linux and Windows only)", None
    kernel32 = _kernel32()
    thread = kernel32.GetCurrentThread()
    priority = kernel32.GetThreadPriority(thread)
    previous = kernel32.SetThreadAffinityMask(thread, 1)  # 0 if it failed
    raised = kernel32.SetThreadPriority(thread, 2) != 0  # THREAD_PRIORITY_HIGHEST
    note = (f"Timing thread {'pinned to logical CPU 0' if previous else 'not pinned'}, "
            f"priority {'highest' if raised else 'unchanged'}")
    return note, (previous, priority)


def restore_thread(saved: tuple | None) -> None:
    """!@brief Undoes pin_timing_thread()."""
    if saved is None:
        return
    if saved[0] == "linux":
        os.sched_setaffinity(0, saved[1])
        return
    previous, priority = saved
    kernel32 = _kernel32()
    thread = kernel32.GetCurrentThread()
    if previous:
        kernel32.SetThreadAffinityMask(thread, previous)
    kernel32.SetThreadPriority(thread, priority)


def process_peak_bytes() -> dict[str, int]:
    """!
    @brief This process's peak memory so far, as the operating system counts it:
           working set (RAM in use) and, on Windows, committed private memory.
    """
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                        ("PeakPagefileUsage", ctypes.c_size_t)]

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        if not psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            raise ctypes.WinError(ctypes.get_last_error())
        return {"working_set": counters.PeakWorkingSetSize, "commit": counters.PeakPagefileUsage}
    if sys.platform.startswith("linux"):
        # VmHWM, not getrusage()'s ru_maxrss: Linux keeps ru_maxrss across exec, so a
        # fresh worker would start with its parent's peak.
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmHWM:"):
                return {"working_set": int(line.split()[1]) * 1024, "commit": 0}
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    return {"working_set": peak, "commit": 0}


# ---- peak memory in a fresh process ---------------------------------------------------------

def save_arrays(instance: Instance, directory: Path) -> Path:
    """!@brief Saves w and P for the memory workers, once per n; returns the folder."""
    folder = Path(directory) / f"n{instance.n}"
    if not (folder / "P.npy").exists():
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / "w.npy", instance.w)
        np.save(folder / "P.npy", instance.P)
    return folder


def memory_worker(spec: dict) -> dict:
    """!
    @brief Runs one solve and reports its memory. Meant for a fresh process, so the
           operating system's peak and the GPU driver's free-memory drop belong to it.
    @param spec {"n", "k", "platform", "chains", "sweeps", "T0", "T1", "seed"} (for "qaoa",
           "settings": ModuleConfig's qaoa_* fields, instead of chains to T1), and
           "arrays", a folder from save_arrays(). Loading w and P from it, rather than
           generating them, keeps the process's peak below what the solver needs; without
           it the instance is generated, whose temporary arrays can hide the solver's.
    @return The solver's own figures (mem_*), and how much the process's peak working set
            and commit grew during the solve. For the GPU platforms that growth includes
            the CUDA runtime, which starts with the first solve. For "qaoa", which runs in
            CUDA-Q's own worker process, the circuit's qubits and how much that worker's
            peak grew.
    """
    from module_interface import _native_module

    if "arrays" in spec:
        folder = Path(spec["arrays"])
        instance = Instance(id=f"synthetic_n{spec['n']}_k{spec['k']}_seed{PROBLEM_SEED}",
                            n=spec["n"], k=spec["k"], lam=1.0,
                            w=np.load(folder / "w.npy"), P=np.load(folder / "P.npy"))
    else:
        instance = large_problem(spec["n"], spec["k"])
    module = _native_module(spec["platform"])  # loading the module is not part of the solve
    if spec["platform"] == "qaoa":
        before = module.peak_rss_bytes()
        result = run_module(instance, ModuleConfig(platform="qaoa", seed=spec.get("seed", 1),
                                                   **spec.get("settings", {})))
        return {"qubits": result.extra["qubits"], "worker_peak_growth": module.peak_rss_bytes() - before}
    before = process_peak_bytes()
    result = run_module(instance, ModuleConfig(
        platform=spec["platform"], seed=spec.get("seed", 0), chains=spec["chains"],
        sweeps=spec["sweeps"], T0=spec.get("T0"), T1=spec.get("T1")))
    after = process_peak_bytes()
    row = {key: value for key, value in result.extra.items() if key.startswith("mem_")}
    if "shared_bytes_per_block" in result.extra:
        row["shared_bytes_per_block"] = result.extra["shared_bytes_per_block"]
    row["process_working_set_growth"] = after["working_set"] - before["working_set"]
    row["process_commit_growth"] = after["commit"] - before["commit"]
    return row


def memory_in_subprocess(spec: dict) -> dict:
    """!@brief memory_worker(spec) in a fresh Python process."""
    out = subprocess.run([sys.executable, str(Path(__file__)), json.dumps(spec)],
                         capture_output=True, text=True, timeout=1800)
    if out.returncode != 0:
        raise RuntimeError(f"memory worker failed for {spec}: {out.stderr.strip()[-2000:]}")
    return json.loads(out.stdout.strip().splitlines()[-1])


if __name__ == "__main__":  # the memory worker: python eval_protocol.py '<json spec>'
    print(json.dumps(memory_worker(json.loads(sys.argv[1]))))
