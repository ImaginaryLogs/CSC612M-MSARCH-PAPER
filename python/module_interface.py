"""!
@brief Python's one boundary to the compiled C/AVX2/CUDA modules and CUDA-Q, via ModuleConfig in / RunResultsMessage out.
@see docs/modules/module-interface.md
"""
from __future__ import annotations

import atexit
import ctypes
import importlib
import importlib.util
import pickle
import subprocess
import sys
import threading
import math
import time
from pathlib import Path
from dataclasses import dataclass, field, replace


@dataclass
class ModuleConfig:
    platform: str  ##< "scalar" | "avx2" | "cuda" | "cuda_v2" | "qaoa" | "exact_cpu" | "exact_avx2" | "exact_cuda"
    seed: int = 0
    chains: int = 1
    sweeps: int = 1000
    T0: float | None = None  ##< start temperature, energy units; required by "scalar", "avx2", "cuda" and "cuda_v2", unused by exact search
    T1: float | None = None  ##< end temperature; T0 >= T1 > 0
    trace_steps: int = 0  ##< >0 only for the cross-platform agreement check
    ## Record what happens inside the solve, for python/visualize.py (off for timed runs):
    ## "scalar" adds extra["energy_trace"] (chains x sweeps x [current, best so far]);
    ## "qaoa" adds extra["history"] (<H> per circuit evaluation) and extra["top_samples"].
    ## "avx2", "cuda" and "cuda_v2" refuse it; exact search ignores it.
    record_process: bool = False
    # "qaoa" only (include/qaoa/solver.hpp QaoaConfig); None = the C++ default.
    qaoa_p: int | None = None  ##< circuit depth (layers), default 1
    qaoa_penalty_mult: float | None = None  ##< penalty A as a multiple of the proven bound, > 1; default 1.1
    shots: int | None = None  ##< final samples, default 8192
    ## Sub-QUBO decomposition (include/qaoa/decomposition.hpp): qubits per sub-circuit. None or 0
    ## solves the whole instance in one circuit; m < n keeps the current team plus m - k other
    ## drugs per round, starting from the greedy team, and never makes the team worse.
    qaoa_window: int | None = None
    qaoa_rounds: int | None = None  ##< upper bound on decomposition rounds, default 20
    ## First team of the decomposition: "greedy" (default) or "random". The greedy team is
    ## often already optimal on small instances; "random" shows what QAOA itself contributes.
    qaoa_start: str | None = None
    ## Ablation: "qaoa" (default) or "exact" -- solve every decomposition window by
    ## enumeration instead of a circuit, to separate the decomposition's effect from QAOA's.
    qaoa_inner: str | None = None
    qaoa_patience: int | None = None
    ## Circuit: "standard" (X mixer, penalty QUBO) or "xy" (Dicke-state start + ring XY mixer
    ## on the unpenalized QUBO: every shot picks exactly k drugs).
    qaoa_ansatz: str | None = None
    ## Widest single circuit allowed (default 26: 2^26 fp32 amplitudes = 512 MiB). The state
    ## needs 8 bytes x 2^n: 28 -> 2 GiB, 30 -> 8 GiB, 31 -> 16 GiB, 32 -> 32 GiB of GPU memory.
    qaoa_max_qubits: int | None = None
    ## Decomposition search (defaults reproduce the original loop):
    qaoa_restarts: int | None = None  ##< independent runs, best kept (later ones from random teams); default 1
    qaoa_kicks: int | None = None  ##< iterated local search: perturb the best team this many times when stuck; default 0
    qaoa_kick_size: int | None = None  ##< team members swapped out per kick; default 2
    qaoa_window_rule: str | None = None  ##< non-impact outsiders: "random" (default) or "rotate" through all
    qaoa_impact: str | None = None  ##< impact ranking: "join" (default, g_j) or "swap" (best single swap)  ##< decomposition: stop after this many rounds without improvement, default 3


@dataclass
class RunResultsMessage:
    """!
    @brief What comes back from one solver run, whatever module produced it.
    @see docs/modules/module-interface.md
    """
    instance_id: str
    platform: str
    seed: int
    chains: int
    sweeps: int
    best: list[int]
    e_solver: float
    e_judge: float = math.nan
    valid: bool = False
    n: int = 0  ##< drugs in the instance (0 = not recorded, as in records written before this field)
    k: int = 0  ##< team size
    ties: int = 0
    t_kernel: float = 0.0
    t_h2d: float = 0.0
    t_d2h: float = 0.0
    proposals: int = 0
    accepts: int = 0
    extra: dict = field(default_factory=dict)


## Which compiled extension implements each platform. Platforms not listed here have
#  no native module.
_NATIVE_MODULES = {"exact_cpu": "module_1", "exact_avx2": "module_1_avx", "scalar": "module_2",
                   "avx2": "module_2_avx", "qaoa": "module_3_qaoa", "exact_cuda": "module_4_cuda",
                   "cuda": "module_4_cuda", "cuda_v2": "module_4_cuda"}

## Other names accepted for a platform. "cuda_warp" is what an earlier warp-per-chain
#  kernel was called (the runs saved in data/cuda_sa_runs.jsonl use it). A run asked for
#  under an alias is solved, and recorded, under the platform's own name.
_PLATFORM_ALIASES = {"cuda_warp": "cuda_v2"}


def _preload_cudaq(name: str) -> None:
    """!
    @brief Loads a CUDA-Q module's plugin libraries with RTLD_GLOBAL before it is imported.
    @param name Extension module name; only modules with a "<name>.preload" sidecar are affected.

    Python imports extensions with RTLD_LOCAL, but CUDA-Q finds its platform and simulator
    plugins by looking up their symbols globally, so without this the import aborts with
    "Could not load the requested plugin". The sidecar (written by src/qaoa/CMakeLists.txt)
    lists one library path per line. Only ever called inside the isolated worker process.
    @see docs/setup/cuda-q.md
    """
    sidecar = Path(__file__).with_name(f"{name}.preload")
    if not sidecar.exists():
        return
    for line in sidecar.read_text().splitlines():
        if line.strip():
            ctypes.CDLL(line.strip(), mode=ctypes.RTLD_GLOBAL)


class _IsolatedModule:
    """!
    @brief Proxy for an extension that must not share this process: m.f(...) runs f in a
           dedicated, long-lived worker process (python/_isolated_worker.py) and returns
           its (pickled) result. Exceptions raised in the worker are re-raised here.

    CUDA-Q is built against LLVM's libc++, the other modules against GCC's libstdc++, and
    CUDA-Q's plugins only load when made global (see _preload_cudaq()). Once they are
    global, a C++ exception thrown by a GCC-built module aborts the interpreter, so
    module_3_qaoa lives in its own process. The worker is started once and reused, so
    CUDA initialisation is paid once; solver timings are taken inside C++ and exclude the
    process hop. The worker is a plain script, not multiprocessing, so it never re-runs
    the caller's __main__.
    """

    def __init__(self, name: str):
        self.__name__ = name
        self._lock = threading.Lock()
        worker = Path(__file__).with_name("_isolated_worker.py")
        self._proc = subprocess.Popen([sys.executable, str(worker), name],
                                      stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        try:
            self._attrs = set(self._request(None, (), {}))
        except BaseException:
            self.close()
            raise

    def _request(self, attr, args, kwargs):
        with self._lock:
            if self._proc.poll() is not None:
                raise BrokenWorker(f"{self.__name__} worker exited (code {self._proc.returncode})")
            try:
                pickle.dump((attr, args, kwargs), self._proc.stdin)
                self._proc.stdin.flush()
                status, value = pickle.load(self._proc.stdout)
            except (EOFError, BrokenPipeError, pickle.UnpicklingError) as exc:
                code = self._proc.wait()
                raise BrokenWorker(f"{self.__name__} worker died (code {code}); "
                                   "its error output is above") from exc
        if status == "err":
            raise value
        return value

    def __getattr__(self, attr: str):
        if attr.startswith("_") or attr not in self._attrs:
            raise AttributeError(f"{self.__name__} has no attribute {attr!r}")
        return lambda *args, **kwargs: self._request(attr, args, kwargs)

    def rss_bytes(self) -> int:
        """!@brief The worker's resident memory in bytes (0 if it has exited)."""
        return self._status_bytes("VmRSS:")

    def peak_rss_bytes(self) -> int:
        """!@brief The worker's peak resident memory so far in bytes (0 if unknown)."""
        return self._status_bytes("VmHWM:")

    def _status_bytes(self, field_name: str) -> int:
        try:
            with open(f"/proc/{self._proc.pid}/status") as f:
                for line in f:
                    if line.startswith(field_name):
                        return int(line.split()[1]) * 1024
        except OSError:
            pass
        return 0

    def close(self) -> None:
        if self._proc.poll() is None:
            self._proc.stdin.close()
            try:
                self._proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._proc.kill()


class BrokenWorker(RuntimeError):
    """!@brief The isolated worker process exited or crashed."""


## Extensions that run out of process (see _IsolatedModule), and their live proxies.
_ISOLATED_MODULES = {"module_3_qaoa"}
_isolated: dict[str, _IsolatedModule] = {}


def recycle_isolated_workers(max_rss_bytes: int) -> list[str]:
    """!
    @brief Closes every isolated worker whose resident memory exceeds max_rss_bytes; the
           next call to its module starts a fresh one.

    CUDA-Q's runtime keeps memory from each circuit evaluation (about 60 MB per decomposed
    n = 16 solve), so a long-lived module_3_qaoa worker grows until the OOM killer takes
    it. Long benchmarks call this between runs. Results do not depend on which process
    ran them: every run is seeded.
    @return Names of the modules whose workers were closed.
    """
    closed = []
    for name, proxy in list(_isolated.items()):
        if proxy.rss_bytes() > max_rss_bytes:
            proxy.close()
            del _isolated[name]
            closed.append(name)
    return closed


def _native_module(platform: str):
    """!
    @brief Imports the pybind11 extension that implements a platform.
    @param platform Which backend is wanted, e.g. "exact_cpu" or "scalar".
    @return The native extension module (or, for CUDA-Q, a proxy with the same calls).
    @see docs/modules/module-interface.md
    """
    name = _NATIVE_MODULES.get(platform)
    if name is None:
        raise NotImplementedError(f"platform {platform!r} has no native module yet")
    try:
        if name in _ISOLATED_MODULES:
            if name not in _isolated:
                if importlib.util.find_spec(name) is None:
                    raise ImportError(f"No module named {name!r}")
                _isolated[name] = _IsolatedModule(name)
                atexit.register(_isolated[name].close)
            return _isolated[name]
        return importlib.import_module(name)
    except (ImportError, BrokenWorker) as exc:
        raise NotImplementedError(
            f"{name} (the pybind11 extension for {platform!r}) is not built or cannot load "
            f"({exc}) -- run "
            "scripts/build_native.sh, which compiles it and copies it next to "
            "python/main.py"
        ) from exc


def run_module(instance, config: ModuleConfig) -> RunResultsMessage:
    """!
    @brief Dispatches one solver run to the native extension that implements the platform.
    @param instance Problem instance to solve (combo.instance.Instance).
    @param config Which platform to run and with what settings.
    @return The run's result, with timings and provenance filled in.
    @see docs/modules/module-interface.md
    """
    t_start = time.perf_counter()

    if config.platform in _PLATFORM_ALIASES:
        config = replace(config, platform=_PLATFORM_ALIASES[config.platform])
    native = _native_module(config.platform)
    if not hasattr(native, "solve"):  # module_3_qaoa is only a CUDA-Q load test so far
        raise NotImplementedError(f"{native.__name__} has no solve() yet")
    result = native.solve(instance, config)

    t_total = time.perf_counter() - t_start
    extra = {"t_total": t_total}
    extra.update(result.get("extra", {}))  # backend diagnostics, e.g. QAOA's valid_share
    if "trace" in result:  # only when config.trace_steps > 0; nested lists keep it JSON-safe
        extra["trace"] = result["trace"].tolist()
    if "energy_trace" in result:  # only when config.record_process (platform "scalar")
        extra["energy_trace"] = result["energy_trace"].tolist()
    return RunResultsMessage(
        instance_id=instance.id,
        platform=config.platform,
        seed=config.seed,
        chains=config.chains,
        sweeps=config.sweeps,
        best=sorted(result["best"]),
        e_solver=result["e_solver"],
        n=instance.n,
        k=instance.k,
        ties=result.get("ties", 0),
        t_kernel=result.get("t_kernel", 0.0),
        t_h2d=result.get("t_h2d", 0.0),
        t_d2h=result.get("t_d2h", 0.0),
        proposals=result.get("proposals", 0),
        accepts=result.get("accepts", 0),
        extra=extra,
    )
