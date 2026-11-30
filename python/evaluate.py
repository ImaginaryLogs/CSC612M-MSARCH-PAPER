"""!
@brief The whole evaluation pipeline (evaluation.tex), start to finish: tests, the real AD
data, cross-platform agreement, reference answers, the proposal's timing method, time to
answer, the quantum solver (QAOA, where CUDA-Q is built), peak memory, GPU hardware
counters, and one report.

    python python/evaluate.py [--mode quick|full] [--out DIR] [--ctest PATH]
                              [--skip-tests] [--nsight] [--ncu-dir DIR]

./run.sh option P (Linux, WSL) and run.bat option P (Windows) build first and then run this. Results go to
data/evaluation/<mode>-<date>/ (report.md and the CSV files behind it). It exits with 1 if
any stage failed; a skipped stage (no GPU, no cached data, no counters) is not a failure.
@see docs/modules/evaluation.md
"""
from __future__ import annotations

import argparse
import contextlib
import datetime
import importlib.util
import json
import math
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

import benchmark_analysis as ba
import data_collectors as dc
import eval_protocol as ep
import nsight_report
from module_interface import ModuleConfig, _native_module, recycle_isolated_workers, run_module
from stats_util import wilson
from validation import judge

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "data" / "evaluation"
## The launcher that builds the project here, named in messages.
RUNNER = "run.bat" if sys.platform == "win32" else "./run.sh"

SA_PLATFORMS = ["scalar", "avx2", "cuda", "cuda_v2"]
CPU_PLATFORMS = ["scalar", "avx2"]
GPU_PLATFORMS = ["cuda", "cuda_v2"]
LABEL = {"scalar": "C (scalar)", "avx2": "AVX2", "cuda": "CUDA v1", "cuda_v2": "CUDA v2",
         "exact_cpu": "exact, C++", "exact_avx2": "exact, AVX2", "exact_cuda": "exact, CUDA",
         "qaoa": "QAOA"}
## The quantum solver's single circuits, by the name in ModuleConfig.qaoa_ansatz.
QAOA_CIRCUITS = {"standard": "QAOA standard, one circuit", "xy": "QAOA XY, one circuit"}
## QAOA computes energies in double precision, the exact solvers in float.
QAOA_TOLERANCE = 1e-5
## Restart CUDA-Q's worker process past this size: it keeps some memory from every circuit.
QAOA_WORKER_LIMIT = 2 * 2**30

## Work per chain; sweeps = max(20, proposals // n) (eval_protocol.sweeps_for).
TIMING_PROPOSALS = 25600        # speed (the same sweeps as sa_cuda_bench)
TTA_PROPOSALS = 102400          # time to answer
BEST_KNOWN_PROPOSALS = 409600   # long runs for "best known" references
## Energies this close count as the same answer.
TOLERANCE = 1e-6

_FULL_SIZES = [128, 256, 512, 1024, 2048]
MODES = {
    "quick": {
        "sizes": [128, 512], "ks": [3, 5, 8],
        "cpu_chains": [1, 64], "gpu_chains": [1, 64, 4096],
        "tta_seeds": 10, "tta_cpu_chains": [1, 4, 16, 64], "tta_gpu_chains": [64, 256, 1024, 4096],
        "exact_budget_gpu": 1e10, "exact_budget_cpu": 1e9, "best_known_chains": 4096,
        "exact_cpu_timing": [(128, 3), (512, 3)],
        "exact_gpu_timing": [(128, 3), (512, 3), (128, 5)],
        "memory_gpu_chains": [1, 4096],
        # quantum: single circuits (one qubit a drug); the large problems run in windows
        "qaoa_circuits": [(12, 3), (12, 5), (16, 3), (16, 5)],
        "qaoa_seeds": 5, "qaoa_window_seeds": 3,
    },
    "full": {
        "sizes": _FULL_SIZES, "ks": [3, 5, 8],
        "cpu_chains": [1, 64], "gpu_chains": [1, 64, 512, 4096, 16384],
        "tta_seeds": 20, "tta_cpu_chains": [1, 4, 16, 64, 256],
        "tta_gpu_chains": [64, 256, 1024, 4096, 16384],
        "exact_budget_gpu": 4e11, "exact_budget_cpu": 1e9, "best_known_chains": 16384,
        "exact_cpu_timing": [(n, 3) for n in _FULL_SIZES] + [(128, 5)],
        "exact_gpu_timing": [(n, 3) for n in _FULL_SIZES] + [(128, 5), (256, 5)],
        "memory_gpu_chains": [1, 4096],
        "qaoa_circuits": [(n, k) for n in (12, 16, 20) for k in (3, 5)],
        "qaoa_seeds": 10, "qaoa_window_seeds": 5,
    },
}


def wake_for(platform: str):
    """!@brief What to call before timing `platform`: wake the GPU for the GPU platforms."""
    return ep.wake_gpu if platform in ("exact_cuda", *GPU_PLATFORMS) else None


class Skip(Exception):
    """!@brief A stage that cannot run here, with the reason."""


def log(text: str = "") -> None:
    print(text, flush=True)


def available_platforms() -> dict[str, str]:
    """!@brief Which platforms can run here: platform -> "" if available, else the reason."""
    out = {}
    for platform in ["exact_cpu", "exact_avx2", "exact_cuda", *SA_PLATFORMS, "qaoa"]:
        try:
            module = _native_module(platform)
            if platform in ("exact_cuda", *GPU_PLATFORMS) and not module.device_name():
                out[platform] = "no CUDA device"
            elif platform in ("exact_avx2", "avx2", "qaoa"):  # loading is not enough: solve something tiny
                tiny = dc.synthetic_instance(8, 2, 1.0, seed=1)
                run_module(tiny, ModuleConfig(platform=platform, chains=1, sweeps=1, T0=1.0, T1=1.0,
                                              shots=256 if platform == "qaoa" else None))
                out[platform] = ""
            else:
                out[platform] = ""
        except (NotImplementedError, RuntimeError, ValueError) as exc:
            out[platform] = str(exc)
    return out


# ---- the quantum solver --------------------------------------------------------------------

def qaoa_window_for(k: int) -> int:
    """!@brief Qubits per window: 10, or 12 for large teams (as python/summary_study.py),
    and always room for at least 4 drugs outside the team."""
    return max(12 if k >= 7 else 10, k + 4)


def same_answer(a, b) -> bool:
    """!@brief Two runs gave the same team and energy (or both found no valid team)."""
    both_none = math.isnan(a.e_solver) and math.isnan(b.e_solver)
    return sorted(a.best) == sorted(b.best) and (both_none or a.e_solver == b.e_solver)


def measure_qaoa(instance, settings: dict, seeds: int, run=run_module, warmups: int = ep.WARMUPS,
                 wake=None) -> tuple[list, bool]:
    """!
    @brief Runs qaoa the way the quantum stage times it: `warmups` untimed runs with seed 1,
           then one timed run for each seed 1..`seeds`.
    @return The timed runs, and whether the warm-ups gave seed 1's answer too (a seeded run
            must repeat).
    """
    def solve(seed: int):
        result = run(instance, ModuleConfig(platform="qaoa", seed=seed, **settings))
        recycle_isolated_workers(QAOA_WORKER_LIMIT)
        return result

    if wake is not None:
        wake()
    warm = [solve(1) for _ in range(warmups)]
    runs = [solve(seed) for seed in range(1, seeds + 1)]
    return runs, all(same_answer(w, runs[0]) for w in warm)


def qaoa_summary(instance, variant: str, label: str, runs: list, same: bool, reference: float,
                 reference_kind: str) -> dict:
    """!
    @brief One row of the quantum results: solve time (median and quartiles over the seeds),
           how often the reference energy was reached, and the time to answer that implies.
    A run with no valid team (energy NaN) counts as a miss.
    """
    times = ep.spread([ep.times_of(r)["solve"] for r in runs])
    successes = sum(r.e_solver <= reference + QAOA_TOLERANCE for r in runs)
    p = successes / len(runs)
    p_lo, p_hi = wilson(successes, len(runs))
    energies = [r.e_solver for r in runs if not math.isnan(r.e_solver)]
    row = {"variant": variant, "solver": label, "instance_id": instance.id, "n": instance.n,
           "k": instance.k, "qubits": max(r.extra.get("qubits", 0) for r in runs),
           "seeds": len(runs), "successes": successes, "p_succ": p, "p_lo": p_lo, "p_hi": p_hi,
           "solve_median": times["median"], "solve_q1": times["q1"], "solve_q3": times["q3"],
           "solve_iqr": times["iqr"], "t_answer": times["median"] * repeats_needed(p),
           "reference_energy": reference, "reference_kind": reference_kind,
           "best_energy": min(energies) if energies else math.nan,
           "runs_without_a_valid_team": len(runs) - len(energies),
           "valid_samples": float(np.median([r.extra.get("valid_share", math.nan) for r in runs])),
           "same_answer_every_run": same}
    start = runs[0].extra.get("decomposition", {}).get("start_energy")
    if start is not None:  # window mode: did the circuits improve on the greedy starting team?
        row["start_energy"] = start
        row["seeds_beating_start"] = sum(r.e_solver < start - QAOA_TOLERANCE for r in runs)
    return row


# ---- time to answer ------------------------------------------------------------------------

def repeats_needed(p_succ: float, target: float = 0.99) -> float:
    """!@brief Runs needed to see the best answer with probability `target` (inf if never)."""
    if p_succ >= 1:
        return 1.0
    if p_succ <= 0:
        return math.inf
    return float(math.ceil(math.log(1 - target) / math.log(1 - p_succ)))


def tune_time_to_answer(instance, platform: str, chain_grid: list[int], sweeps: int,
                        temperatures: tuple[float, float], reference: float, seeds: int,
                        run=run_module, warmups: int = ep.WARMUPS, wake=None):
    """!
    @brief Runs one platform at each chain count of `chain_grid` (ascending), each with
           `seeds` seeds, to find its best time to answer.
    A time to answer is at least one run, so once a setting's warm-up runs both take longer
    than the best time to answer so far, it and every larger setting are skipped.
    @param wake Called before each setting's warm-ups (eval_protocol.wake_gpu for GPUs).
    @return (the timed runs, one note per skipped setting).
    """
    t0, t1 = temperatures
    best = math.inf
    runs, skipped = [], []
    for chains in chain_grid:
        def config(seed: int) -> ModuleConfig:
            return ModuleConfig(platform=platform, seed=seed, chains=chains, sweeps=sweeps, T0=t0, T1=t1)

        if wake is not None:
            wake()
        warm = [ep.times_of(run(instance, config(100000 + i)))["solve"] for i in range(warmups)]
        if warm and min(warm) >= best:
            skipped.append({"platform": platform, "chains": chains,
                            "reason": f"one run takes {min(warm):.3g} s, longer than the best "
                                      f"time to answer so far ({best:.3g} s)"})
            break
        batch = [run(instance, config(seed)) for seed in range(1, seeds + 1)]
        runs += batch
        p = sum(r.e_solver <= reference + TOLERANCE for r in batch) / len(batch)
        t_run = float(np.median([ep.times_of(r)["solve"] for r in batch]))
        best = min(best, t_run * repeats_needed(p))
    return runs, skipped


# ---- agreement ---------------------------------------------------------------------------

def compare_runs(reference, other) -> list[str]:
    """!@brief What differs between two runs of the same settings (empty: nothing)."""
    differences = []
    if sorted(reference.best) != sorted(other.best):
        differences.append("best team")
    if abs(reference.e_solver - other.e_solver) > 1e-9:
        differences.append("energy")
    if (reference.proposals, reference.accepts) != (other.proposals, other.accepts):
        differences.append("proposal or accept count")
    if "trace" in reference.extra or "trace" in other.extra:
        if reference.extra.get("trace") != other.extra.get("trace"):
            differences.append("accept/reject decisions")
    return differences


# ---- report helpers ------------------------------------------------------------------------

def md_table(header: list[str], rows: list[list], align_right: bool = True) -> str:
    """!@brief A Markdown table; first column left-aligned, the others right-aligned."""
    def cell(value) -> str:
        return str(value).replace("|", "\\|")
    sep = ["---"] + (["---:"] if align_right else ["---"]) * (len(header) - 1)
    lines = ["| " + " | ".join(map(cell, header)) + " |", "|" + "|".join(sep) + "|"]
    lines += ["| " + " | ".join(map(cell, row)) + " |" for row in rows]
    return "\n".join(lines)


def seconds(t: float) -> str:
    if t is None or (isinstance(t, float) and (math.isnan(t))):
        return "-"
    if math.isinf(t):
        return "never"
    if t >= 100:
        return f"{t:,.0f} s"
    if t >= 1:
        return f"{t:.2f} s"
    if t >= 1e-3:
        return f"{t * 1e3:.3g} ms"
    return f"{t * 1e6:.3g} us"


def size(bytes_: float) -> str:
    if bytes_ is None or (isinstance(bytes_, float) and math.isnan(bytes_)):
        return "-"
    for unit, scale in (("GiB", 2**30), ("MiB", 2**20), ("KiB", 2**10)):
        if abs(bytes_) >= scale:
            return f"{bytes_ / scale:.3g} {unit}"
    return f"{int(bytes_)} B"


def rate(value: float) -> str:
    if value is None or math.isnan(value):
        return "-"
    return f"{value:,.0f}" if value >= 100 else f"{value:.3g}"


# ---- Nsight Compute ----------------------------------------------------------------------

if sys.platform == "win32":
    NSIGHT_SCRIPT = "scripts/profile_cuda.ps1 -Tool ncu"
    NSIGHT_HOWTO = ("In an Administrator PowerShell run: powershell -ExecutionPolicy Bypass -File "
                    "scripts\\profile_cuda.ps1 -Tool ncu  (or start this pipeline from an "
                    "Administrator window with --nsight)")
else:
    NSIGHT_SCRIPT = "scripts/profile_cuda.sh ncu"
    NSIGHT_HOWTO = "Run: scripts/profile_cuda.sh ncu  (its header says how to allow the GPU counters)"


def nsight_command(out: Path, build_dir: Path) -> list[str]:
    """!@brief The command that collects the Nsight Compute reports into `out`."""
    if sys.platform == "win32":
        return ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                str(REPO_ROOT / "scripts" / "profile_cuda.ps1"), "-Tool", "ncu", "-Out", str(out),
                "-Bench", str(build_dir / "Release" / "sa_cuda_bench.exe")]
    return ["bash", str(REPO_ROOT / "scripts" / "profile_cuda.sh"), "ncu", "--out", str(out),
            "--bench", str(build_dir / "Release" / "sa_cuda_bench")]


# ---- the pipeline ----------------------------------------------------------------------------

class Evaluation:
    def __init__(self, mode: str, out: Path, ctest: str | None, skip_tests: bool,
                 nsight: bool, ncu_dir: Path, settings: dict | None = None,
                 build_dir: Path = nsight_report.BUILD_DIR):
        self.mode = mode
        self.settings = settings or MODES[mode]
        self.out = out
        self.ctest = ctest
        self.skip_tests = skip_tests
        self.nsight = nsight
        self.ncu_dir = ncu_dir
        self.build_dir = build_dir
        self.stages: list[dict] = []
        self.platforms: dict[str, str] = {}
        self.machine: dict = {}
        self.problems: dict[tuple[int, int], dict] = {}
        self.instances: dict[tuple[int, int], object] = {}
        self.results: dict[str, object] = {}
        self.pinned = None  # what eval_protocol.restore_thread() needs
        out.mkdir(parents=True, exist_ok=True)

    # -- plumbing

    def run_stage(self, title: str, function) -> None:
        number = len(self.stages) + 1
        log(f"\n=== {number}. {title} " + "=" * max(3, 66 - len(title)))
        started = time.time()
        status, note = "PASS", ""
        try:
            note = function() or ""
        except Skip as exc:
            status, note = "SKIP", str(exc)
        except Exception as exc:  # a failed stage must not stop the rest
            status, note = "FAIL", f"{type(exc).__name__}: {exc}"
            traceback.print_exc()
        took = time.time() - started
        log(f"--- {status} ({took:.1f} s){': ' + note if note else ''}")
        self.stages.append({"stage": title, "result": status, "seconds": round(took, 1), "note": note})
        (self.out / "stages.json").write_text(json.dumps(self.stages, indent=2), encoding="utf-8")

    def sa_platforms(self) -> list[str]:
        return [p for p in SA_PLATFORMS if not self.platforms.get(p)]

    def gpu(self) -> bool:
        return not self.platforms.get("cuda_v2")

    def fits(self, platform: str, n: int) -> bool:
        return not (platform == "cuda_v2" and n > _native_module("cuda_v2").v2_max_n())

    def problem_keys(self) -> list[tuple[int, int]]:
        return [(n, k) for n in self.settings["sizes"] for k in self.settings["ks"]]

    def instance(self, n: int, k: int):
        if (n, k) not in self.instances:
            self.instances[(n, k)] = ep.large_problem(n, k)
        return self.instances[(n, k)]

    def temperatures(self, n: int, k: int) -> tuple[float, float]:
        problem = self.problems.get((n, k))
        if not problem or "T0" not in problem:
            raise RuntimeError("temperatures are missing (the calibration stage failed)")
        return problem["T0"], problem["T1"]

    def save_csv(self, name: str, rows: list[dict]) -> None:
        pd.DataFrame(rows).to_csv(self.out / name, index=False)

    # -- stages

    def stage_machine(self) -> str:
        self.machine = ep.machine_info()
        # Check the platforms before pinning: the check starts CUDA-Q's worker process, which
        # would inherit the pinning, and qaoa tunes its circuit's angles on the CPU.
        self.platforms = available_platforms()
        self.machine["timing_thread"], self.pinned = ep.pin_timing_thread()
        self.machine["platforms"] = {p: reason or "available" for p, reason in self.platforms.items()}
        (self.out / "machine.json").write_text(json.dumps(self.machine, indent=2), encoding="utf-8")
        gpu = self.machine.get("gpu", {})
        log(f"CPU: {self.machine.get('cpu')}  power plan: {self.machine.get('cpu_power_plan', '-')}")
        if gpu:
            log(f"GPU: {gpu.get('name')}  driver {gpu.get('driver_version')}  busy now: {gpu.get('utilization.gpu')}")
        log(self.machine["timing_thread"])
        for platform, reason in self.platforms.items():
            log(f"  {platform:10s} {'available' if not reason else 'NOT available: ' + reason[:90]}")
        busy = float(gpu.get("utilization.gpu", "0 %").split()[0]) if gpu else 0.0
        log("Timings are only meaningful with other programs closed.")
        if self.platforms.get("exact_cpu") or self.platforms.get("scalar"):
            raise RuntimeError(f"the C modules are not built: run {RUNNER} option 5 first")
        return f"GPU already {busy:.0f}% busy: close other programs for timing" if busy > 20 else ""

    def stage_tests(self) -> str:
        if self.skip_tests:
            raise Skip("--skip-tests")
        notes, failed = [], []
        ctest = self.ctest or shutil.which("ctest")
        if ctest and (self.build_dir / "CTestTestfile.cmake").exists():
            r = subprocess.run([ctest, "--test-dir", str(self.build_dir), "-C", "Release",
                                "--output-on-failure"], capture_output=True, text=True)
            summary = next((line.strip() for line in r.stdout.splitlines() if "tests passed" in line), "")
            log(r.stdout.strip()[-1500:] if r.returncode else f"C/CUDA tests (ctest): {summary}")
            notes.append(f"ctest: {summary or 'failed'}")
            if r.returncode:
                failed.append("ctest")
        else:
            notes.append("ctest not run (no ctest or no build)")
        command = [sys.executable, "-m", "pytest", "tests", "-q", "-p", "no:cacheprovider"]
        if importlib.util.find_spec("matplotlib") is None:
            command += ["--ignore=tests/test_visualize.py"]
            notes.append("plot tests left out (matplotlib is not installed)")
        r = subprocess.run(command, capture_output=True, text=True, cwd=REPO_ROOT)
        summary = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr.strip()[-300:]
        log(r.stdout.strip()[-3000:] if r.returncode else f"Python tests (pytest): {summary}")
        notes.append(f"pytest: {summary}")
        if r.returncode:
            failed.append("pytest")
        self.results["tests"] = notes
        if failed:
            raise RuntimeError(f"{' and '.join(failed)} failed")
        return "; ".join(notes)

    def stage_real_data(self) -> str:
        """The project's own pipeline on the real AD data: collect, build, solve, judge."""
        needed = ["ad_module.json", "interactome_string.tsv", "gene_ids_cache.json"]
        if not all((dc.RAW_DIR / name).exists() for name in needed):
            raise Skip(f"the real data is not downloaded yet ({RUNNER} option 2 fetches it)")
        import gene_ids
        import requests

        def offline(*args, **kwargs):
            raise Skip(f"the cached data is incomplete ({RUNNER} option 2 fetches it); "
                       "the evaluation never downloads")

        # Read only: no downloads, and the collectors don't rewrite the tracked source
        # manifest or the gene-id cache.
        originals = (requests.Session.request, dc.record_source, gene_ids._save_cache)
        requests.Session.request = offline
        dc.record_source = lambda *args, **kwargs: {}
        gene_ids._save_cache = lambda cache: None
        try:
            drugs = dc.collect_candidate_list()
            dc.collect_drug_targets(drugs)
            ad = [i for i in dc.collect_ad_module().values() if i]
            targets = sorted({t for d in drugs for t in d.targets})
            symbols = [s for s in (gene_ids.symbol_of(t) for t in targets) if s]
            edges = dc.collect_interactome(sorted(set(dc.CANONICAL_AD_GENES) | set(symbols)))
            rows = []
            for k in (2, 3):
                try:
                    instance = dc.build_instance(drugs, edges, ad, k, 1.0, seed=1234)
                except ValueError as exc:
                    log(f"  k={k}: {exc}")
                    continue
                exact_platform = "exact_cuda" if not self.platforms.get("exact_cuda") else "exact_cpu"
                optimum = run_module(instance, ModuleConfig(platform=exact_platform))
                t0, t1 = ep.calibrate_temperatures(instance) if 0 < k < instance.n else (1.0, 1.0)
                quantum = [] if self.platforms.get("qaoa") else ["qaoa"]
                for platform in [exact_platform, *self.sa_platforms(), *quantum]:
                    r = run_module(instance, ModuleConfig(platform=platform, seed=1234, chains=64,
                                                          sweeps=200, T0=t0, T1=t1))
                    valid = len(r.best) == instance.k and abs(judge(instance, r.best) - r.e_solver) <= 1e-3
                    names = ", ".join(sorted(next((d.name for d in drugs if d.drug_id == instance.drug_ids[i]),
                                                  instance.drug_ids[i]) for i in r.best))
                    rows.append({"instance": instance.id, "n": instance.n, "k": k, "platform": platform,
                                 "team": names, "energy": r.e_solver, "judge_agrees": valid,
                                 "optimal": r.e_solver <= optimum.e_solver + TOLERANCE})
                    log(f"  {instance.id:24s} {platform:10s} E={r.e_solver:.4f} judge "
                        f"{'agrees' if valid else 'DISAGREES'}  {names}")
        finally:
            requests.Session.request, dc.record_source, gene_ids._save_cache = originals
        if not rows:
            raise Skip("the real data gives no feasible problem")
        self.results["real_data"] = rows
        self.save_csv("real_data.csv", rows)
        wrong = [r for r in rows if not r["judge_agrees"]]
        if wrong:
            raise RuntimeError(f"the judge disagrees with {len(wrong)} result(s)")
        optimal = sum(r["optimal"] for r in rows)
        return f"{len(rows)} results, all confirmed by the judge; {optimal} reached the exact optimum"

    def stage_calibration(self) -> str:
        for n, k in self.problem_keys():
            t0, t1 = ep.calibrate_temperatures(self.instance(n, k))
            self.problems[(n, k)] = {"id": self.instance(n, k).id, "n": n, "k": k, "lambda": 1.0,
                                     "seed": ep.PROBLEM_SEED, "synthetic": True, "T0": t0, "T1": t1}
            log(f"  n={n:<5} k={k}  T0={t0:.4g}  T1={t1:.4g}")
        self.save_settings()
        return f"{len(self.problems)} synthetic problems, T0/T1 saved to settings.json"

    def save_settings(self) -> None:
        """The proposal's settings file: each problem with its temperatures and reference."""
        (self.out / "settings.json").write_text(
            json.dumps({"problems": list(self.problems.values())}, indent=2), encoding="utf-8")

    def stage_agreement(self) -> str:
        platforms = self.sa_platforms()
        if len(platforms) < 2:
            raise Skip("only one annealer is available")
        rows, mismatches = [], 0
        for n, k in self.problem_keys():
            t0, t1 = self.temperatures(n, k)
            sweeps = ep.sweeps_for(n, TIMING_PROPOSALS)
            runs = {}
            for platform in platforms:
                if not self.fits(platform, n):
                    continue
                runs[platform] = run_module(self.instance(n, k), ModuleConfig(
                    platform=platform, seed=7, chains=64, sweeps=sweeps, T0=t0, T1=t1,
                    trace_steps=min(sweeps * n, 20000)))
            reference = runs["scalar"]
            found = {p: compare_runs(reference, r) for p, r in runs.items() if p != "scalar"}
            bad = {p: d for p, d in found.items() if d}
            mismatches += len(bad)
            rows.append({"n": n, "k": k, "platforms": " ".join(runs), "decisions_compared":
                         64 * min(sweeps * n, 20000), "identical": not bad,
                         "differences": "; ".join(f"{p}: {', '.join(d)}" for p, d in bad.items())})
            log(f"  n={n:<5} k={k}  {' = '.join(runs)}: {'identical' if not bad else 'DIFFERENT ' + str(bad)}")
        exact_rows = []
        others = [p for p in ("exact_avx2", "exact_cuda") if not self.platforms.get(p)]
        if others and not self.platforms.get("exact_cpu"):
            compared = " ".join(["exact_cpu", *others])
            for n, k in [(n, 3) for n in self.settings["sizes"] if math.comb(n, 3) <= 3e7]:
                a = run_module(self.instance(n, k), ModuleConfig(platform="exact_cpu"))
                different = []
                for platform in others:
                    b = run_module(self.instance(n, k), ModuleConfig(platform=platform))
                    if not (a.best == b.best and a.e_solver == b.e_solver and a.ties == b.ties):
                        different.append(platform)
                mismatches += bool(different)
                exact_rows.append({"n": n, "k": k, "platforms": compared, "identical": not different})
                log(f"  n={n:<5} k={k}  {compared.replace(' ', ' = ')}: "
                    f"{'identical' if not different else 'DIFFERENT: ' + ', '.join(different)}")
        self.results["agreement"] = rows + exact_rows
        self.save_csv("agreement.csv", rows + exact_rows)
        if mismatches:
            raise RuntimeError(f"{mismatches} disagreement(s)")
        return f"{len(rows) + len(exact_rows)} comparisons, all identical"

    def stage_references(self) -> str:
        counts = {"exact": 0, "best known": 0}
        for n, k in self.problem_keys():
            instance = self.instance(n, k)
            teams = math.comb(n, k)
            exact = None
            if not self.platforms.get("exact_cuda") and teams <= self.settings["exact_budget_gpu"]:
                exact = "exact_cuda"
            elif teams <= self.settings["exact_budget_cpu"]:
                exact = "exact_cpu"
            started = time.time()
            if exact:
                r = run_module(instance, ModuleConfig(platform=exact))
                kind, how = "exact", exact
                energy, team = r.e_solver, sorted(r.best)
            else:
                t0, t1 = self.temperatures(n, k)
                sweeps = ep.sweeps_for(n, BEST_KNOWN_PROPOSALS)
                platform = next(p for p in ["cuda_v2", "cuda", "avx2", "scalar"]
                                if p in self.sa_platforms() and self.fits(p, n))
                chains = self.settings["best_known_chains"] if platform in GPU_PLATFORMS else 64
                runs = [run_module(instance, ModuleConfig(platform=platform, seed=seed, chains=chains,
                                                          sweeps=sweeps, T0=t0, T1=t1))
                        for seed in (900001, 900002)]
                r = min(runs, key=lambda x: x.e_solver)
                kind, how = "best known", f"2 runs of {platform}, {chains} chains x {sweeps} sweeps"
                energy, team = r.e_solver, sorted(r.best)
            took = time.time() - started
            counts[kind] += 1
            self.problems[(n, k)].update(reference_energy=energy, reference_team=team,
                                         reference_kind=kind, reference_method=how,
                                         reference_seconds=round(took, 3), teams=teams)
            log(f"  n={n:<5} k={k}  {kind:10s} E={energy:.6f}  ({how}, {took:.1f} s)")
        self.save_settings()
        return f"{counts['exact']} exact, {counts['best known']} best known"

    def stage_exact_timing(self) -> str:
        rows = []
        for platform, keys in (("exact_cpu", self.settings["exact_cpu_timing"]),
                               ("exact_avx2", self.settings["exact_cpu_timing"]),
                               ("exact_cuda", self.settings["exact_gpu_timing"])):
            if self.platforms.get(platform):
                continue
            for n, k in keys:
                summary, _ = ep.measure(self.instance(n, k), ModuleConfig(platform=platform),
                                        wake=wake_for(platform))
                rows.append(summary)
                log(f"  {platform:10s} n={n:<5} k={k}  {seconds(summary['solve_median'])} "
                    f"[IQR {seconds(summary['solve_iqr'])}]  {rate(summary['msteps_per_s_solve'] / 1000)} G teams/s")
        if not rows:
            raise Skip("no exact solver")
        self.results["exact_timing"] = rows
        self.save_csv("exact_timing.csv", rows)
        if not all(r["same_answer_every_run"] for r in rows):
            raise RuntimeError("a repeated run changed its answer")
        return f"{len(rows)} cases, {ep.WARMUPS} warm-ups + {ep.RUNS} runs each"

    def stage_timing(self) -> str:
        rows, records = [], []
        for n, k in self.problem_keys():
            t0, t1 = self.temperatures(n, k)
            sweeps = ep.sweeps_for(n, TIMING_PROPOSALS)
            for platform in self.sa_platforms():
                if not self.fits(platform, n):
                    continue
                grid = self.settings["cpu_chains" if platform in CPU_PLATFORMS else "gpu_chains"]
                shown = []
                for chains in grid:
                    config = ModuleConfig(platform=platform, seed=2026, chains=chains, sweeps=sweeps,
                                          T0=t0, T1=t1)
                    summary, runs = ep.measure(self.instance(n, k), config, wake=wake_for(platform))
                    rows.append(summary)
                    records += [ep.record(r) for r in runs]
                    shown.append(f"{chains}: {rate(summary['msteps_per_s_solve'])}")
                log(f"  n={n:<5} k={k}  {platform:8s} Msteps/s by chains  " + "   ".join(shown))
        self.results["timing"] = rows
        self.save_csv("timing.csv", rows)
        with (self.out / "timing_runs.jsonl").open("w", encoding="utf-8") as f:
            f.writelines(json.dumps(r) + "\n" for r in records)
        unstable = [r for r in rows if not r["same_answer_every_run"]]
        if unstable:
            raise RuntimeError(f"{len(unstable)} setting(s) changed their answer between runs")
        return f"{len(rows)} settings, {ep.WARMUPS} warm-ups + {ep.RUNS} timed runs each"

    def stage_time_to_answer(self) -> str:
        records, skipped, notes = [], [], []
        for n, k in self.problem_keys():
            problem = self.problems[(n, k)]
            if "reference_energy" not in problem:
                raise RuntimeError("reference answers are missing")
            sweeps = ep.sweeps_for(n, TTA_PROPOSALS)
            found = []
            for platform in self.sa_platforms():
                if not self.fits(platform, n):
                    continue
                grid = self.settings["tta_cpu_chains" if platform in CPU_PLATFORMS else "tta_gpu_chains"]
                runs, skip = tune_time_to_answer(self.instance(n, k), platform, grid, sweeps,
                                                 self.temperatures(n, k), problem["reference_energy"],
                                                 self.settings["tta_seeds"], wake=wake_for(platform))
                found += runs
                skipped += [{"n": n, "k": k, **s} for s in skip]
            lowest = min(r.e_solver for r in found)
            if lowest < problem["reference_energy"] - TOLERANCE:
                if problem["reference_kind"] == "exact":
                    raise RuntimeError(f"n={n} k={k}: annealing found {lowest}, below the exact "
                                       f"optimum {problem['reference_energy']}")
                notes.append(f"n={n} k={k}: a run beat the best known answer; it is the new reference")
                problem.update(reference_energy=lowest, reference_method="found during time to answer")
                self.save_settings()
            for r in found:
                row = ep.record(r)
                row["extra"]["e_optimal"] = problem["reference_energy"]
                row["reference_kind"] = problem["reference_kind"]
                records.append(row)
            table = ba.time_to_answer(pd.DataFrame([r for r in records if r["instance_id"] == problem["id"]]),
                                      time_column="t_end_to_end")
            log(f"  n={n:<5} k={k} ({problem['reference_kind']}, {sweeps} sweeps)  " + "  ".join(
                f"{row.platform}: {seconds(row.t_answer)} ({row.chains} chains)" for row in table.itertuples()))
        frame = pd.DataFrame(records)
        every = ba.time_to_answer(frame, best_only=False, time_column="t_end_to_end")
        best = ba.time_to_answer(frame, time_column="t_end_to_end")
        kernel = ba.time_to_answer(frame, time_column="t_kernel")
        every.to_csv(self.out / "tta_settings.csv", index=False)
        best.to_csv(self.out / "tta.csv", index=False)
        kernel.to_csv(self.out / "tta_kernel_only.csv", index=False)
        with (self.out / "tta_runs.jsonl").open("w", encoding="utf-8") as f:
            f.writelines(json.dumps(r) + "\n" for r in records)
        self.results["tta"] = best.to_dict("records")
        self.results["tta_skipped"] = skipped
        self.results["tta_notes"] = notes
        return (f"{len(records)} runs, {self.settings['tta_seeds']} seeds per setting"
                + (f"; {len(notes)} reference(s) improved" if notes else ""))

    def stage_qaoa(self) -> str:
        reason = self.platforms.get("qaoa", "not checked")
        if reason:
            raise Skip("qaoa is not available here (it builds in WSL or Linux with CUDA-Q, "
                       f"docs/setup/cuda-q.md): {reason[:150]}")
        if not self.settings.get("qaoa_circuits") and not self.settings.get("qaoa_window_seeds"):
            raise Skip("these settings have no quantum problems")
        # CUDA-Q's worker started unpinned (stage_machine). Unpin this thread as well, so a
        # restarted worker and the memory workers started here are not pinned either.
        ep.restore_thread(self.pinned)
        self.pinned = None
        try:
            return self.run_qaoa()
        finally:
            self.pinned = ep.pin_timing_thread()[1]

    def run_qaoa(self) -> str:
        wake = None if self.platforms.get("exact_cuda") else ep.wake_gpu
        exact = "exact_cpu" if self.platforms.get("exact_cuda") else "exact_cuda"
        rows, records, memory, notes = [], [], [], []

        def add(instance, variant: str, label: str, settings: dict, seeds: int, team: list[int],
                reference: float, kind: str) -> None:
            runs, same = measure_qaoa(instance, settings, seeds, wake=wake)
            for r in runs:
                if r.best and (len(r.best) != instance.k or abs(judge(instance, r.best) - r.e_solver) > 1e-3):
                    raise RuntimeError(f"the judge disagrees with {label} on {instance.id}, seed {r.seed}")
                records.append({**ep.record(r), "variant": variant, "reference_kind": kind})
            # the reference in the judge's double precision, so the reference team counts
            reference = min(reference, judge(instance, team))
            row = qaoa_summary(instance, variant, label, runs, same, reference, kind)
            if row["best_energy"] < reference - QAOA_TOLERANCE:
                if kind == "exact":
                    raise RuntimeError(f"{label} found {row['best_energy']} on {instance.id}, below "
                                       f"the exact optimum {reference}")
                notes.append(f"n={instance.n} k={instance.k}: {label} beat the best known answer")
            rows.append(row)
            log(f"  n={instance.n:<5} k={instance.k}  {label:28s} {seconds(row['solve_median'])} "
                f"[IQR {seconds(row['solve_iqr'])}]  reached {kind}: {row['successes']}/{row['seeds']}")

        # one circuit: small problems of the same family, against their exact optimum
        for n, k in self.settings.get("qaoa_circuits", []):
            instance = self.instance(n, k)
            optimum = run_module(instance, ModuleConfig(platform=exact))
            for ansatz, label in QAOA_CIRCUITS.items():
                add(instance, ansatz, label, {"qaoa_ansatz": ansatz}, self.settings["qaoa_seeds"],
                    optimum.best, optimum.e_solver, "exact")
        # windows: the annealers' large problems and their references
        seeds = self.settings.get("qaoa_window_seeds", 0)
        for n, k in self.problem_keys() if seeds else []:
            problem = self.problems.get((n, k), {})
            if "reference_energy" not in problem:
                raise RuntimeError("reference answers are missing")
            add(self.instance(n, k), "window", "QAOA windows", {"qaoa_window": qaoa_window_for(k)},
                seeds, problem["reference_team"], problem["reference_energy"], problem["reference_kind"])

        # memory: one case per size, each in a fresh process
        cases = {}
        for n, k in self.settings.get("qaoa_circuits", []):
            cases.setdefault(("standard", n), (k, {"qaoa_ansatz": "standard"}, "QAOA, one circuit"))
        for n, k in self.problem_keys() if seeds else []:
            cases.setdefault(("window", n), (k, {"qaoa_window": qaoa_window_for(k)}, "QAOA windows"))
        for (_, n), (k, settings, label) in cases.items():
            arrays = str(ep.save_arrays(self.instance(n, k), self.out / "instances"))
            row = {"n": n, "k": k, "solver": label}
            row.update(ep.memory_in_subprocess({"n": n, "k": k, "platform": "qaoa", "settings": settings,
                                                "arrays": arrays}))
            row["state_vector_bytes"] = 8 * 2 ** row["qubits"]  # one complex float32 per basis state
            memory.append(row)
            log(f"  memory n={n:<5} {label:18s} {row['qubits']} qubits, state vector "
                f"{size(row['state_vector_bytes'])}, CUDA-Q process +{size(row['worker_peak_growth'])}")

        self.results["qaoa"] = {"rows": rows, "memory": memory, "notes": notes}
        self.save_csv("qaoa.csv", rows)
        self.save_csv("qaoa_memory.csv", memory)
        with (self.out / "qaoa_runs.jsonl").open("w", encoding="utf-8") as f:
            f.writelines(json.dumps(r) + "\n" for r in records)
        unstable = [r for r in rows if not r["same_answer_every_run"]]
        if unstable:
            raise RuntimeError(f"{len(unstable)} qaoa case(s) changed their answer between runs of one seed")
        circuits = sum(r["variant"] != "window" for r in rows)
        return (f"{circuits} single-circuit and {len(rows) - circuits} window cases, "
                f"{len(records)} timed runs")

    def stage_memory(self) -> str:
        rows = []
        for n, k in self.problem_keys():
            t0, t1 = self.temperatures(n, k)
            sweeps = ep.sweeps_for(n, TIMING_PROPOSALS)
            specs = []
            for platform in self.sa_platforms():
                if not self.fits(platform, n):
                    continue
                chains = [max(self.settings["cpu_chains"])] if platform in CPU_PLATFORMS else self.settings["memory_gpu_chains"]
                specs += [{"n": n, "k": k, "platform": platform, "chains": c, "sweeps": sweeps,
                           "T0": t0, "T1": t1} for c in chains]
            for platform, keys in (("exact_cpu", self.settings["exact_cpu_timing"]),
                                   ("exact_avx2", self.settings["exact_cpu_timing"]),
                                   ("exact_cuda", self.settings["exact_gpu_timing"])):
                if (n, k) in keys and not self.platforms.get(platform):
                    specs.append({"n": n, "k": k, "platform": platform, "chains": 1, "sweeps": 1})
            arrays = str(ep.save_arrays(self.instance(n, k), self.out / "instances"))
            for spec in specs:
                row = {key: spec[key] for key in ("n", "k", "platform", "chains", "sweeps")}
                row.update(ep.memory_in_subprocess({**spec, "arrays": arrays}))
                rows.append(row)
            log(f"  n={n:<5} k={k}  " + "  ".join(
                f"{r['platform']}@{r['chains']}: {size(r['mem_host_bytes'])}"
                + (f" + GPU {size(r['mem_device_bytes'])}" if r.get("mem_device_bytes") else "")
                for r in rows if r["n"] == n and r["k"] == k))
        self.results["memory"] = rows
        self.save_csv("memory.csv", rows)
        return f"{len(rows)} cases, each in a fresh process"

    def stage_hardware(self) -> str:
        if self.nsight:
            log("Running Nsight Compute (needs access to the GPU performance counters) ...")
            r = subprocess.run(nsight_command(self.ncu_dir, self.build_dir))
            if r.returncode:
                log("Nsight Compute did not run; using the reports already there, if any.")
        table = nsight_report.load(self.ncu_dir)
        if table.empty:
            raise Skip("no Nsight Compute reports. " + NSIGHT_HOWTO)
        self.results["hardware"] = table.to_dict("records")
        table.to_csv(self.out / "hardware_counters.csv", index=False)
        log(f"  {len(table)} reports, measured {table['measured'].min()} to {table['measured'].max()}")
        return f"{len(table)} Nsight Compute reports (measured {table['measured'].max()})"

    # -- report

    def report(self) -> str:
        m, gpu = self.machine, self.machine.get("gpu", {})
        s = self.settings
        lines = [f"# Evaluation report ({self.mode})", "",
                 f"Written by `python/evaluate.py` on {datetime.datetime.now():%Y-%m-%d %H:%M}. "
                 "The numbers behind every table are in the CSV files next to this report.", "",
                 "## Stages", "",
                 md_table(["Stage", "Result", "Time", "Notes"],
                          [[x["stage"], x["result"], f"{x['seconds']:.1f} s", x["note"]] for x in self.stages],
                          align_right=False), "",
                 "## Machine and settings", "",
                 f"- **CPU:** {m.get('cpu')}; max clock {m.get('cpu_max_mhz', '-')} MHz; Windows power plan "
                 f"\"{m.get('cpu_power_plan', '-')}\". {m.get('timing_thread', '')}. CPU solvers use one thread.",
                 f"- **GPU:** {gpu.get('name', 'none')}, driver {gpu.get('driver_version', '-')}, "
                 f"{gpu.get('memory.total', '-')}; at the start it was {gpu.get('utilization.gpu', '-')} busy.",
                 f"- **Code:** commit {m.get('git_commit', '-')}"
                 + (" with uncommitted changes" if m.get("uncommitted_changes") else "") + ".",
                 f"- **Problems:** the \"Large (speed)\" family: synthetic (labeled), n = {s['sizes']}, "
                 f"k = {s['ks']}, lambda = 1, seed {ep.PROBLEM_SEED}.",
                 "- **Temperatures:** geometric from T0 to T1, set per problem so that about 80% of uphill "
                 "swaps (random teams) are accepted at the start and 0.1% at the end (`settings.json`).",
                 f"- **Timing method:** {ep.WARMUPS} warm-up runs, then the median of {ep.RUNS} runs with the "
                 "interquartile range (IQR). CPU: steady_clock around the solver. GPU: CUDA events for the "
                 "kernels and copies; \"solver call\" is the whole native call, including host setup. Before "
                 f"each GPU setting the GPU is kept busy for {ep.GPU_WAKE_SECONDS} s: after idling it "
                 "drops its clocks, and two short warm-ups do not bring them back.",
                 f"- **Work:** speed runs use max(20, {TIMING_PROPOSALS}/n) sweeps; time to answer "
                 f"max(20, {TTA_PROPOSALS}/n). Every platform gets the same sweeps, seeds and arithmetic "
                 "(float, in the same order).", ""]
        lines += self.report_tests()
        lines += self.report_references()
        lines += self.report_exact()
        lines += self.report_speed()
        lines += self.report_tta()
        lines += self.report_qaoa()
        lines += self.report_memory()
        lines += self.report_hardware()
        lines += ["## Differences from the proposal", "",
                  "- The proposal's deterministic mode uses integers; every version here uses float with the "
                  "same operations in the same order, which also gives identical decisions (see agreement).",
                  "- With MSVC, the C \"scalar\" baseline is partly auto-vectorized; MSVC has no switch to turn "
                  "that off.",
                  "- The CPU is not timed at the GPU's largest chain counts (it would take hours); its rate "
                  "there is predicted from the setup + per-chain fit (see throughput).",
                  "- Time to answer: a chain count whose single run already takes longer than the platform's "
                  "best time to answer is not run, nor are larger ones (a time to answer is at least one run).", ""]
        path = self.out / "report.md"
        path.write_text("\n".join(lines), encoding="utf-8")
        shutil.copyfile(path, self.out.parent / f"latest-{self.mode}.md")
        return str(path)

    def report_tests(self) -> list[str]:
        lines = ["## Tests and cross-platform agreement", ""]
        lines += [f"- {note}" for note in self.results.get("tests", ["tests not run"])]
        agreement = self.results.get("agreement")
        if agreement:
            lines += ["", "Same seed, 64 chains: every annealer must make the same accept/reject decisions "
                      "(first 20,000 per chain) and return the same team, energy and counts; the exact "
                      "searches the same team, energy and tie count as exact_cpu.", "",
                      md_table(["n", "k", "Compared", "Identical"],
                               [[r["n"], r["k"], r["platforms"], "yes" if r["identical"] else "NO"]
                                for r in agreement])]
        real = self.results.get("real_data")
        if real:
            lines += ["", "## Real Alzheimer's data", "",
                      md_table(["Problem", "Platform", "Team", "Energy", "Judge agrees", "Optimal"],
                               [[r["instance"], LABEL.get(r["platform"], r["platform"]), r["team"],
                                 f"{r['energy']:.4f}", "yes" if r["judge_agrees"] else "NO",
                                 "yes" if r["optimal"] else "no"] for r in real], align_right=False)]
        return lines + [""]

    def report_references(self) -> list[str]:
        rows = [[p["n"], p["k"], f"{p['T0']:.3g}", f"{p['T1']:.3g}",
                 f"{p['reference_energy']:.6f}" if "reference_energy" in p else "-",
                 p.get("reference_kind", "-"), p.get("reference_method", "-")]
                for p in self.problems.values()]
        if not rows:
            return []
        return ["## Reference answers", "",
                "\"Exact\" is the true optimum. \"Best known\" is the best answer long annealing runs found, "
                "never called optimal.", "",
                md_table(["n", "k", "T0", "T1", "Reference energy", "Kind", "How"], rows), ""]

    def report_exact(self) -> list[str]:
        timing = self.results.get("exact_timing")
        if not timing:
            return []
        cpu = {(r["n"], r["k"]): r for r in timing if r["platform"] == "exact_cpu"}
        rows = []
        for r in timing:
            base = cpu.get((r["n"], r["k"]))
            speedup = base["solve_median"] / r["solve_median"] if base and r["platform"] != "exact_cpu" else None
            rows.append([r["n"], r["k"], LABEL[r["platform"]], f"{r['proposals']:,}",
                         seconds(r["solve_median"]), seconds(r["solve_iqr"]),
                         seconds(r["kernel_median"]),
                         rate(r["msteps_per_s_solve"] / 1000), f"{speedup:.1f}x" if speedup else "-"])
        return ["## Exact search", "",
                "Solve time: CPU the whole search; CUDA the copies plus the kernels. Both CPU searches "
                "use one thread. \"exact, AVX2\" scores four last drugs at a time and also sums part of "
                "each team's shared first k - 1 drugs only once, which exact C++ redoes for every "
                "team, so its lead is not from the vector instructions alone "
                "(docs/modules/exact-avx2.md).", "",
                md_table(["n", "k", "Solver", "Teams", "Solve (median)", "IQR", "Kernel", "G teams/s",
                          "vs exact C++"], rows), ""]

    def report_speed(self) -> list[str]:
        timing = self.results.get("timing")
        if not timing:
            return []
        df = pd.DataFrame(timing)
        platforms = [p for p in SA_PLATFORMS if p in set(df["platform"])]
        by = {(r.n, r.k, r.platform, r.chains): r for r in df.itertuples()}
        keys = sorted({(r.n, r.k) for r in df.itertuples()})
        lines = ["## Speed: latency (one chain)", "",
                 "Time of one solver call, median [IQR].", ""]
        rows = []
        for n, k in keys:
            row = [n, k]
            for p in platforms:
                r = by.get((n, k, p, 1))
                row.append(f"{seconds(r.solve_median)} [{seconds(r.solve_iqr)}]" if r else "-")
            rows.append(row)
        lines += [md_table(["n", "k", *[LABEL[p] for p in platforms]], rows), "",
                  "## Speed: throughput", "",
                  "Million proposed swaps per second, from the median solver call; for the GPU, "
                  "\"/ kernel\" is the rate of the kernels alone. Every platform is compared at the "
                  "same chain counts. A CPU solve first builds lambda*P once (O(n^2): about 30 ms at "
                  "n = 2,048), so CPU rates rise with the chain count. Where the CPU was not timed at a "
                  "count, its rate (marked ≈) comes from time = setup + chains x per-chain time, fitted "
                  "to its smallest and largest timed counts (`cpu_setup.csv`).", ""]
        cpu_fits = self.cpu_fits(df)

        def cpu_rate(n, k, p, chains) -> tuple[float, bool] | None:
            """(rate, fitted) for a CPU platform at `chains`, measured if it was timed there."""
            r = by.get((n, k, p, chains))
            if r is not None:
                return r.msteps_per_s_solve, False
            fit = cpu_fits.get((n, k, p))
            if fit is None:
                return None
            return ep.rate_at(fit["setup_s"], fit["per_chain_s"], chains, fit["proposals_per_chain"]), True

        for chains in sorted(set(df[df["platform"].isin(GPU_PLATFORMS)]["chains"]) - {1}
                             or set(df["chains"]) - {1}):
            rows = []
            for n, k in keys:
                row = [n, k]
                for p in platforms:
                    if p in CPU_PLATFORMS:
                        value = cpu_rate(n, k, p, chains)
                        row.append("-" if value is None else ("≈" if value[1] else "") + rate(value[0]))
                        continue
                    r = by.get((n, k, p, chains))
                    row.append("-" if r is None else
                               f"{rate(r.msteps_per_s_solve)} / {rate(r.msteps_per_s_kernel)}")
                rows.append(row)
            lines += [f"**{chains:,} chains**", "", md_table(["n", "k", *[LABEL[p] for p in platforms]], rows), ""]
        rows = []
        for n, k in keys:
            scalar = cpu_rate(n, k, "scalar", max(self.settings["cpu_chains"]))
            if scalar is None:
                continue
            accept = next((r.accept_rate for r in df.itertuples()
                           if (r.n, r.k, r.platform) == (n, k, "scalar") and r.chains > 1), math.nan)
            row = [n, k, f"{accept:.1%}"]
            if "avx2" in platforms:
                avx2 = cpu_rate(n, k, "avx2", max(self.settings["cpu_chains"]))
                row.append("-" if avx2 is None else f"{avx2[0] / scalar[0]:.1f}x")
            for p in platforms:
                if p not in GPU_PLATFORMS:
                    continue
                values = [r for r in df.itertuples() if (r.n, r.k, r.platform) == (n, k, p) and r.chains > 1]
                if not values:
                    row.append("-")
                    continue
                best = max(values, key=lambda r: r.msteps_per_s_solve)
                vs = []
                for cpu in ("scalar", "avx2"):
                    base = cpu_rate(n, k, cpu, best.chains)
                    vs.append("-" if base is None else f"{best.msteps_per_s_solve / base[0]:.1f}x")
                row.append(f"{' / '.join(vs)} ({best.chains:,})")
            rows.append(row)
        headers = ["n", "k", "Accept rate"]
        if "avx2" in platforms:
            headers.append(f"AVX2 vs C ({max(self.settings['cpu_chains'])} chains)")
        headers += [f"{LABEL[p]} vs C / vs AVX2 (chains)" for p in platforms if p in GPU_PLATFORMS]
        lines += ["**Best GPU throughput against the CPU versions at the same chain count**", "",
                  md_table(headers, rows), ""]
        return lines

    def cpu_fits(self, df: pd.DataFrame) -> dict:
        """!
        @brief For each CPU platform and problem, the setup and per-chain time fitted to its
               smallest and largest timed chain counts; saved to cpu_setup.csv.
        """
        fits, rows = {}, []
        for (n, k, p), group in df[df["platform"].isin(CPU_PLATFORMS)].groupby(["n", "k", "platform"]):
            group = group.sort_values("chains")
            if group["chains"].nunique() < 2:
                continue
            low, high = group.iloc[0], group.iloc[-1]
            setup, per_chain = ep.fit_setup(int(low["chains"]), low["solve_median"],
                                            int(high["chains"]), high["solve_median"])
            per_chain_proposals = int(low["proposals"] // low["chains"])
            fits[(n, k, p)] = {"setup_s": setup, "per_chain_s": per_chain,
                               "proposals_per_chain": per_chain_proposals}
            rows.append({"n": n, "k": k, "platform": p, "setup_ms": setup * 1e3,
                         "ms_per_chain": per_chain * 1e3,
                         "many_chain_msteps_per_s": per_chain_proposals / per_chain / 1e6})
        if rows:
            self.save_csv("cpu_setup.csv", rows)
        return fits

    def report_tta(self) -> list[str]:
        best = self.results.get("tta")
        if not best:
            return []
        df = pd.DataFrame(best)
        platforms = [p for p in SA_PLATFORMS if p in set(df["platform"])]
        quantum = {(r["n"], r["k"]): r for r in self.results.get("qaoa", {}).get("rows", [])
                   if r["variant"] == "window"}
        rows = []
        for (n, k), group in df.groupby(["n", "k"]):
            kind = self.problems.get((n, k), {}).get("reference_kind", "-")
            row = [n, k, kind]
            for p in platforms:
                match = group[group["platform"] == p]
                if match.empty:
                    row.append("-")
                    continue
                r = match.iloc[0]
                if math.isinf(r["t_answer"]):
                    row.append(f"never (0/{r['runs']} at best)")
                else:
                    row.append(f"{seconds(r['t_answer'])} ({r['chains']:,} ch, "
                               f"{r['successes']}/{r['runs']})")
            if quantum:
                q = quantum.get((n, k))
                row.append("-" if q is None else
                           (f"never (0/{q['seeds']})" if q["successes"] == 0 else
                            f"{seconds(q['t_answer'])} ({q['successes']}/{q['seeds']})"))
            rows.append(row)
        headers = ["n", "k", "Reference", *[LABEL[p] for p in platforms]]
        if quantum:
            headers.append("QAOA windows")
        lines = ["## Time to answer", "",
                 "Time to be 99% sure of reaching the reference answer: t_run x ceil(ln 0.01 / ln(1 - p)), "
                 f"with t_run the median solver call over {self.settings['tta_seeds']} seeds and p the share "
                 "of seeds that reached it. Each platform at its best chain count (in brackets, with "
                 "successes/seeds). \"never\" means no setting reached it. `tta_settings.csv` has every "
                 "setting, `tta_kernel_only.csv` the same with GPU kernel time."
                 + (" \"QAOA windows\" has one setting (below), so no chain count; its seeds are fewer."
                    if quantum else ""), "",
                 md_table(headers, rows), ""]
        for note in self.results.get("tta_notes", []):
            lines.append(f"- {note}")
        return lines + [""]

    def report_qaoa(self) -> list[str]:
        quantum = self.results.get("qaoa")
        if not quantum:
            return []
        lines = ["## Quantum solver (QAOA)", "",
                 "CUDA-Q **simulates** the quantum circuit on the GPU; no quantum hardware is used. Each drug "
                 "is one qubit. \"Standard\" mixes with X gates and adds a penalty for picking the wrong "
                 "number of drugs; \"XY\" starts from teams of exactly k drugs and keeps the count, so every "
                 f"sample is a valid team. Each case: {ep.WARMUPS} warm-up runs, then one run per seed. "
                 "\"Solve\" is the median whole C++ solve (tuning the angles and sampling), with the "
                 "interquartile range. The CPU thread is not pinned in this stage: CUDA-Q tunes the angles "
                 "on the CPU. Time to answer as above, with p the share of seeds that reached the reference "
                 "(`qaoa.csv` has its 95% range).", ""]
        circuits = [r for r in quantum["rows"] if r["variant"] != "window"]
        if circuits:
            lines += ["**One circuit** (up to 26 drugs), against the exact optimum", "",
                      md_table(["n", "k", "Circuit", "Qubits", "Solve [IQR]", "Reached optimum",
                                "Valid samples", "Time to answer"],
                               [[r["n"], r["k"], r["solver"].replace(", one circuit", ""), r["qubits"],
                                 f"{seconds(r['solve_median'])} [{seconds(r['solve_iqr'])}]",
                                 f"{r['successes']}/{r['seeds']}", f"{r['valid_samples']:.1%}",
                                 seconds(r["t_answer"])] for r in circuits]), ""]
        windows = [r for r in quantum["rows"] if r["variant"] == "window"]
        if windows:
            lines += ["**Windows**, on the annealers' large problems", "",
                      "Each circuit covers the current team plus a few other drugs (10 qubits; 12 for "
                      "k >= 7). The first team is the greedy one, and a window's answer replaces it only if "
                      "it is better, so \"Beat greedy\" counts the seeds in which the circuits improved on "
                      "that start. Where the greedy start already equals the reference, reaching it says "
                      "nothing about the circuits. This is the default window mode. The stronger search (XY windows with "
                      "kicks and restarts) takes about 1-2 minutes per solve on an RTX 5070 Ti, so it is "
                      "not run here (`python/summary_study.py --extended` runs it).", "",
                      md_table(["n", "k", "Qubits", "Solve [IQR]", "Reached reference", "Reference",
                                "Best found", "Greedy start", "Beat greedy", "Time to answer"],
                               [[r["n"], r["k"], r["qubits"],
                                 f"{seconds(r['solve_median'])} [{seconds(r['solve_iqr'])}]",
                                 f"{r['successes']}/{r['seeds']} ({r['reference_kind']})",
                                 f"{r['reference_energy']:.4f}", f"{r['best_energy']:.4f}",
                                 f"{r.get('start_energy', math.nan):.4f}",
                                 f"{r.get('seeds_beating_start', 0)}/{r['seeds']}",
                                 seconds(r["t_answer"])] for r in windows]), ""]
        if quantum["memory"]:
            lines += ["**Quantum solver memory**, one case per size, each in a fresh process", "",
                      "The state vector (computed: 8 bytes x 2^qubits) lives on the GPU. CUDA-Q runs in "
                      "its own worker process, so its peak growth during the solve is measured there; it "
                      "includes starting CUDA-Q.", "",
                      md_table(["n", "k", "Solver", "Qubits", "State vector", "CUDA-Q process growth"],
                               [[r["n"], r["k"], r["solver"], r["qubits"], size(r["state_vector_bytes"]),
                                 size(r["worker_peak_growth"])] for r in quantum["memory"]]), ""]
        lines += [f"- {note}" for note in quantum["notes"]]
        return lines + [""]

    def report_memory(self) -> list[str]:
        memory = self.results.get("memory")
        if not memory:
            return []
        ks = self.settings["ks"]
        shown_k = ks[len(ks) // 2]  # k barely changes memory; every case is in memory.csv
        rows = []
        for r in (r for r in memory if r["k"] == shown_k or r["platform"].startswith("exact")):
            rows.append([r["n"], r["k"], LABEL[r["platform"]], f"{r['chains']:,}",
                         size(r.get("mem_host_bytes")), size(r.get("mem_device_bytes")),
                         size(r.get("mem_device_driver_bytes")),
                         size(r.get("shared_bytes_per_block")), size(r.get("process_working_set_growth"))])
        return ["## Peak memory", "",
                f"Annealers at k = {shown_k} (k barely changes memory) and every exact case; `memory.csv` "
                "has them all. Each case in a fresh process. **Solver host:** the solver's own heap (C and AVX2 counted "
                "by `src/sa_mem.c`; CUDA and exact: its host arrays). **GPU asked:** the most GPU memory "
                "it requested at once. **GPU driver:** how much the driver's free memory fell, which includes "
                "what CUDA reserves itself. **Shared/block:** on-chip GPU memory per block (v2). "
                "**Process growth:** the operating system's peak working set increase during the solve; "
                "for the GPU this includes starting the CUDA runtime. The caller's w and P are not counted "
                "in the solver columns.", "",
                md_table(["n", "k", "Solver", "Chains", "Solver host", "GPU asked", "GPU driver",
                          "Shared/block", "Process growth"], rows), ""]

    def report_hardware(self) -> list[str]:
        hardware = self.results.get("hardware")
        if not hardware:
            return ["## GPU hardware counters (Nsight Compute)", "",
                    "Not collected: reading them needs administrator rights. See docs/modules/sa-cuda.md.", ""]
        def get(r, key, form="{:.1f}"):
            value = r.get(key)
            return "-" if value is None or (isinstance(value, float) and math.isnan(value)) else form.format(value)
        names = {"cuda": "CUDA v1", "cuda_v2": "CUDA v2", "cuda_v2 (lane 0)": "CUDA v2, lane 0"}
        rows = [[r["n"], r["phase"], names.get(r["platform"], r["platform"]), get(r, "dram_gb_per_s"),
                 get(r, "dram_pct_of_peak"),
                 get(r, "l2_pct_of_peak"), get(r, "l2_hit_pct"), get(r, "occupancy_pct"),
                 f"{get(r, 'warps_per_sm')} / {get(r, 'warps_per_sm_max', '{:.0f}')}", get(r, "sm_busy_pct")]
                for r in hardware]
        measured = sorted({r["measured"] for r in hardware})
        return ["## GPU hardware counters (Nsight Compute)", "",
                f"Measured {measured[0]} to {measured[-1]} by `{NSIGHT_SCRIPT}` on the "
                "sa_cuda_bench instance: one launch early and one late in a run, with Nsight's clocks and "
                "flushed caches. Late CUDA v2 launches at large n mostly measure the per-launch copies "
                "(see docs/modules/sa-cuda.md).", "",
                md_table(["n", "Phase", "Kernel", "DRAM GB/s", "DRAM % peak", "L2 % peak", "L2 hit %",
                          "Occupancy %", "Warps/SM (max)", "SM busy %"], rows), ""]

    def run(self) -> int:
        try:
            return self.run_all()
        finally:
            ep.restore_thread(self.pinned)

    def run_all(self) -> int:
        started = time.time()
        self.run_stage("Machine and settings", self.stage_machine)
        if self.stages[-1]["result"] == "FAIL":
            return 1
        self.run_stage("Unit and agreement tests (ctest, pytest)", self.stage_tests)
        self.run_stage("Real AD data: collect, build, solve, judge", self.stage_real_data)
        self.run_stage("Large problems: temperatures", self.stage_calibration)
        self.run_stage("Cross-platform agreement on the large problems", self.stage_agreement)
        self.run_stage("Reference answers (exact or best known)", self.stage_references)
        self.run_stage("Exact search timing", self.stage_exact_timing)
        self.run_stage("Speed: latency and throughput (proposal timing method)", self.stage_timing)
        self.run_stage("Time to answer", self.stage_time_to_answer)
        # after time to answer, which may find a better "best known" reference
        self.run_stage("Quantum solver (QAOA)", self.stage_qaoa)
        self.run_stage("Peak memory", self.stage_memory)
        self.run_stage("GPU hardware counters (Nsight Compute)", self.stage_hardware)
        path = self.report()
        log("\n" + "=" * 72)
        for x in self.stages:
            log(f"  {x['result']:4s}  {x['stage']}")
        failed = [x for x in self.stages if x["result"] == "FAIL"]
        log(f"\n{'FAILED: ' + str(len(failed)) + ' stage(s)' if failed else 'All stages passed (or were skipped).'}"
            f"  Total {seconds(time.time() - started)}.")
        log(f"Report: {path}")
        return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="The whole evaluation pipeline; see docs/modules/evaluation.md")
    parser.add_argument("--mode", choices=sorted(MODES), default="quick")
    parser.add_argument("--out", type=Path, default=None, help="results folder (default: data/evaluation/<mode>-<date>)")
    parser.add_argument("--ctest", default=None, help="path to ctest (default: the one on PATH)")
    parser.add_argument("--skip-tests", action="store_true")
    parser.add_argument("--build-dir", type=Path, default=nsight_report.BUILD_DIR,
                        help="the CMake build folder (default: build on Windows, build-linux elsewhere)")
    parser.add_argument("--nsight", action="store_true",
                        help="also run Nsight Compute (needs access to the GPU counters)")
    parser.add_argument("--ncu-dir", type=Path, default=None,
                        help="Nsight Compute reports (default: <build dir>/profiles/ncu)")
    args = parser.parse_args(argv)
    out = args.out or RESULTS_DIR / f"{args.mode}-{datetime.datetime.now():%Y%m%d-%H%M%S}"
    with contextlib.suppress(AttributeError):
        sys.stdout.reconfigure(errors="replace")
    log(f"Evaluation pipeline ({args.mode}). Results: {out}")
    ncu_dir = args.ncu_dir or args.build_dir / "profiles" / "ncu"
    return Evaluation(args.mode, out.resolve(), args.ctest, args.skip_tests, args.nsight,
                      ncu_dir.resolve(), build_dir=args.build_dir.resolve()).run()


if __name__ == "__main__":
    sys.exit(main())
