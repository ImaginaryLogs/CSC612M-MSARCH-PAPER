"""!
@brief GPU simulated annealing study: throughput, time to answer, and energy (nvidia-smi)
       for platforms "scalar" (CPU), "cuda" (v1, thread per chain) and "cuda_v2" (v2,
       warp per chain); "avx2" too where it is built (Windows).

    ./run.sh --py python/bench_cuda_sa.py                  # full study
    ./run.sh --py python/bench_cuda_sa.py --quick          # small sizes and fewer seeds
    ./run.sh --py python/bench_cuda_sa.py --no-energy
    ./run.sh --py python/bench_cuda_sa.py --report         # rebuild the report from saved runs
    ./run.sh --py python/bench_cuda_sa.py --out data/mine  # keep this study in its own folder

The runs saved under data/ were made with an earlier pair of CUDA kernels (platforms
"cuda" and "cuda_warp") on an RTX 3050 Ti Laptop. The script will not add new runs to
runs of another kernel or GPU; use --out for a new study. Its time-to-answer table counts
the GPU's kernel time only; python/evaluate.py compares whole calls on every platform.

Three parts:
  1. Throughput: million proposals per second against the number of chains R, for
     n in {64, 256, 1024, 2048}, k = 5 (synthetic). The proposal's measure (b).
  2. Time to answer (TTS99) on instances with a known optimum (real n = 21, k = 7 and
     synthetic n = 64, 128, k = 5): 20 seeds per (platform, chains, sweeps), each
     platform at its fastest setting (benchmark_analysis.time_to_answer()). Measure (c).
  3. Energy: GPU power sampled with nvidia-smi while each configuration runs back to back
     for >= 2 s (gpu_energy.measure()); joules per run, nanojoules per proposal, and
     energy to answer = energy per run x runs needed. CPU energy from RAPL when readable.

Outputs: data/cuda_sa_runs.jsonl (one RunResultsMessage per solve, resumable input to
benchmark_analysis), data/cuda_sa_energy.jsonl, data/cuda_sa_report.md, and figures
docs/figures/60_cuda_sa_throughput.* and 61_cuda_sa_energy.* (with --out, all of them go
into that folder instead).
@see docs/modules/sa-cuda.md
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import benchmark_analysis as ba  # noqa: E402
import gpu_energy  # noqa: E402
import viz_data as vd  # noqa: E402
from data_collectors import synthetic_instance  # noqa: E402
from module_interface import ModuleConfig, run_module  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
RUNS = REPO / "data" / "cuda_sa_runs.jsonl"
ENERGY = REPO / "data" / "cuda_sa_energy.jsonl"
REPORT = REPO / "data" / "cuda_sa_report.md"
FIGS = REPO / "docs" / "figures"

GPU = ("cuda", "cuda_v2")
EARLIER_V2 = "cuda_warp"  ##< the earlier warp-per-chain kernel's name, in saved runs
SEEDS = 20


def _available(platform: str) -> bool:
    try:
        run_module(synthetic_instance(8, 2), ModuleConfig(platform=platform, sweeps=1, T0=1.0, T1=1.0))
        return True
    except NotImplementedError:
        return False


def _cpu_platforms() -> list[str]:
    return [p for p in ("scalar", "avx2") if _available(p)]


def _write(path: Path, record: dict) -> None:
    record.setdefault("ac_power", gpu_energy.on_ac_power())
    with path.open("a") as f:
        f.write(json.dumps(record, default=float) + "\n")


def _solve(inst, platform: str, **cfg):
    res = run_module(inst, ModuleConfig(platform=platform, **cfg))
    ba.append_run(res, RUNS)
    return res


def _saved_runs_conflict(path: Path, device: str) -> str | None:
    """!
    @brief Why new runs must not be appended to `path`: they would be averaged together
           with another kernel's or another GPU's.
    @return The reason, or None when appending is safe.
    """
    if not path.exists():
        return None
    saved = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if any(r.get("platform") == EARLIER_V2 for r in saved):
        return "runs of the earlier CUDA kernels"
    others = sorted({(r.get("extra") or {}).get("device") for r in saved} - {None, device})
    return f"runs measured on {', '.join(others)}" if others else None


# ---------------------------------------------------------------------------------------
# 1. Throughput
# ---------------------------------------------------------------------------------------

IDLE_W: float | None = None  ##< GPU idle power, measured once per study (gpu_energy.idle_power())


def throughput(sizes, chain_counts, sweeps: int, energy: bool, cpu_platforms) -> None:
    """!
    @brief Annealing rate per platform and chain count. The rate is measured as in
           bench/sa_bench.c: a (sweeps + 1)-sweep run minus a 1-sweep run, which removes the
           fixed costs (scalar: the O(n^2) copy of lambda*P; GPU: the per-chain set-up) and
           leaves `sweeps` sweeps of proposals. Seed 12 instances, so they never mix with
           the time-to-answer instances (seed 11).
    """
    for n in sizes:
        inst = synthetic_instance(n, 5, seed=12)
        temps = dict(T0=2.0, T1=0.02, sweeps=sweeps + 1, seed=1)
        one = dict(temps, sweeps=1)
        for platform in list(GPU) + list(cpu_platforms):
            for R in chain_counts:
                if platform in cpu_platforms and R > 16:
                    continue  # CPU throughput does not depend on R; keep the runs short
                if platform == "cuda" and n * R > 2048 * 4096:
                    continue  # v1 needs minutes here (uncoalesced O(n) updates)
                # Probe, then size the run so its kernel lasts >= 0.3 s: laptop GPUs drop to idle
                # clocks between calls, so millisecond kernels run before the clocks ramp up.
                probe = _solve(inst, platform, chains=R, **temps)
                long_sweeps = max(sweeps, math.ceil(sweeps * 0.3 / max(probe.t_kernel, 1e-6)))
                long_temps = dict(temps, sweeps=long_sweeps + 1)
                _solve(inst, platform, chains=R, **long_temps)  # warm-up at full length
                res = _solve(inst, platform, chains=R, **long_temps)
                base = _solve(inst, platform, chains=R, **one)
                dt = res.t_kernel - base.t_kernel
                rate = (res.proposals - base.proposals) / dt / 1e6 if dt > 0 else float("nan")
                row = dict(part="throughput", instance_id=inst.id, n=n, k=5, platform=platform, chains=R,
                           sweeps=long_sweeps, t_kernel=res.t_kernel, t_kernel_1sweep=base.t_kernel,
                           t_h2d=res.t_h2d, t_d2h=res.t_d2h, proposals=res.proposals, accepts=res.accepts,
                           msteps_per_s=rate, msteps_per_s_raw=res.proposals / res.t_kernel / 1e6,
                           e_solver=res.e_solver)
                want_energy = energy and ((platform in GPU and R == 4096)
                                          or (platform not in GPU and R == chain_counts[0]))
                if want_energy:
                    # Same >= 0.3 s runs, so the power window is kernel work, not launch gaps.
                    e_sweeps = long_sweeps
                    e_temps = dict(temps, sweeps=e_sweeps)
                    m = gpu_energy.measure(lambda: run_module(inst, ModuleConfig(platform=platform, chains=R,
                                                                                 **e_temps)), idle_w=IDLE_W)
                    last = m.pop("result")
                    row.update({f"en_{k}": v for k, v in m.items()})
                    row["en_sweeps"] = e_sweeps
                    row["en_kernel_share"] = last.t_kernel / m["time_per_run_s"]
                    row["nj_per_proposal"] = m["gpu_energy_per_run_j"] / last.proposals * 1e9
                    row["dyn_nj_per_proposal"] = m["gpu_dynamic_energy_per_run_j"] / last.proposals * 1e9
                    if m["cpu_energy_per_run_j"] is not None:
                        row["cpu_nj_per_proposal"] = m["cpu_energy_per_run_j"] / last.proposals * 1e9
                _write(ENERGY, row)
                print(f"  throughput n={n:5d} {platform:9s} R={R:6d}: {row['msteps_per_s']:9.2f} Mprop/s"
                      + (f", {row['nj_per_proposal']:.2f} nJ/prop (GPU)" if want_energy else ""))


# ---------------------------------------------------------------------------------------
# 2. Time to answer (+ energy to answer)
# ---------------------------------------------------------------------------------------

def _tts_instances(quick: bool):
    out = []
    if "no_pk_genes" in vd.datasets():
        out.append((vd.load_inputs("no_pk_genes", k=7).instance, 1.0, 0.01))
    for n in ((64,) if quick else (64, 128)):
        out.append((synthetic_instance(n, 5, seed=11), 2.0, 0.02))
    return out


def tts(quick: bool, energy: bool, cpu_platforms) -> None:
    grid = {p: (1, 8) for p in cpu_platforms}
    grid.update({platform: (64, 1024) for platform in GPU})
    sweep_grid = (10, 30) if quick else (10, 30, 100)
    seeds = 5 if quick else SEEDS
    for inst, t0, t1 in _tts_instances(quick):
        _solve(inst, "exact_cuda")  # the reference optimum
        for platform, chain_counts in grid.items():
            for R in chain_counts:
                for S in sweep_grid:
                    for seed in range(seeds):
                        _solve(inst, platform, chains=R, sweeps=S, T0=t0, T1=t1, seed=seed)
        print(f"  tts {inst.id}: done")
        if not energy:
            continue
        df = ba.load_runs(RUNS)
        best = ba.time_to_answer(df[df["instance_id"] == inst.id])
        for _, row in best.iterrows():
            cfg = dict(chains=int(row["chains"]), sweeps=int(row["sweeps"]), T0=t0, T1=t1, seed=0)
            m = gpu_energy.measure(lambda: run_module(inst, ModuleConfig(platform=row["platform"], **cfg)),
                                   idle_w=IDLE_W)
            last = m.pop("result")
            rec = dict(part="tts_energy", instance_id=inst.id, n=inst.n, k=inst.k, platform=row["platform"],
                       chains=cfg["chains"], sweeps=cfg["sweeps"], repeats=row["repeats"],
                       t_answer=row["t_answer"])
            rec.update({f"en_{k}": v for k, v in m.items()})
            rec["en_kernel_share"] = last.t_kernel / m["time_per_run_s"]
            rec["gpu_energy_to_answer_j"] = m["gpu_energy_per_run_j"] * row["repeats"]
            rec["gpu_dyn_energy_to_answer_j"] = m["gpu_dynamic_energy_per_run_j"] * row["repeats"]
            if m["cpu_energy_per_run_j"] is not None:
                rec["cpu_energy_to_answer_j"] = m["cpu_energy_per_run_j"] * row["repeats"]
            _write(ENERGY, rec)


# ---------------------------------------------------------------------------------------
# 4. Exact search, CPU vs GPU (re-measured on an otherwise idle GPU)
# ---------------------------------------------------------------------------------------

EXACT_SIZES = ((30, 5), (40, 8), (100, 4), (200, 3))


def exact_timing(repeats: int = 5) -> None:
    """!@brief exact_cpu vs exact_cuda kernel time, median of `repeats` after one warm-up."""
    for n, k in EXACT_SIZES:
        inst = synthetic_instance(n, k, seed=3)
        for platform in ("exact_cpu", "exact_cuda"):
            run_module(inst, ModuleConfig(platform=platform))  # warm-up
            times = [run_module(inst, ModuleConfig(platform=platform)).t_kernel for _ in range(repeats)]
            _write(ENERGY, dict(part="exact", n=n, k=k, platform=platform, repeats=repeats,
                                t_median=float(np.median(times)), t_min=float(np.min(times)),
                                t_max=float(np.max(times))))
            print(f"  exact n={n} k={k} {platform}: {np.median(times):.4g} s")


# ---------------------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------------------

def _md(df: pd.DataFrame, floatfmt: str = ".4g") -> str:
    if df.empty:
        return "_(no runs)_\n"
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                cells.append("" if pd.isna(v) else format(v, floatfmt))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def _load_energy() -> pd.DataFrame:
    if not ENERGY.exists():
        return pd.DataFrame()
    return pd.DataFrame([json.loads(line) for line in ENERGY.read_text().splitlines() if line.strip()])


def _figures(thr: pd.DataFrame) -> list[str]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []
    made = []
    sizes = sorted(thr["n"].unique())
    fig, axes = plt.subplots(1, len(sizes), figsize=(3.2 * len(sizes), 3.0), sharey=True)
    axes = np.atleast_1d(axes)
    style = {"cuda": ("v1 thread/chain", "-o"), "cuda_v2": ("v2 warp/chain", "-s"),
             EARLIER_V2: ("v2 warp/chain, earlier kernel", "-^"),
             "scalar": ("scalar CPU", "--"), "avx2": ("AVX2 CPU", ":")}
    for ax, n in zip(axes, sizes):
        sub = thr[thr["n"] == n]
        for platform, (label, mark) in style.items():
            s = sub[sub["platform"] == platform].sort_values("chains")
            if s.empty:
                continue
            if platform in GPU + (EARLIER_V2,):
                ax.plot(s["chains"], s["msteps_per_s"], mark, label=label)
            else:
                ax.axhline(s["msteps_per_s"].median(), ls=mark, color="gray" if platform == "scalar" else "k",
                           label=label)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(f"n = {int(n)}")
        ax.set_xlabel("chains R")
    axes[0].set_ylabel("million proposals / s")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIGS / f"60_cuda_sa_throughput.{ext}", dpi=200)
    plt.close(fig)
    made.append("60_cuda_sa_throughput")

    en = thr.dropna(subset=["nj_per_proposal"]) if "nj_per_proposal" in thr else pd.DataFrame()
    if not en.empty:
        fig, ax = plt.subplots(figsize=(4.5, 3.0))
        for platform in GPU + (EARLIER_V2,):
            s = en[en["platform"] == platform].sort_values("n")
            if not s.empty:
                ax.plot(s["n"], s["nj_per_proposal"], "-o", label=f"{style[platform][0]} (total)")
                ax.plot(s["n"], s["dyn_nj_per_proposal"], ":", label=f"{style[platform][0]} (dynamic)")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("n (drugs)")
        ax.set_ylabel("GPU nJ per proposal")
        ax.legend(fontsize=7)
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(FIGS / f"61_cuda_sa_energy.{ext}", dpi=200)
        plt.close(fig)
        made.append("61_cuda_sa_energy")
    return made


def report() -> None:
    energy = _load_energy()
    runs = ba.load_runs(RUNS) if RUNS.exists() else pd.DataFrame()
    out = ["# GPU simulated annealing: throughput, time to answer, energy\n",
           f"Generated by `python/bench_cuda_sa.py` ({time.strftime('%Y-%m-%d')}).\n"]
    idle = energy[energy.get("part") == "idle"] if not energy.empty else pd.DataFrame()
    info = gpu_energy.gpu_info() if gpu_energy.nvidia_smi_available() else {}
    # Name the GPU that made the saved runs; the one in this PC may be another.
    recorded = sorted({e.get("device") for e in runs.get("extra", []) if isinstance(e, dict)} - {None})
    if recorded and info.get("name") not in recorded:
        gpu = f"{', '.join(recorded)} (from the saved runs)"
    elif info:
        gpu = (f"{info.get('name')} (driver {info.get('driver')}, max SM clock "
               f"{info.get('max_sm_clock')}, power limit {info.get('power_limit')})")
    else:
        gpu = ""
    if gpu:
        out.append(f"GPU: {gpu}. "
                   "Power: nvidia-smi `power.draw.instant` every 20 ms; each energy figure integrates "
                   "power over >= 2 s of back-to-back runs and divides by the runs. *Total* includes the "
                   "idle draw; *dynamic* subtracts the idle power"
                   + (f" ({idle['gpu_idle_w'].iloc[-1]:.2f} W, measured once after a 5 s cool-down)"
                      if not idle.empty else "") + ".\n")
    if not runs.empty and (runs["platform"] == EARLIER_V2).any():
        out.append(f"The `cuda` and `{EARLIER_V2}` rows were measured with an earlier pair of CUDA kernels "
                   "than the ones now in src/ (see docs/modules/sa-cuda.md).\n")
    thr = energy[energy.get("part") == "throughput"] if not energy.empty else pd.DataFrame()
    if not thr.empty:
        thr = thr.drop_duplicates(["n", "platform", "chains", "sweeps"], keep="last")
        out.append("## 1. Throughput (million proposals per second)\n")
        out.append("Annealing rate: (proposals of an (S+1)-sweep run - a 1-sweep run) / (difference in kernel "
                   "time), as in bench/sa_bench.c, so fixed set-up costs (the scalar O(n^2) copy of "
                   "lambda*P, the GPU per-chain set-up) are excluded on every platform. S is chosen per "
                   "configuration so the kernel runs >= 0.3 s, after a full-length warm-up, so laptop "
                   "clocks have ramped up.\n")
        piv = thr.pivot_table(index=["n", "chains"], columns="platform", values="msteps_per_s").reset_index()
        out.append(_md(piv, ".3g"))
        best = thr.loc[thr.groupby(["n", "platform"])["msteps_per_s"].idxmax()]
        cpu = best[best["platform"] == "scalar"].set_index("n")["msteps_per_s"]
        best = best.assign(speedup_vs_scalar=best["msteps_per_s"] / best["n"].map(cpu))
        out.append("\nBest setting per platform, speedup over one scalar CPU core:\n")
        out.append(_md(best[["n", "platform", "chains", "msteps_per_s", "speedup_vs_scalar"]], ".3g"))
        ecols = [c for c in ["n", "platform", "chains", "msteps_per_s", "en_gpu_idle_w", "en_gpu_mean_w",
                             "en_gpu_peak_w", "en_sm_clock_mhz", "en_gpu_util_pct", "en_kernel_share", "nj_per_proposal",
                             "dyn_nj_per_proposal", "cpu_nj_per_proposal"] if c in thr]
        en = thr.dropna(subset=["en_gpu_mean_w"]) if "en_gpu_mean_w" in thr else pd.DataFrame()
        if not en.empty:
            out.append("\n## 3a. Energy per proposal (GPU, nvidia-smi)\n")
            out.append(_md(en[ecols], ".3g"))
            out.append("\nCPU rows show the GPU idling while the CPU works; CPU energy needs RAPL "
                       "(`cpu_nj_per_proposal`, empty when not readable).\n")
    if not runs.empty:
        out.append("\n## 2. Time to answer, 99% (each platform at its fastest setting)\n")
        tta = ba.time_to_answer(runs)
        out.append(_md(tta, ".4g"))
        allset = ba.time_to_answer(runs, best_only=False)
        out.append("\nSuccess rate by setting:\n")
        out.append(_md(allset[["instance_id", "platform", "chains", "sweeps", "runs", "p_succ", "t_run",
                               "t_answer"]], ".3g"))
    ets = energy[energy.get("part") == "tts_energy"] if not energy.empty else pd.DataFrame()
    if not ets.empty:
        ets = ets.drop_duplicates(["instance_id", "platform"], keep="last")
        out.append("\n## 3b. Energy to answer (GPU energy per run x runs needed)\n")
        out.append("Per call, including host and launch overhead between calls (`en_kernel_share` = "
                   "kernel time / call time). At these small sizes most of the energy is that overhead.\n")
        cols = [c for c in ["instance_id", "platform", "chains", "sweeps", "repeats", "t_answer",
                            "en_gpu_mean_w", "en_kernel_share", "gpu_energy_to_answer_j", "gpu_dyn_energy_to_answer_j",
                            "cpu_energy_to_answer_j"] if c in ets]
        out.append(_md(ets[cols], ".3g"))
    ex = energy[energy.get("part") == "exact"] if not energy.empty else pd.DataFrame()
    if not ex.empty:
        ex = ex.drop_duplicates(["n", "k", "platform"], keep="last")
        piv = ex.pivot_table(index=["n", "k"], columns="platform", values="t_median").reset_index()
        piv["speedup"] = piv["exact_cpu"] / piv["exact_cuda"]
        out.append("\n## 4. Exact search, CPU vs GPU (median kernel time of 5, idle GPU)\n")
        out.append(_md(piv, ".4g"))
    if not thr.empty:
        made = _figures(thr)
        if made:
            out.append("\nFigures: " + ", ".join(f"`docs/figures/{m}.*`" for m in made) + ".\n")
    REPORT.write_text("\n".join(out), encoding="utf-8")
    print(f"wrote {REPORT}")


def main() -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[1])
    ap.add_argument("--quick", action="store_true", help="small sizes and 5 seeds")
    ap.add_argument("--no-energy", action="store_true", help="skip nvidia-smi energy measurement")
    ap.add_argument("--report", action="store_true", help="only rebuild the report from saved runs")
    ap.add_argument("--fresh", action="store_true", help="delete earlier runs first")
    ap.add_argument("--allow-battery", action="store_true", help="run even on battery power")
    ap.add_argument("--out", type=Path, help="folder for this study's runs, report and figures")
    ap.add_argument("--sizes", default=None, help="comma list of n for the throughput part, e.g. 64,256,1024,4096,8192")
    ap.add_argument("--chains", default=None, help="comma list of chain counts R, e.g. 1,64,512,4096,16384,65536")
    args = ap.parse_args()
    if args.out:
        global RUNS, ENERGY, REPORT, FIGS
        args.out.mkdir(parents=True, exist_ok=True)
        RUNS, ENERGY = args.out / RUNS.name, args.out / ENERGY.name
        REPORT, FIGS = args.out / REPORT.name, args.out
    if not args.report:
        if not args.fresh and _available("cuda"):
            probe = run_module(synthetic_instance(8, 2), ModuleConfig(platform="cuda", sweeps=1, T0=1.0, T1=1.0))
            reason = _saved_runs_conflict(RUNS, probe.extra.get("device"))
            if reason:
                sys.exit(f"{RUNS} holds {reason}, and new runs would be averaged with them. Pass --out "
                         "DIR to keep this study separate (or --fresh to delete the saved runs).")
        if args.fresh:
            RUNS.unlink(missing_ok=True)
            ENERGY.unlink(missing_ok=True)
        if gpu_energy.on_ac_power() is False and not args.allow_battery:
            sys.exit("on battery power: laptop clocks drop and every timing would be wrong. Plug in, "
                     "or pass --allow-battery to measure anyway")
        if not _available("cuda"):
            sys.exit("platform 'cuda' is not built: build with ./run.sh --build, with nvcc installed")
        energy = not args.no_energy and gpu_energy.nvidia_smi_available()
        if energy:
            global IDLE_W
            IDLE_W = gpu_energy.idle_power()
            print(f"GPU idle power: {IDLE_W:.2f} W")
            _write(ENERGY, dict(part="idle", gpu_idle_w=IDLE_W))
        cpu = _cpu_platforms()
        sizes = (64, 1024) if args.quick else (64, 256, 1024, 2048)
        chains = (1, 64, 512, 4096) if args.quick else (1, 64, 512, 4096, 16384)
        if args.sizes:
            sizes = tuple(int(v) for v in args.sizes.split(","))
        if args.chains:
            chains = tuple(int(v) for v in args.chains.split(","))
        print("1. throughput")
        throughput(sizes, chains, sweeps=10, energy=energy, cpu_platforms=cpu)
        print("2. time to answer")
        tts(args.quick, energy, cpu)
        print("4. exact search, CPU vs GPU")
        exact_timing(repeats=3 if args.quick else 5)
    report()


if __name__ == "__main__":
    main()
