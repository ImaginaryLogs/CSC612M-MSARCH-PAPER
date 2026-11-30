"""!
@brief One comparison of every solver against the exact CPU oracle, at one fixed lambda, on
       one machine: time, success rate, time to answer (TTS99) and speedup, plus measured
       scaling in n (drugs) and k (team size) next to the asymptotic cost.

    ./run.sh --py python/summary_study.py            # ~15 min on the RTX 3050 Ti laptop (AC power)
    ./run.sh --py python/summary_study.py --report   # rebuild the report from saved runs

Modules: exact_cpu (baseline), exact_cuda, scalar SA, AVX2 SA (skipped where it isn't
built), CUDA SA v1 and v2, one full QAOA circuit, and Sub-QUBO decomposition
(m = 10, random start, so the QAOA windows have work to do).

lambda = 2 (LAMBDA): the smallest value at which same-mechanism pairs drop to the bottom
of the ranking (median percentile 98.6 vs 45.7 at lambda = 1, data/real_data_report.md),
while the optimal team is unchanged over lambda in [0.5, 5] (data/qaoa_lambda_report.md).

Parts:
  headline  real no_pk_genes instance, n = 21, k in {3, 7}
  scale_n   synthetic, k = 5, n = 16 ... 128 (QAOA full: n = 12, 16, 20)
  scale_k   synthetic, n = 32, k = 2 ... 8 (QAOA full: n = 16)

Heuristics are scored by TTS99 = t_run * ceil(ln 0.01 / ln(1 - p_succ)) at their best
setting from a small grid; exact solvers by their median time. Speedup = t(exact_cpu) / t.
Outputs: data/summary_runs.jsonl, data/summary_report.md, docs/figures/70_scaling.*
@see docs/modules/benchmark-analysis.md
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

import gpu_energy  # noqa: E402
import viz_data as vd  # noqa: E402
from data_collectors import synthetic_instance  # noqa: E402
from module_interface import ModuleConfig, recycle_isolated_workers, run_module  # noqa: E402
from stats_util import wilson  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
RUNS = REPO / "data" / "summary_runs.jsonl"
REPORT = REPO / "data" / "summary_report.md"
FIGS = REPO / "docs" / "figures"
FIG_NAME = "70_scaling"

LAMBDA = 2.0
TOL = 1e-6
T0, T1 = 2.0, 0.02

## module label -> (platform, list of settings to try, seeds per setting)
SA_GRID = {
    "SA scalar": ("scalar", [dict(chains=c, sweeps=s) for c in (1, 8) for s in (10, 30, 100)]),
    "SA AVX2": ("avx2", [dict(chains=c, sweeps=s) for c in (1, 8) for s in (10, 30, 100)]),
    "SA CUDA v1": ("cuda", [dict(chains=c, sweeps=s) for c in (64, 1024) for s in (10, 30, 100)]),
    "SA CUDA v2": ("cuda_warp", [dict(chains=c, sweeps=s) for c in (64, 1024) for s in (10, 30, 100)]),
}
ORDER = ["exact CPU", "exact CUDA", "SA scalar", "SA AVX2", "SA CUDA v1", "SA CUDA v2",
         "QAOA (one circuit)", "QAOA XY (one circuit)", "Sub-QUBO decomposition",
         "Sub-QUBO decomposition (XY + search)"]
## --extended: the improved decomposition (XY windows, rotate + swap, kicks, restarts)
IMPROVED = dict(qaoa_ansatz="xy", qaoa_window_rule="rotate", qaoa_impact="swap", qaoa_kicks=5, qaoa_restarts=2)

## Asymptotic cost per run (one chain / one circuit), for the table.
BIG_O = {
    "exact CPU": r"O(C(n,k) k^2)",
    "exact CUDA": r"O(C(n,k) k^2 / P)",
    "SA scalar": r"O(n^2 + R S n (1 + a n))",
    "SA AVX2": r"O(n^2 + R S n (1 + a n / 8))",
    "SA CUDA v1": r"O(S n (1 + a n)) per chain, R chains in parallel",
    "SA CUDA v2": r"O(S n (1 + a n / 32)) per chain, R chains in parallel",
    "QAOA (one circuit)": r"O(E p n^2 2^n)",
    "QAOA XY (one circuit)": r"O(E p (nnz(P) + n) 2^n)",
    "Sub-QUBO decomposition": r"O(rounds (E p m^2 2^m + n m))",
    "Sub-QUBO decomposition (XY + search)": r"O(restarts (kicks+1) rounds (E p (nnz+m) 2^m + n m))",
}
BIG_O_NOTE = ("C(n,k) = n choose k ~ n^k / k! for small k; P = GPU threads; S = sweeps of n proposals; "
              "R = chains; a = acceptance rate; E = circuit evaluations (~450 at p = 1); m = window qubits. "
              "SA and decomposition cost per *run*; the runs needed (1/p_succ) grow with n.")


def _available(platform: str) -> bool:
    try:
        run_module(synthetic_instance(8, 2), ModuleConfig(platform=platform, sweeps=1, T0=1.0, T1=1.0))
        return True
    except NotImplementedError:
        return False


def _record(part: str, module: str, inst, res, **extra) -> dict:
    row = dict(part=part, module=module, instance_id=inst.id, n=inst.n, k=inst.k, lam=inst.lam,
               seed=res.seed, chains=res.chains, sweeps=res.sweeps, best=res.best, e=res.e_solver,
               t=res.t_kernel, ac_power=gpu_energy.on_ac_power(), **extra)
    with RUNS.open("a") as f:
        f.write(json.dumps(row) + "\n")
    return row


QUICK = False  ##< --quick: a few sizes only, to check the script
EXT = False  ##< --extended: more seeds, n up to 256, real k = 2..7, XY variants (separate files)
CIRCUIT_N: tuple[int, ...] | None = None  ##< --circuit-n: override the one-circuit n sweep (k = 5)
MAX_QUBITS: int | None = None  ##< --max-qubits: ModuleConfig.qaoa_max_qubits for the one-circuit runs
DENSITY = 1.0  ##< --density: share of nonzero P pairs in the synthetic instances (real data: ~0.08)


def _warm(fn, seconds: float = 0.3) -> None:
    """!@brief Calls fn() until `seconds` have passed, so CPU and GPU clocks have ramped up
    before a timed group (laptop GPUs idle at 210 MHz; millisecond runs never leave it)."""
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        fn()


def _instances(part: str):
    if part == "headline":
        ks = (3,) if QUICK else ((2, 3, 4, 5, 6, 7) if EXT else (3, 7))
        return [vd.load_inputs("no_pk_genes", k=k, lam=LAMBDA).instance for k in ks]
    if part == "scale_n":
        ns = (16, 24, 32) if QUICK else ((16, 24, 32, 48, 64, 96, 128, 192, 256) if EXT
                                         else (16, 24, 32, 48, 64, 96, 128))
        return [synthetic_instance(n, 5, lam=LAMBDA, seed=21, density=DENSITY) for n in ns]
    ks = (2, 3, 4) if QUICK else (2, 3, 4, 5, 6, 7, 8)
    return [synthetic_instance(32, k, lam=LAMBDA, seed=21, density=DENSITY) for k in ks]


def run_part(part: str, sa_seeds: int, cpu_modules: list[str], classical_only: bool = False) -> None:
    for inst in _instances(part):
        tag = f"{part} n={inst.n} k={inst.k}"
        big = math.comb(inst.n, inst.k) > 5e8  # exact CPU takes 10-90 s per run here
        for module, platform in (("exact CPU", "exact_cpu"), ("exact CUDA", "exact_cuda")):
            reps = (1 if module == "exact CPU" else 3) if big else 5
            if not (big and module == "exact CPU"):
                _warm(lambda: run_module(inst, ModuleConfig(platform=platform)))
            for rep in range(reps):
                _record(part, module, inst, run_module(inst, ModuleConfig(platform=platform)), rep=rep)
        for module, (platform, grid) in SA_GRID.items():
            if module in ("SA scalar", "SA AVX2") and module not in cpu_modules:
                continue
            if module == "SA CUDA v1" and part != "headline":
                continue  # v1 is dominated by v2 (data/cuda_sa_report.md); keep the scaling runs short
            for setting in grid:
                _warm(lambda: run_module(inst, ModuleConfig(platform=platform, T0=T0, T1=T1, **setting)))
                for seed in range(sa_seeds):
                    res = run_module(inst, ModuleConfig(platform=platform, seed=seed, T0=T0, T1=T1, **setting))
                    _record(part, module, inst, res)
        if classical_only:
            print(f"  {tag}: done (classical)", flush=True)
            continue
        # one full circuit: only where it fits and finishes in seconds
        if part == "headline":
            circuits = (("QAOA (one circuit)", "standard"), ("QAOA XY (one circuit)", "xy")) if EXT \
                else (("QAOA (one circuit)", "standard"),)
            for module, ansatz in circuits:
                for seed in (1, 2, 3):
                    _record(part, module, inst, run_module(inst, ModuleConfig(platform="qaoa", seed=seed,
                                                                              qaoa_ansatz=ansatz,
                                                                              qaoa_max_qubits=MAX_QUBITS)))
                    recycle_isolated_workers(2 * 2**30)
        window = 12 if inst.k >= 7 else 10
        for seed in range(1, 11 if EXT else 6):
            res = run_module(inst, ModuleConfig(platform="qaoa", seed=seed, qaoa_window=window,
                                                qaoa_start="random"))
            _record(part, "Sub-QUBO decomposition", inst, res, window=window)
            recycle_isolated_workers(2 * 2**30)
        if EXT and (part == "headline" or (part == "scale_n" and inst.n in (16, 32, 64, 128))):
            for seed in range(1, 4):
                res = run_module(inst, ModuleConfig(platform="qaoa", seed=seed, qaoa_window=window,
                                                    qaoa_start="random", **IMPROVED))
                _record(part, "Sub-QUBO decomposition (XY + search)", inst, res, window=window)
                recycle_isolated_workers(2 * 2**30)
        print(f"  {tag}: done", flush=True)
    if part in ("scale_n", "scale_k"):  # one full circuit has its own size sweep
        n_sweep = CIRCUIT_N or ((12, 14) if QUICK else ((12, 16, 20, 22, 24) if EXT else (12, 16, 20)))
        sizes = [(n, 5) for n in n_sweep] \
            if part == "scale_n" else [(16, k) for k in ((2, 3, 4) if QUICK else (2, 3, 4, 5, 6))]
        for n, k in sizes:
            inst = synthetic_instance(n, k, lam=LAMBDA, seed=21, density=DENSITY)
            _warm(lambda: run_module(inst, ModuleConfig(platform="exact_cpu")))
            for rep in range(5):
                _record(part, "exact CPU", inst, run_module(inst, ModuleConfig(platform="exact_cpu")), rep=rep)
            if classical_only:
                continue
            circuits = (("QAOA (one circuit)", "standard"), ("QAOA XY (one circuit)", "xy")) if EXT \
                else (("QAOA (one circuit)", "standard"),)
            for module, ansatz in circuits:
                for seed in (1, 2, 3):
                    _record(part, module, inst, run_module(inst, ModuleConfig(platform="qaoa", seed=seed,
                                                                              qaoa_ansatz=ansatz,
                                                                              qaoa_max_qubits=MAX_QUBITS)))
                    recycle_isolated_workers(2 * 2**30)
            print(f"  {part} QAOA full n={n} k={k}: done", flush=True)


# ---------------------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------------------

def load() -> pd.DataFrame:
    df = pd.DataFrame([json.loads(l) for l in RUNS.read_text().splitlines() if l.strip()])
    opt = df[df["module"].isin(["exact CPU", "exact CUDA"])].groupby(["part", "instance_id"])["e"].min()
    df["e_opt"] = [opt.get((p, i), np.nan) for p, i in zip(df["part"], df["instance_id"])]
    df["optimal"] = (df["e"] - df["e_opt"]).abs() < TOL
    return df


def _tts(t_run: float, p: float) -> float:
    if p >= 1:
        return t_run
    if p <= 0:
        return math.inf
    return t_run * math.ceil(math.log(0.01) / math.log(1 - p))


def per_instance(df: pd.DataFrame) -> pd.DataFrame:
    """!@brief One row per (part, instance, module): best-setting TTS99, success, speedup vs exact CPU."""
    rows = []
    for (part, inst, n, k, module), g in df.groupby(["part", "instance_id", "n", "k", "module"]):
        if module.startswith("exact"):
            t = float(g["t"].median())
            rows.append(dict(part=part, instance_id=inst, n=n, k=k, module=module, chains=np.nan,
                             sweeps=np.nan, runs=len(g), succ=len(g), p_succ=1.0, t_run=t, tts=t))
            continue
        best = None
        for (c, s), h in g.groupby(["chains", "sweeps"], dropna=False):
            p = float(h["optimal"].mean())
            t_run = float(h["t"].median())
            cand = dict(part=part, instance_id=inst, n=n, k=k, module=module, chains=c, sweeps=s, runs=len(h),
                        succ=int(h["optimal"].sum()), p_succ=p, t_run=t_run, tts=_tts(t_run, p))
            if best is None or cand["tts"] < best["tts"]:
                best = cand
        rows.append(best)
    out = pd.DataFrame(rows)
    base = out[out["module"] == "exact CPU"].set_index(["part", "instance_id"])["tts"]
    out["speedup"] = [base.get((p, i), np.nan) / t if t and math.isfinite(t) else 0.0
                      for p, i, t in zip(out["part"], out["instance_id"], out["tts"])]
    return out


def _fit(x, y, log_x: bool = True) -> float:
    """!@brief Slope of log(y) against log(x) (polynomial exponent) or against x (per-step factor)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(y) & (y > 0)
    if ok.sum() < 3:
        return math.nan
    xs = np.log(x[ok]) if log_x else x[ok]
    return float(np.polyfit(xs, np.log(y[ok]), 1)[0])


def scaling(pi: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for module in ORDER:
        r = dict(module=module)
        sn = pi[(pi["part"] == "scale_n") & (pi["module"] == module)].sort_values("n")
        circuit = "one circuit" in module
        sk = pi[(pi["part"] == "scale_k") & (pi["module"] == module)
                & (pi["n"] == (16 if circuit else 32))].sort_values("k")
        if circuit:
            r["n_growth"] = f"x{math.exp(_fit(sn['n'], sn['t_run'], log_x=False)):.2f} per drug" if len(sn) else "--"
        elif module.startswith("Sub-QUBO"):
            # TTS99 is infinite at most n (p_succ = 0): fit the time per run, report success apart
            b = _fit(sn["n"], sn["t_run"])
            r["n_growth"] = f"~n^{b:.1f} per run" if math.isfinite(b) else "--"
        else:
            b = _fit(sn["n"], sn["tts"])
            r["n_growth"] = f"~n^{b:.1f}" if math.isfinite(b) else "--"
        f = _fit(sk["k"], sk["t_run" if circuit or module.startswith("Sub-QUBO") else "tts"], log_x=False)
        r["k_growth"] = f"x{math.exp(f):.2f} per +1 k" if math.isfinite(f) else "--"
        r["n_range"] = f"{int(sn['n'].min())}-{int(sn['n'].max())}" if len(sn) else "--"
        r["p_succ_n"] = ", ".join(f"{int(n)}:{p:.0%}" for n, p in zip(sn["n"], sn["p_succ"])) \
            if not module.startswith("exact") and len(sn) else ""
        r["big_o"] = BIG_O[module]
        rows.append(r)
    return pd.DataFrame(rows)


def _fmt_t(t: float) -> str:
    if not math.isfinite(t):
        return "never (p=0)"
    for unit, scale in (("s", 1), ("ms", 1e-3), ("us", 1e-6)):
        if t >= scale:
            return f"{t / scale:.3g} {unit}"
    return f"{t * 1e9:.3g} ns"


def _md(df: pd.DataFrame) -> str:
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def report() -> None:
    df = load()
    pi = per_instance(df)
    out = ["# All modules against the exact CPU solver\n",
           f"Generated by `python/summary_study.py` ({time.strftime('%Y-%m-%d')}), lambda = {LAMBDA:g}. "
           "One machine (RTX 3050 Ti Laptop GPU, Ryzen 5 5600H), AC power "
           f"({int(df['ac_power'].fillna(False).astype(bool).sum())} of {len(df)} runs recorded on AC). "
           "Heuristics: best setting of a small grid, TTS99 = t_run * runs needed for 99% confidence; "
           "speedup = t(exact CPU) / TTS99. Success rates with 95% Wilson intervals.\n"]
    head = pi[pi["part"] == "headline"]
    for k in sorted(head["k"].unique()):
        h = head[head["k"] == k].set_index("module").reindex([m for m in ORDER if m in set(head["module"])])
        tab = pd.DataFrame({
            "module": h.index,
            "setting": [("--" if not math.isfinite(c) else f"R={int(c)}, S={int(s)}") if module.startswith("SA")
                        else ("m=10/12, random start" + (", XY, rotate+swap, 5 kicks, 2 restarts" if "search" in module
                                                         else "") if "Sub" in module
                              else ("p=1, 8192 shots" if "QAOA" in module else "--"))
                        for module, c, s in zip(h.index, h["chains"].fillna(np.nan), h["sweeps"].fillna(np.nan))],
            "t_run": [_fmt_t(t) for t in h["t_run"]],
            "optimal": [f"{p:.0%} [{wilson(s, r)[0]:.0%}-{wilson(s, r)[1]:.0%}] ({r})"
                        for p, s, r in zip(h["p_succ"], h["succ"], h["runs"])],
            "TTS99": [_fmt_t(t) for t in h["tts"]],
            "speedup vs exact CPU": [f"{s:.3g}x" if s else "0 (never)" for s in h["speedup"]],
        })
        out.append(f"\n## Real instance (no_pk_genes), n = 21, k = {int(k)}, C(n,k) = {math.comb(21, int(k)):,}\n")
        out.append(_md(tab))
    sc = scaling(pi)
    out.append("\n## Scaling\n")
    out.append("Measured: fitted slope of log TTS99 (exact: log time) against log n (synthetic, k = 5) and "
               "against k (synthetic, n = 32); one-circuit modules: their own sweep in n (k = 5) and in k (n = 16), "
               "fitted per drug. Success rate by n for the heuristics.\n")
    out.append(_md(sc.rename(columns={"n_growth": "measured in n", "k_growth": "measured in k",
                                      "n_range": "n range", "p_succ_n": "p_succ by n",
                                      "big_o": "asymptotic cost per run"})))
    out.append(f"\n{BIG_O_NOTE}\n")
    detail = pi[pi["part"] != "headline"].sort_values(["part", "module", "n", "k"])
    detail = detail.assign(tts=[_fmt_t(t) for t in detail["tts"]], t_run=[_fmt_t(t) for t in detail["t_run"]],
                           p_succ=[f"{p:.0%}" for p in detail["p_succ"]],
                           speedup=[f"{s:.3g}" for s in detail["speedup"]])
    out.append("\n## Scaling runs (best setting per instance)\n")
    out.append(_md(detail[["part", "module", "n", "k", "chains", "sweeps", "runs", "p_succ", "t_run", "tts",
                           "speedup"]]))
    _figure(pi)
    REPORT.write_text("\n".join(out))
    print(f"wrote {REPORT.relative_to(REPO)}")


def _figure(pi: pd.DataFrame) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4))
    marks = dict(zip(ORDER, "os^vDP*hXd"))
    top = 5e3  # where "never reached the optimum" points are drawn (above every finite TTS99 measured)
    for ax, part, x in ((axes[0], "scale_n", "n"), (axes[1], "scale_k", "k")):
        sub = pi[pi["part"] == part]
        for module in ORDER:
            s = sub[sub["module"] == module].sort_values(x)
            if part == "scale_k":
                s = s[s["n"] == (16 if "one circuit" in module else 32)]
            if not len(s):
                continue
            fin = s[np.isfinite(s["tts"])]
            line, = ax.plot(fin[x], fin["tts"], "-" + marks[module], ms=4, label=module)
            never = s[~np.isfinite(s["tts"])]
            if len(never):
                ax.plot(never[x], [top] * len(never), marks[module], ms=5, mfc="none", color=line.get_color())
        ax.axhline(top, color="gray", lw=0.5, ls=":")
        ax.text(ax.get_xlim()[0], top * 1.3, "never (hollow)", fontsize=6, color="gray", va="bottom")
        ax.set_yscale("log")
        if x == "n":
            ax.set_xscale("log")
            ticks = sorted(sub["n"].unique())
            ax.set_xticks(ticks)
            shown = {12, 16, 24, 32, 48, 64, 128, 256}  # skip crowded labels (20, 22, 96, 192)
            ax.set_xticklabels([str(int(t)) if int(t) in shown else "" for t in ticks], fontsize=7)
            ax.minorticks_off()
        ax.set_xlabel("n drugs (k = 5)" if x == "n" else "k (n = 32; QAOA circuit n = 16)")
        ax.set_ylabel("time to answer, 99% (s)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(FIGS / f"{FIG_NAME}.{ext}", dpi=200)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="All modules vs the exact CPU solver, lambda fixed.")
    ap.add_argument("--report", action="store_true", help="only rebuild the report")
    ap.add_argument("--fresh", action="store_true", help="delete earlier runs first")
    ap.add_argument("--seeds", type=int, default=10, help="seeds per SA setting")
    ap.add_argument("--allow-battery", action="store_true")
    ap.add_argument("--quick", action="store_true", help="a few sizes only, to check the script")
    ap.add_argument("--circuit-n", default=None,
                    help="comma list overriding the one-circuit n sweep (k = 5), e.g. 12,16,20,24,26,28,30")
    ap.add_argument("--max-qubits", type=int, default=None,
                    help="widest single circuit (ModuleConfig.qaoa_max_qubits); 2^n x 8 bytes must fit the GPU")
    ap.add_argument("--density", type=float, default=1.0,
                    help="share of nonzero penalty pairs in the synthetic instances (1 = dense, the default; "
                         "the real data is about 0.08); < 1 writes data/summary[_ext]_d<density>_*")
    ap.add_argument("--extended", action="store_true",
                    help="more seeds, n up to 256, real k = 2..7, XY variants; writes data/summary_ext_*")
    ap.add_argument("--redo-classical", action="store_true",
                    help="drop and rerun the exact and SA runs only; keep the QAOA runs")
    args = ap.parse_args()
    global QUICK, EXT, RUNS, REPORT, FIG_NAME, CIRCUIT_N, MAX_QUBITS, DENSITY
    QUICK = args.quick
    CIRCUIT_N = tuple(int(v) for v in args.circuit_n.split(",")) if args.circuit_n else None
    MAX_QUBITS = args.max_qubits
    EXT = args.extended
    if EXT:
        RUNS = REPO / "data" / "summary_ext_runs.jsonl"
        REPORT = REPO / "data" / "summary_ext_report.md"
        FIG_NAME = "71_scaling_ext"
        if args.seeds == 10:
            args.seeds = 20
    DENSITY = args.density
    if DENSITY < 1.0:  # separate files, so dense and sparse studies never mix
        tag = f"_d{DENSITY:g}"
        RUNS = RUNS.with_name(RUNS.name.replace("_runs", f"{tag}_runs"))
        REPORT = REPORT.with_name(REPORT.name.replace("_report", f"{tag}_report"))
        FIG_NAME = FIG_NAME + tag
    if not args.report:
        if gpu_energy.on_ac_power() is False and not args.allow_battery:
            sys.exit("on battery power: timings would be wrong. Plug in, or pass --allow-battery")
        if args.fresh:
            RUNS.unlink(missing_ok=True)
        if args.redo_classical and RUNS.exists():
            keep = [l for l in RUNS.read_text().splitlines()
                    if l.strip() and json.loads(l)["module"] in ("QAOA (one circuit)", "Sub-QUBO decomposition")]
            RUNS.write_text("\n".join(keep) + "\n")
        cpu = [m for m in ("SA scalar", "SA AVX2") if _available(SA_GRID[m][0])]
        for part in ("headline", "scale_n", "scale_k"):
            print(part, flush=True)
            run_part(part, args.seeds, cpu, classical_only=args.redo_classical)
    report()


if __name__ == "__main__":
    main()
