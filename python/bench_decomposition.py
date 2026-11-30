"""!
@brief Performance study of Sub-QUBO decomposition for the "qaoa" platform: decomposed
       QAOA vs. one full circuit, simulated annealing and exact search, on the real
       instances and on synthetic instances past the 26-qubit limit.

    ./run.sh --py python/bench_decomposition.py            # run what is missing, then report
    ./run.sh --py python/bench_decomposition.py --report   # report only, from the saved runs
    ./run.sh --py python/bench_decomposition.py --quick    # small grid (smoke test)

Runs go to data/qaoa_decomp_runs.jsonl as they finish (one JSON line each), so an
interrupted study resumes where it stopped. The report goes to
data/qaoa_decomposition_report.md and the figures to docs/figures/5*_*.{png,pdf}.
@see docs/modules/qaoa-cudaq.md
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

import viz_data as vd
from data_collectors import Instance, synthetic_instance
from module_interface import ModuleConfig, recycle_isolated_workers, run_module
from stats_util import fmt_rate, wilson  # noqa: E402

RUNS_PATH = vd.REPO_ROOT / "data" / "qaoa_decomp_runs.jsonl"
REPORT_PATH = vd.REPO_ROOT / "data" / "qaoa_decomposition_report.md"
FIG_DIR = vd.REPO_ROOT / "docs" / "figures"
## Same tolerance as viz_data.load_history(): a run is optimal when within this of the optimum.
TOL = 1e-6
## SA settings of the baseline (the 4 x 1000 runs in data/real_runs.jsonl).
SA = dict(chains=4, sweeps=1000, T0=vd.DEFAULT_T0, T1=vd.DEFAULT_T1)
## The CUDA-Q worker leaks memory per circuit; restart it once it passes this (GiB).
WORKER_MAX_GB = 2.0


# ---- the grid ----------------------------------------------------------------------------

def instances(quick: bool) -> list[tuple[str, Instance]]:
    """!
    @brief (group, instance) pairs: "real" (cached datasets, if present) and "scaling" (synthetic, k = 5).
    """
    out = []
    real = {"no_pk_genes": (3, 5, 7), "all_targets": (3, 5)}
    if quick:
        real = {"no_pk_genes": (3,)}
    for dataset, ks in real.items():
        if dataset in vd.datasets():
            for k in ks:
                out.append(("real", vd.load_inputs(dataset, k=k).instance))
    for n in ((16, 32) if quick else (16, 24, 32, 40, 48, 64)):
        out.append(("scaling", synthetic_instance(n, 5, seed=11)))
    return out


def jobs(group: str, inst: Instance, quick: bool) -> list[dict]:
    """!
    @brief Every run of one instance: exact (the optimum), SA, full-circuit QAOA (n <= 24),
           and decomposed QAOA over windows x starts x seeds.
    """
    seeds = (1, 2) if quick else (1, 2, 3, 4, 5)
    out = [dict(method="exact", seed=0)]
    out += [dict(method="sa", seed=s) for s in seeds]
    if inst.n <= 21:
        out += [dict(method="qaoa_full", seed=s) for s in seeds[:3]]
    elif inst.n <= 24 and not quick:
        out += [dict(method="qaoa_full", seed=1)]  # one run: ~2 min on the RTX 3050 Ti
    if group == "real":
        windows, starts = ((8,) if quick else (8, 10, 12)), ("random", "greedy")
    else:
        windows, starts = ((10,) if quick else (8, 10)), ("random",)
    out += [dict(method="qaoa_decomp", window=w, start=st, seed=s)
            for w in windows for st in starts for s in seeds]
    return out


def key(group: str, inst: Instance, job: dict) -> str:
    return "|".join([group, inst.id, job["method"], str(job.get("window", "")),
                     job.get("start", ""), str(job["seed"])])


def run_job(inst: Instance, job: dict):
    m = job["method"]
    if m == "exact":
        return run_module(inst, ModuleConfig(platform="exact_cpu"))
    if m == "sa":
        return run_module(inst, ModuleConfig(platform="scalar", seed=job["seed"], **SA))
    if m == "qaoa_full":
        return run_module(inst, ModuleConfig(platform="qaoa", seed=job["seed"]))
    return run_module(inst, ModuleConfig(platform="qaoa", seed=job["seed"], qaoa_window=job["window"],
                                         qaoa_start=job["start"]))


def run(quick: bool, path: Path = RUNS_PATH, worker_max_gb: float = WORKER_MAX_GB) -> None:
    """!
    @brief Runs every job not yet in `path`, appending each result as it finishes.
    """
    done = set()
    if path.exists():
        done = {json.loads(line)["key"] for line in path.read_text().splitlines() if line.strip()}
    todo = [(g, inst, j) for g, inst in instances(quick) for j in jobs(g, inst, quick)
            if key(g, inst, j) not in done]
    print(f"{len(todo)} runs to do ({len(done)} already in {path.name})", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    for i, (group, inst, job) in enumerate(todo, 1):
        t = time.perf_counter()
        r = run_job(inst, job)
        row = dict(key=key(group, inst, job), group=group, method=job["method"], window=job.get("window"),
                   start=job.get("start"), wall=time.perf_counter() - t, result=asdict(r))
        with path.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"[{i}/{len(todo)}] {inst.id} {job['method']} w={job.get('window')} {job.get('start')} "
              f"seed={job['seed']}: E={r.e_solver:.4f} t={r.t_kernel:.2f}s "
              f"(elapsed {time.perf_counter() - start:.0f}s)", flush=True)
        for name in recycle_isolated_workers(int(worker_max_gb * 2**30)):
            print(f"  restarted the {name} worker (over {worker_max_gb:g} GiB)", flush=True)


# ---- analysis ----------------------------------------------------------------------------

def load(path: Path = RUNS_PATH) -> pd.DataFrame:
    """!
    @brief The saved runs, one row each, with the instance's optimum and the derived metrics:
           optimal, gap (E - E_opt), closed (share of the start-to-optimum gap closed; decomposition only).
    """
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    df = pd.DataFrame([{**{k: v for k, v in r.items() if k != "result"}, **r["result"]} for r in rows])
    opt = df[df["method"] == "exact"].set_index("instance_id")["e_solver"]
    df["e_opt"] = df["instance_id"].map(opt)
    df["gap"] = df["e_solver"] - df["e_opt"]
    df["optimal"] = df["gap"].abs() < TOL
    dec = df["extra"].map(lambda e: e.get("decomposition") or {})
    df["start_energy"] = dec.map(lambda d: d.get("start_energy", np.nan))
    df["rounds"] = dec.map(lambda d: d.get("rounds", np.nan))
    df["improvements"] = dec.map(lambda d: d.get("improvements", np.nan))
    df["qubits"] = df["extra"].map(lambda e: e.get("qubits", np.nan))
    df["n_evals"] = df["extra"].map(lambda e: e.get("n_evals", np.nan))
    span = df["start_energy"] - df["e_opt"]
    df["closed"] = np.where(span > TOL, (df["start_energy"] - df["e_solver"]) / span, np.nan)
    df["label"] = [m if m != "qaoa_decomp" else f"decomp m={int(w)} {s}"
                   for m, w, s in zip(df["method"], df["window"].fillna(0), df["start"].fillna(""))]
    df["dataset"] = df["instance_id"].map(_dataset)
    return df


def _dataset(instance_id: str) -> str:
    if instance_id.startswith("real_extended_n21"):
        return "no_pk_genes"
    if instance_id.startswith("real_extended_n16"):
        return "all_targets"
    return "synthetic"


def summary(df: pd.DataFrame) -> pd.DataFrame:
    """!
    @brief One row per (instance, solver setting): runs, optimal share, mean gap, median
           kernel time, rounds and circuit evaluations.
    """
    g = df.groupby(["group", "dataset", "instance_id", "n", "k", "label"], as_index=False)
    out = g.agg(runs=("optimal", "size"), optimal=("optimal", "mean"), mean_gap=("gap", "mean"),
                t_median=("t_kernel", "median"), rounds=("rounds", "mean"),
                improvements=("improvements", "mean"), closed=("closed", "mean"),
                n_evals=("n_evals", "median"), qubits=("qubits", "max"))
    order = {"exact": 0, "sa": 1, "qaoa_full": 2}
    out["_o"] = out["label"].map(lambda s: order.get(s, 3))
    return out.sort_values(["group", "n", "k", "_o", "label"]).drop(columns="_o").reset_index(drop=True)


def _ci(successes: int, runs: int) -> str:
    """!@brief "[lo-hi]" 95% Wilson interval in percent."""
    lo, hi = wilson(int(successes), int(runs))
    return f"[{100 * lo:.0f}-{100 * hi:.0f}]"


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(vd.REPO_ROOT))
    except ValueError:
        return str(path)


def _md(df: pd.DataFrame, floatfmt: dict) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if isinstance(v, float):
                cells.append("" if np.isnan(v) else format(v, floatfmt.get(c, ".3g")))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def report(df: pd.DataFrame, path: Path = REPORT_PATH, runs_path: Path = RUNS_PATH) -> str:
    """!
    @brief Writes the Markdown report and returns it.
    """
    s = summary(df)
    fmt = {"optimal": ".0%", "mean_gap": ".4f", "t_median": ".3g", "rounds": ".1f",
           "improvements": ".1f", "closed": ".0%", "n_evals": ".0f", "qubits": ".0f"}
    target = next((e.get("target") for e in df["extra"] if e.get("target")), "unknown")
    dec = df[df["method"] == "qaoa_decomp"]
    full = df[df["method"] == "qaoa_full"]

    by_window = (dec.groupby(["group", "window", "start"], as_index=False)
                    .agg(runs=("optimal", "size"), optimal=("optimal", "mean"), mean_gap=("gap", "mean"),
                         t_median=("t_kernel", "median"), rounds=("rounds", "mean"),
                         closed=("closed", "mean")))
    by_window["window"] = by_window["window"].astype(int)
    by_window.insert(5, "optimal_95ci", [_ci(round(o * r), r) for o, r in zip(by_window["optimal"], by_window["runs"])])

    real = s[s["group"] == "real"].drop(columns=["group"])
    scaling = s[s["group"] == "scaling"].drop(columns=["group", "dataset"])

    def rate(frame):
        return fmt_rate(int(frame["optimal"].sum()), len(frame)) if len(frame) else "no runs"

    rnd = dec[dec["start"] == "random"]
    grd = dec[dec["start"] == "greedy"]
    lines = [
        "# Sub-QUBO decomposition: performance",
        "",
        f"Generated by `python/bench_decomposition.py` from `{_rel(runs_path)}` "
        f"({len(df)} runs; CUDA-Q target `{target}`). Times are `t_kernel`, the whole native solve in seconds. "
        "\"optimal\" means the run matched the exact optimum, and \"gap\" is E − E_opt (0 is best). "
        "\"closed\" is the share of the start team's gap to the optimum that the rounds closed.",
        "",
        "## Headline",
        "",
        f"- Decomposed QAOA from a **random** team reached the optimum in {rate(rnd)} runs; "
        f"from the **greedy** team, {rate(grd)}.",
        f"- One **full circuit** (n ≤ 24 only) reached it in {rate(full)} runs.",
        f"- Decomposition kept every circuit at ≤ {int(dec['qubits'].max()) if len(dec) else 0} qubits, "
        f"up to n = {int(df['n'].max())} drugs (the single-circuit limit is 26).",
        "- The greedy start is often optimal already, so greedy-start runs mostly measure greedy. "
        "Random-start runs measure what the QAOA windows contribute.",
        "",
        "## By window size and start",
        "",
        _md(by_window, fmt),
        "",
        "## Real instances",
        "",
        _md(real, fmt),
        "",
        "## Scaling (synthetic, k = 5, random start)",
        "",
        _md(scaling, fmt),
        "",
        "Figures: `docs/figures/50_decomp_quality.*`, `51_decomp_time.*`, `52_decomp_rounds.*`.",
        "",
    ]
    text = "\n".join(lines)
    path.write_text(text)
    return text


# ---- figures -----------------------------------------------------------------------------

def figures(df: pd.DataFrame) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import visualize as mv

    figs = {}
    dec = df[df["method"] == "qaoa_decomp"]

    # 50: quality per instance and solver
    real = df[df["group"] == "real"]
    labels = sorted(real["label"].unique(), key=lambda s: ({"exact": 0, "sa": 1, "qaoa_full": 2}.get(s, 3), s))
    insts = sorted(real["instance_id"].unique(), key=lambda i: (real[real.instance_id == i].n.iloc[0],
                                                                real[real.instance_id == i].k.iloc[0]))
    fig, (ax_o, ax_g) = plt.subplots(1, 2, figsize=(15, 5.2))
    width = 0.8 / max(len(labels), 1)
    cmap = plt.get_cmap("tab10")
    for j, lab in enumerate(labels):
        sub = real[real["label"] == lab].groupby("instance_id")
        opt, gap = sub["optimal"].mean(), sub["gap"].mean()
        x = [i + j * width for i, inst in enumerate(insts) if inst in opt.index]
        ax_o.bar(x, [opt[i] for i in insts if i in opt.index], width, label=lab, color=cmap(j % 10))
        ax_g.bar(x, [gap[i] for i in insts if i in gap.index], width, label=lab, color=cmap(j % 10))
    names = [f"n={real[real.instance_id == i].n.iloc[0]}, k={real[real.instance_id == i].k.iloc[0]}" for i in insts]
    for ax, title, ylab in ((ax_o, "share of runs at the optimum", "optimal share"),
                            (ax_g, "mean gap to the optimum (0 = optimal)", "E − E_opt")):
        ax.set_xticks([i + 0.4 - width / 2 for i in range(len(insts))], names)
        ax.set(title=title, ylabel=ylab)
    ax_o.set_ylim(0, 1.05)
    ax_o.legend(fontsize=7, ncol=2, loc="lower left")
    fig.suptitle("Real instances: solution quality by solver (decomp = Sub-QUBO decomposition, window m)")
    fig.tight_layout()
    figs["50_decomp_quality"] = fig

    # 51: time vs n
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for lab, marker, color in (("exact", "s", mv.PLATFORM_COLORS["exact_cpu"]),
                               ("sa", "o", mv.PLATFORM_COLORS["scalar"]),
                               ("qaoa_full", "D", "#c44e52")):
        g = df[df["label"] == lab].groupby("n")["t_kernel"].median()
        if len(g):
            ax.semilogy(g.index, g.values, marker=marker, color=color, label=lab)
    for w, ls in zip(sorted(dec["window"].dropna().unique()), ("-", "--", ":")):
        g = dec[(dec["window"] == w) & (dec["start"] == "random")].groupby("n")["t_kernel"].median()
        ax.semilogy(g.index, g.values, marker="^", ls=ls, color=mv.PLATFORM_COLORS["qaoa"],
                    label=f"decomp m={int(w)} (random start)")
    ax.axvline(26, color="gray", ls=":", lw=1)
    ax.text(26.3, ax.get_ylim()[1] * 0.5, "26-qubit limit\nof one circuit", fontsize=8, color="gray", va="top")
    ax.set(xlabel="drugs n", ylabel="median kernel time (s)",
           title="Time vs. problem size: one circuit grows as 2^n, decomposition stays flat")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    figs["51_decomp_time"] = fig

    # 52: rounds / progress
    fig, (ax_r, ax_c) = plt.subplots(1, 2, figsize=(13, 4.8))
    rnd = dec[dec["start"] == "random"]
    for w, color in zip(sorted(rnd["window"].dropna().unique()), plt.get_cmap("viridis")(np.linspace(0.1, 0.8, 3))):
        g = rnd[rnd["window"] == w].groupby("n").agg(rounds=("rounds", "mean"), impr=("improvements", "mean"),
                                                     closed=("closed", "mean"))
        ax_r.plot(g.index, g["rounds"], "o-", color=color, label=f"m={int(w)}: rounds")
        ax_r.plot(g.index, g["impr"], "s--", color=color, label=f"m={int(w)}: improving rounds")
        ax_c.plot(g.index, g["closed"], "o-", color=color, label=f"m={int(w)}")
    ax_r.set(xlabel="drugs n", ylabel="rounds (mean)", title="Decomposition rounds (random start)")
    ax_c.set(xlabel="drugs n", ylabel="share of the start-to-optimum gap closed", ylim=(0, 1.05),
             title="Progress from a random team")
    for ax in (ax_r, ax_c):
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    figs["52_decomp_rounds"] = fig
    return figs


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Sub-QUBO decomposition performance study.")
    p.add_argument("--report", action="store_true", help="only build the report and figures from saved runs")
    p.add_argument("--quick", action="store_true", help="a small grid (smoke test)")
    p.add_argument("--runs", type=Path, default=RUNS_PATH)
    p.add_argument("--worker-max-gb", type=float, default=WORKER_MAX_GB,
                   help="restart the CUDA-Q worker once its memory passes this (it leaks per circuit)")
    args = p.parse_args(argv)
    if not args.report:
        run(args.quick, args.runs, args.worker_max_gb)
    df = load(args.runs)
    print(report(df, runs_path=args.runs))
    import visualize as mv
    written = mv.save(figures(df), FIG_DIR)
    print(f"wrote {len(written)} figure files to {FIG_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
