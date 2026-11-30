"""!
@brief The effect of the overlap weight lambda on the team QAOA picks, next to the exact
       answer at the same lambda, on the real instances.

    ./run.sh --py python/qaoa_lambda_study.py            # run what is missing, then report
    ./run.sh --py python/qaoa_lambda_study.py --report   # report only, from the saved runs

For each dataset, k and lambda it runs exact search (the reference), one full QAOA circuit
(3 seeds) and decomposed QAOA from a random team (window m = 10, 3 seeds). Runs go to
data/qaoa_lambda_runs.jsonl as they finish, so an interrupted study resumes where it
stopped. The CUDA-Q worker is restarted whenever it passes --worker-max-gb (it leaks
memory per circuit). The report goes to data/qaoa_lambda_report.md and the figure to
docs/figures/53_qaoa_lambda.{png,pdf}.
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
from module_interface import ModuleConfig, recycle_isolated_workers, run_module
from stats_util import fmt_rate  # noqa: E402

RUNS_PATH = vd.REPO_ROOT / "data" / "qaoa_lambda_runs.jsonl"
REPORT_PATH = vd.REPO_ROOT / "data" / "qaoa_lambda_report.md"
FIG_DIR = vd.REPO_ROOT / "docs" / "figures"
LAMBDAS = (0.5, 1.0, 2.0, 3.0, 5.0)
GRID = {"all_targets": (2, 3), "no_pk_genes": (2, 3)}
SEEDS = (1, 2, 3)
WINDOW = 10
TOL = 1e-6


def jobs() -> list[dict]:
    out = []
    for dataset, ks in GRID.items():
        if dataset not in vd.datasets():
            continue
        for k in ks:
            for lam in LAMBDAS:
                base = dict(dataset=dataset, k=k, lam=lam)
                out.append({**base, "method": "exact", "seed": 0})
                out += [{**base, "method": "qaoa_full", "seed": s} for s in SEEDS]
                out += [{**base, "method": "qaoa_decomp", "seed": s} for s in SEEDS]
    return out


def key(job: dict) -> str:
    return "|".join(str(job[c]) for c in ("dataset", "k", "lam", "method", "seed"))


def run_job(job: dict, inst):
    if job["method"] == "exact":
        return run_module(inst, ModuleConfig(platform="exact_cpu"))
    if job["method"] == "qaoa_full":
        return run_module(inst, ModuleConfig(platform="qaoa", seed=job["seed"]))
    return run_module(inst, ModuleConfig(platform="qaoa", seed=job["seed"], qaoa_window=WINDOW,
                                         qaoa_start="random"))


def run(path: Path, worker_max_gb: float) -> None:
    done = set()
    if path.exists():
        done = {json.loads(line)["key"] for line in path.read_text().splitlines() if line.strip()}
    todo = [j for j in jobs() if key(j) not in done]
    print(f"{len(todo)} runs to do ({len(done)} already in {path.name})", flush=True)
    inputs = {}
    start = time.perf_counter()
    for i, job in enumerate(todo, 1):
        ik = (job["dataset"], job["k"], job["lam"])
        if ik not in inputs:
            inputs[ik] = vd.load_inputs(job["dataset"], k=job["k"], lam=job["lam"])
        inst = inputs[ik].instance
        r = run_job(job, inst)
        row = dict(key=key(job), **job, names=[inputs[ik].names[d] for d in r.best], result=asdict(r))
        with path.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"[{i}/{len(todo)}] {job['dataset']} k={job['k']} lam={job['lam']} {job['method']} "
              f"seed={job['seed']}: E={r.e_solver:.4f} t={r.t_kernel:.1f}s "
              f"(elapsed {time.perf_counter() - start:.0f}s)", flush=True)
        for name in recycle_isolated_workers(int(worker_max_gb * 2**30)):
            print(f"  restarted the {name} worker", flush=True)


def load(path: Path) -> pd.DataFrame:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    df = pd.DataFrame([{**{c: v for c, v in r.items() if c != "result"}, **{
        "n": r["result"]["n"], "e": r["result"]["e_solver"], "t": r["result"]["t_kernel"],
        "team": tuple(sorted(r["result"]["best"])), "extra": r["result"]["extra"]}} for r in rows])
    ref = df[df["method"] == "exact"].set_index(["dataset", "k", "lam"])
    idx = pd.MultiIndex.from_frame(df[["dataset", "k", "lam"]])
    df["e_opt"] = ref["e"].reindex(idx).to_numpy()
    df["team_opt"] = ref["team"].reindex(idx).to_numpy()
    df["optimal"] = (df["e"] - df["e_opt"]).abs() < TOL
    df["gap"] = df["e"] - df["e_opt"]
    df["valid_share"] = df["extra"].map(lambda e: e.get("valid_share", np.nan))
    return df


def summary(df: pd.DataFrame) -> pd.DataFrame:
    exact = df[df["method"] == "exact"].set_index(["dataset", "n", "k", "lam"])
    out = exact[["names", "e"]].rename(columns={"names": "exact team", "e": "E_opt"})
    out["exact team"] = out["exact team"].map(lambda ns: " + ".join(ns))
    for method, label in (("qaoa_full", "full"), ("qaoa_decomp", f"decomp m={WINDOW}")):
        g = df[df["method"] == method].groupby(["dataset", "n", "k", "lam"])
        out[f"{label}: optimal"] = g["optimal"].mean()
        out[f"{label}: mean gap"] = g["gap"].mean()
        out[f"{label}: t (s)"] = g["t"].median()
        if method == "qaoa_full":
            out["full: valid share"] = g["valid_share"].mean()
            out["full: modal team"] = g["names"].agg(
                lambda s: " + ".join(pd.Series([tuple(x) for x in s]).mode().iloc[0]) or "(no valid sample)")
    return out.reset_index()


def _md(df: pd.DataFrame) -> str:
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    for _, row in df.iterrows():
        cells = []
        for c, v in row.items():
            if isinstance(v, float):
                cells.append("" if np.isnan(v) else (f"{v:.0%}" if "optimal" in c or "share" in c else f"{v:.4g}"))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def report(df: pd.DataFrame, path: Path, runs_path: Path) -> str:
    s = summary(df)
    changes = []
    for (ds, k), g in s.groupby(["dataset", "k"]):
        teams = list(dict.fromkeys(g.sort_values("lam")["exact team"]))
        changes.append(f"- **{ds}, k = {k}**: {len(teams)} distinct exact team(s) over λ ∈ "
                       f"{{{', '.join(f'{x:g}' for x in LAMBDAS)}}}: " + "; ".join(teams) + ".")
    full = df[df["method"] == "qaoa_full"]
    dec = df[df["method"] == "qaoa_decomp"]
    by_lam = (df[df["method"] != "exact"].groupby(["method", "lam"])["optimal"]
                .agg(lambda o: fmt_rate(int(o.sum()), len(o))).unstack(0)
                .rename(columns=lambda m: f"{m}: optimal [95% CI]"))
    try:
        rel = runs_path.resolve().relative_to(vd.REPO_ROOT)
    except ValueError:
        rel = runs_path
    lines = [
        "# QAOA: effect of λ on the chosen combination",
        "",
        f"Generated by `python/qaoa_lambda_study.py` from `{rel}` ({len(df)} runs). For each "
        f"dataset, k and λ: exact search (the reference), one full QAOA circuit (p = 1, {len(SEEDS)} seeds) "
        f"and decomposed QAOA from a random team (m = {WINDOW}, {len(SEEDS)} seeds). \"optimal\" is the share of "
        "seeds whose best valid sample is the exact optimum. \"valid share\" is the share of the full circuit's "
        "shots that pick exactly k drugs.",
        "",
        "## Headline",
        "",
        f"- Full circuit: optimal in {fmt_rate(int(full['optimal'].sum()), len(full))} runs. "
        f"Decomposed: {fmt_rate(int(dec['optimal'].sum()), len(dec))}. Intervals: 95% Wilson.",
        "- Optimal share by λ (rows) and method (columns):",
        "",
        _md(by_lam.reset_index().rename(columns={"lam": "λ"})),
        "",
        "## How λ changes the exact team",
        "",
        *changes,
        "",
        "## Per instance and λ",
        "",
        _md(s),
        "",
        "Figure: `docs/figures/53_qaoa_lambda.*`.",
        "",
    ]
    text = "\n".join(lines)
    path.write_text(text)
    return text


def figure(df: pd.DataFrame):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = sorted({(d, k) for d, k in zip(df["dataset"], df["k"])})
    fig, axes = plt.subplots(1, len(groups), figsize=(4.2 * len(groups), 4), sharey=True, squeeze=False)
    for ax, (ds, k) in zip(axes[0], groups):
        sub = df[(df["dataset"] == ds) & (df["k"] == k)]
        for method, marker, color in (("qaoa_full", "D", "#c44e52"), ("qaoa_decomp", "^", "#4c72b0")):
            g = sub[sub["method"] == method].groupby("lam")["optimal"].mean()
            ax.plot(g.index, g.values, marker=marker, color=color,
                    label="full circuit" if method == "qaoa_full" else f"decomp m={WINDOW}")
        n = int(sub["n"].iloc[0])
        ax.set(title=f"{ds} (n={n}, k={k})", xlabel="λ", xscale="log", ylim=(-0.05, 1.05))
        ax.set_xticks(LAMBDAS, [f"{x:g}" for x in LAMBDAS])
        ax.grid(True, alpha=0.3)
    axes[0][0].set_ylabel("share of seeds at the exact optimum")
    axes[0][0].legend(fontsize=8)
    fig.suptitle("QAOA vs. λ: how often the chosen team is the exact optimum")
    fig.tight_layout()
    return {"53_qaoa_lambda": fig}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Effect of lambda on the QAOA answer.")
    p.add_argument("--report", action="store_true", help="only build the report and figure")
    p.add_argument("--runs", type=Path, default=RUNS_PATH)
    p.add_argument("--worker-max-gb", type=float, default=2.0)
    args = p.parse_args(argv)
    if not args.report:
        run(args.runs, args.worker_max_gb)
    df = load(args.runs)
    print(report(df, REPORT_PATH, args.runs))
    import visualize as mv
    written = mv.save(figure(df), FIG_DIR)
    print(f"wrote {len(written)} figure files to {FIG_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
