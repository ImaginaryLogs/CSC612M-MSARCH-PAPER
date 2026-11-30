"""!
@brief Does the XY mixer and the improved decomposition search raise QAOA's success rate?

    ./run.sh --py python/qaoa_improvements_study.py            # ~30 min on the RTX 3050 Ti laptop
    ./run.sh --py python/qaoa_improvements_study.py --report   # rebuild the report only

  A. One circuit, standard (X mixer + penalty) vs xy (Dicke start + XY mixer, no penalty),
     p = 1, 5 seeds, on the real instances (lambda = 2).
  B. Decomposition search variants, windows solved exactly (qaoa_inner="exact"; the
     ablation showed exact and QAOA windows end in the same place), 20 seeds, random start:
       base     the original loop (random outsiders, join impact)
       +window  rotate through outsiders, swap impact
       +kicks   ... plus 10 kicks of 2 drugs (iterated local search)
       +restart ... plus 4 restarts
  C. The same with real circuits (qaoa_ansatz="xy" windows): base vs a lighter
     "+kicks +restart" (5 kicks, 2 restarts), 3 seeds, to confirm B and measure time.

Outputs: data/qaoa_improvements_runs.jsonl, data/qaoa_improvements_report.md,
docs/figures/54_qaoa_improvements.*
@see docs/modules/qaoa-cudaq.md
"""
from __future__ import annotations

import argparse
import json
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
from stats_util import fmt_rate  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
RUNS = REPO / "data" / "qaoa_improvements_runs.jsonl"
REPORT = REPO / "data" / "qaoa_improvements_report.md"
FIGS = REPO / "docs" / "figures"
LAMBDA = 2.0
TOL = 1e-6

VARIANTS = {
    "base": dict(),
    "+window": dict(qaoa_window_rule="rotate", qaoa_impact="swap"),
    "+kicks": dict(qaoa_window_rule="rotate", qaoa_impact="swap", qaoa_kicks=10),
    "+restart": dict(qaoa_window_rule="rotate", qaoa_impact="swap", qaoa_kicks=10, qaoa_restarts=4),
}
VARIANTS_QAOA = {
    "base": dict(),
    "+kicks +restart (light)": dict(qaoa_window_rule="rotate", qaoa_impact="swap", qaoa_kicks=5,
                                    qaoa_restarts=2),
}


def _real():
    out = []
    for dataset, ks in (("all_targets", (3, 5)), ("no_pk_genes", (3, 5, 7))):
        if dataset in vd.datasets():
            out += [vd.load_inputs(dataset, k=k, lam=LAMBDA).instance for k in ks]
    return out


def _done() -> set:
    if not RUNS.exists():
        return set()
    return {json.loads(l)["key"] for l in RUNS.read_text().splitlines() if l.strip()}


def _run(key: str, part: str, label: str, inst, cfg: dict, done: set, opt: float) -> None:
    if key in done:
        return
    r = run_module(inst, ModuleConfig(platform="qaoa", **cfg))
    dec = r.extra.get("decomposition") or {}
    row = dict(key=key, part=part, label=label, instance_id=inst.id, n=inst.n, k=inst.k, seed=cfg.get("seed"),
               e=r.e_solver, e_opt=opt, optimal=abs(r.e_solver - opt) < TOL if r.best else False,
               valid_share=r.extra.get("valid_share"), t=r.t_kernel, rounds=dec.get("rounds"),
               kicks=dec.get("kicks"), windows=r.extra.get("subproblems"),
               two_q=r.extra.get("two_q_gates_per_layer"), ac_power=gpu_energy.on_ac_power())
    with RUNS.open("a") as f:
        f.write(json.dumps(row) + "\n")
    recycle_isolated_workers(2 * 2**30)


def run() -> None:
    done = _done()
    opt_cache: dict[str, float] = {}

    def opt_of(inst) -> float:
        if inst.id not in opt_cache:
            opt_cache[inst.id] = run_module(inst, ModuleConfig(platform="exact_cpu")).e_solver
        return opt_cache[inst.id]

    print("A. one circuit: standard vs xy", flush=True)
    for inst in _real():
        for ansatz in ("standard", "xy"):
            for seed in range(1, 6):
                _run(f"A|{inst.id}|{ansatz}|{seed}", "A", ansatz, inst, dict(seed=seed, qaoa_ansatz=ansatz), done,
                     opt_of(inst))
        print(f"  {inst.id}", flush=True)

    print("B. decomposition search, exact windows", flush=True)
    b_inst = [synthetic_instance(n, 5, lam=LAMBDA, seed=21) for n in (16, 32, 64, 128)]
    b_inst += [i for i in _real() if i.n == 21 and i.k == 7]
    for inst in b_inst:
        m = 12 if inst.k >= 7 else 10
        for label, extra in VARIANTS.items():
            for seed in range(1, 21):
                cfg = dict(seed=seed, qaoa_window=m, qaoa_start="random", qaoa_inner="exact", **extra)
                _run(f"B|{inst.id}|{label}|{seed}", "B", label, inst, cfg, done, opt_of(inst))
        print(f"  {inst.id}", flush=True)

    print("C. decomposition search, xy circuits in the windows", flush=True)
    c_inst = [i for i in _real() if i.n == 21 and i.k == 7] + [synthetic_instance(n, 5, lam=LAMBDA, seed=21)
                                                               for n in (32, 64)]
    for inst in c_inst:
        m = 12 if inst.k >= 7 else 10
        for label, extra in VARIANTS_QAOA.items():
            for seed in range(1, 4):
                cfg = dict(seed=seed, qaoa_window=m, qaoa_start="random", qaoa_ansatz="xy", **extra)
                _run(f"C|{inst.id}|{label}|{seed}", "C", label, inst, cfg, done, opt_of(inst))
            print(f"  {inst.id} {label}", flush=True)


def _md(df: pd.DataFrame) -> str:
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def report() -> None:
    df = pd.DataFrame([json.loads(l) for l in RUNS.read_text().splitlines() if l.strip()])
    out = ["# QAOA improvements: XY mixer and decomposition search\n",
           f"Generated by `python/qaoa_improvements_study.py` ({time.strftime('%Y-%m-%d')}), lambda = {LAMBDA:g}. "
           "Optimal rates with 95% Wilson intervals.\n"]

    a = df[df["part"] == "A"]
    if len(a):
        rows = []
        for (inst, n, k), g in a.groupby(["instance_id", "n", "k"]):
            row = dict(instance=inst, n=n, k=k)
            for ans in ("standard", "xy"):
                h = g[g["label"] == ans]
                row[f"{ans} optimal"] = fmt_rate(int(h["optimal"].sum()), len(h))
                row[f"{ans} valid shots"] = f"{h['valid_share'].mean():.1%}"
                row[f"{ans} t (s)"] = f"{h['t'].median():.1f}"
                row[f"{ans} 2q/layer"] = int(h["two_q"].median())
            rows.append(row)
        out.append("## A. One circuit (p = 1): standard vs XY mixer from a Dicke state\n")
        out.append(_md(pd.DataFrame(rows)))
        tot = {ans: a[a["label"] == ans] for ans in ("standard", "xy")}
        out.append("\nPooled: " + "; ".join(f"{ans} {fmt_rate(int(h['optimal'].sum()), len(h))}"
                                             for ans, h in tot.items()) + "\n")

    for part, title, labels in (("B", "B. Decomposition search, exact windows, random start, 20 seeds", VARIANTS),
                                ("C", "C. Decomposition search, XY-mixer circuits in the windows, 3 seeds",
                                 VARIANTS_QAOA)):
        b = df[df["part"] == part]
        if not len(b):
            continue
        rows = []
        for (inst, n, k), g in b.groupby(["instance_id", "n", "k"], sort=False):
            row = dict(instance=inst, n=n, k=k)
            for lab in labels:
                h = g[g["label"] == lab]
                if len(h):
                    row[lab] = fmt_rate(int(h["optimal"].sum()), len(h))
                    row[f"{lab} t (s)"] = f"{h['t'].median():.3g}"
            rows.append(row)
        out.append(f"\n## {title}\n")
        out.append(_md(pd.DataFrame(rows).sort_values(["n", "k"])))
        pooled = "; ".join(f"{lab} {fmt_rate(int(b[b['label'] == lab]['optimal'].sum()), int((b['label'] == lab).sum()))}"
                           for lab in labels if (b["label"] == lab).any())
        out.append(f"\nPooled: {pooled}\n")
    _figure(df)
    REPORT.write_text("\n".join(out))
    print(f"wrote {REPORT.relative_to(REPO)}")


def _figure(df: pd.DataFrame) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    a = df[df["part"] == "A"]
    if len(a):
        g = a.groupby(["n", "k", "label"])["optimal"].mean().unstack("label")
        idx = np.arange(len(g))
        for o, lab in ((-0.2, "standard"), (0.2, "xy")):
            if lab in g:
                axes[0].bar(idx + o, 100 * g[lab], 0.4, label=lab)
        axes[0].set_xticks(idx, [f"n={n}\nk={k}" for n, k in g.index], fontsize=7)
        axes[0].set_ylabel("optimal runs (%)")
        axes[0].set_title("one circuit, p = 1", fontsize=9)
        axes[0].set_ylim(0, 125)
        axes[0].set_yticks([0, 20, 40, 60, 80, 100])
        axes[0].legend(fontsize=7, ncol=2, loc="upper center")
    b = df[df["part"] == "B"]
    if len(b):
        g = b.groupby(["n", "label"])["optimal"].mean().unstack("label")
        for lab in VARIANTS:
            if lab in g:
                axes[1].plot(g.index, 100 * g[lab], "-o", ms=4, label=lab)
        axes[1].set_xscale("log")
        axes[1].set_xticks(sorted(g.index), [str(int(v)) for v in sorted(g.index)])
        axes[1].minorticks_off()
        axes[1].set_xlabel("n drugs")
        axes[1].set_ylabel("optimal runs (%)")
        axes[1].set_title("decomposition search (exact windows)", fontsize=9)
        axes[1].legend(fontsize=7)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIGS / f"54_qaoa_improvements.{ext}", dpi=200)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="XY mixer and decomposition-search study.")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--fresh", action="store_true")
    args = ap.parse_args()
    if not args.report:
        if args.fresh:
            RUNS.unlink(missing_ok=True)
        run()
    report()


if __name__ == "__main__":
    main()
