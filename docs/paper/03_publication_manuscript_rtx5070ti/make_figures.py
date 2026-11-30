"""Draws the three RTX 5070 Ti figures of this paper from one run of the evaluation pipeline.

usage: python make_figures.py <run folder, e.g. data/evaluation/full-YYYYMMDD-HHMMSS>

Reads exact_timing.csv, timing.csv, cpu_setup.csv and tta.csv, writes figures/*.pdf.
"""
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter

RUN = Path(sys.argv[1])
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)

# one fixed colour, marker and line style per solver, so identity never rests on colour alone
STYLE = {
    "scalar": ("C (scalar)", "#2a78d6", "o", "-"),
    "avx2": ("AVX2", "#eb6834", "s", "-"),
    "cuda": ("CUDA v1", "#1baf7a", "^", "-"),
    "cuda_v2": ("CUDA v2", "#6250d6", "D", "-"),
    "exact_cpu": ("exact, C++", "#2a78d6", "o", "-"),
    "exact_avx2": ("exact, AVX2", "#eb6834", "s", "-"),
    "exact_cuda": ("exact, CUDA", "#1baf7a", "^", "-"),
}
plt.rcParams.update({
    "font.family": "serif", "font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5,
    "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "grid.color": "#e4e3df",
    "grid.linewidth": 0.5, "lines.linewidth": 1.4, "lines.markersize": 3.8, "pdf.fonttype": 42,
})


def load(name):
    with (RUN / name).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def line(ax, x, y, key, **extra):
    label, colour, marker, dash = STYLE[key]
    options = dict(color=colour, marker=marker, linestyle=dash, label=label)
    options.update(extra)
    ax.plot(x, y, **options)


def log_axes(ax, ticks, xlabel):
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(ticks, [f"{t:,}" for t in ticks])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(xlabel)
    ax.grid(True, which="major")


SIZES = [128, 256, 512, 1024, 2048]

# exact search, whole call, k = 3
exact = {(int(r["n"]), int(r["k"]), r["platform"]): float(r["total_median"]) for r in load("exact_timing.csv")}
fig, ax = plt.subplots(figsize=(3.4, 2.3), layout="constrained")
for key in ("exact_cpu", "exact_avx2", "exact_cuda"):
    line(ax, SIZES, [exact[n, 3, key] * 1e3 for n in SIZES], key)
log_axes(ax, SIZES, "drugs $n$  ($k = 3$)")
ax.set_ylabel("whole call (ms)")
ax.legend(frameon=False)
fig.savefig(OUT / "80_rtx5070ti_exact.pdf")
plt.close(fig)

# annealing throughput against the number of chains, k = 5, whole solver call
timing = [r for r in load("timing.csv") if r["k"] == "5"]
limit = {(int(r["n"]), r["platform"]): float(r["many_chain_msteps_per_s"])
         for r in load("cpu_setup.csv") if r["k"] == "5"}
PANELS = [128, 512, 2048]
fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.3), sharey=True, layout="constrained")
for ax, n in zip(axes, PANELS):
    for key in ("scalar", "avx2", "cuda", "cuda_v2"):
        rows = sorted((int(r["chains"]), float(r["msteps_per_s_solve"])) for r in timing
                      if int(r["n"]) == n and r["platform"] == key)
        line(ax, [c for c, _ in rows], [m for _, m in rows], key)
        if key in ("scalar", "avx2"):  # estimate for many chains, from the setup + per-chain fit
            ax.plot([64, 16384], [limit[n, key]] * 2, color=STYLE[key][1], linestyle=(0, (2, 2)),
                    linewidth=1.0, label=f"{STYLE[key][0]}, many chains (estimate)")
    log_axes(ax, [1, 64, 4096] if n != 128 else [1, 64, 4096], "chains")
    ax.set_title(f"$n$ = {n:,}")
axes[0].set_ylabel("million proposals/s")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False)
fig.set_size_inches(7.1, 2.65)
fig.savefig(OUT / "81_rtx5070ti_throughput.pdf")
plt.close(fig)

# time to answer (99% confidence) against n, one panel per k, with the fastest exact search
tta = {(int(r["n"]), int(r["k"]), r["platform"]): r for r in load("tta.csv")}
fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.3), sharey=True, layout="constrained")
for ax, k in zip(axes, (3, 5, 8)):
    for key in ("scalar", "avx2", "cuda", "cuda_v2"):
        line(ax, SIZES, [float(tta[n, k, key]["t_answer"]) * 1e3 for n in SIZES], key)
    have = [n for n in SIZES if any((n, k, p) in exact for p in ("exact_cpu", "exact_avx2", "exact_cuda"))]
    if have:
        best = [min(exact[n, k, p] for p in ("exact_cpu", "exact_avx2", "exact_cuda") if (n, k, p) in exact)
                for n in have]
        ax.plot(have, [t * 1e3 for t in best], color="#0b0b0b", linestyle=(0, (4, 2)), marker="x",
                label="fastest exact search, whole call")
    log_axes(ax, SIZES, "drugs $n$")
    ax.set_xticks(SIZES, ["128", "256", "512", "1k", "2k"])
    ax.set_title(f"$k$ = {k}")
axes[0].set_ylabel("time to answer (ms)")
handles, labels = axes[1].get_legend_handles_labels()
fig.legend(handles, labels, loc="outside lower center", ncols=5, frameon=False)
fig.set_size_inches(7.1, 2.55)
fig.savefig(OUT / "82_rtx5070ti_tta.pdf")
plt.close(fig)
print("wrote", *sorted(p.name for p in OUT.glob("8*.pdf")))
