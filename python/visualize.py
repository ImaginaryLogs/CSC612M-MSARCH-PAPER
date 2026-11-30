"""!
@brief Matplotlib figures of the inputs, what happens inside modules 1-3, and the recorded
       runs. Every fig_*() takes data from viz_data and returns a Figure; figures() builds
       them all from one viz_data.Bundle. As a script it writes PNG + PDF files:

           ./run.sh --py python/visualize.py [--dataset no_pk_genes] [--k 3] [--out docs/figures]

@see docs/modules/visualization.md
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

if __name__ == "__main__":
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

import viz_data as vd  # noqa: E402
from data_collectors import Instance  # noqa: E402
from module_interface import RunResultsMessage  # noqa: E402

## One color per solver platform, used by every figure.
PLATFORM_COLORS = {"exact_cpu": "#4c72b0", "scalar": "#dd8452", "avx2": "#55a868", "qaoa": "#8172b3"}
AD_COLOR, TEAM_COLORS, TARGET_COLOR = "#c44e52", plt.get_cmap("tab10").colors, "#9ecae1"
GOOD, BAD = "#55a868", "#c44e52"


def _names(instance: Instance, team) -> str:
    ids = instance.drug_ids or [str(i) for i in range(instance.n)]
    return " + ".join(ids[i] for i in team)


def _color(platform: str) -> str:
    return PLATFORM_COLORS.get(platform.split()[0], "#777777")


# ---- inputs ------------------------------------------------------------------------------

def interactome_layout(graph: nx.Graph, seed: int = 7) -> dict:
    """!
    @brief Fixed-seed spring layout, shared by the figure and the dashboard.
    @return node -> (x, y).
    """
    return nx.spring_layout(graph, seed=seed, k=1.5 / np.sqrt(graph.number_of_nodes()), iterations=60)


def fig_interactome(inputs: vd.Inputs, team: list[int] | None = None, layout: dict | None = None) -> Figure:
    """!
    @brief The STRING interactome with the AD module and the drug targets highlighted.
    @param team Drug indices (into inputs.names) whose targets get their own colors;
                every other eligible drug's targets are drawn light blue.
    """
    g = inputs.graph
    pos = layout or interactome_layout(g)
    fig, ax = plt.subplots(figsize=(10, 9))
    nx.draw_networkx_edges(g, pos, ax=ax, alpha=0.03, width=0.4, edge_color="#555555")
    nx.draw_networkx_nodes(g, pos, ax=ax, node_size=6, node_color="#cccccc", linewidths=0)

    eligible_targets = sorted({t for name in inputs.names for t in inputs.targets.get(name, [])})
    nx.draw_networkx_nodes(g, pos, nodelist=eligible_targets, ax=ax, node_size=14,
                           node_color=TARGET_COLOR, linewidths=0)
    handles = [Line2D([], [], marker="o", ls="", color=TARGET_COLOR, label="target of an eligible drug")]
    for slot, i in enumerate(team or []):
        name = inputs.names[i]
        color = TEAM_COLORS[slot % len(TEAM_COLORS)]
        nx.draw_networkx_nodes(g, pos, nodelist=inputs.targets.get(name, []), ax=ax, node_size=40,
                               node_color=[color], edgecolors="black", linewidths=0.4)
        handles.append(Line2D([], [], marker="o", ls="", color=color, mec="black",
                              label=f"{name} targets ({len(inputs.targets.get(name, []))})"))
    nx.draw_networkx_nodes(g, pos, nodelist=inputs.ad_module, ax=ax, node_size=90, node_shape="*",
                           node_color=AD_COLOR, edgecolors="black", linewidths=0.5)
    nx.draw_networkx_labels(g, {n: (x, y + 0.025) for n, (x, y) in pos.items() if n in inputs.ad_module},
                            labels={n: n for n in inputs.ad_module}, ax=ax, font_size=7, font_color=AD_COLOR)
    handles.insert(0, Line2D([], [], marker="*", ls="", color=AD_COLOR, mec="black", ms=11,
                             label=f"AD module ({len(inputs.ad_module)} genes)"))
    xy = np.array(list(pos.values()))
    lo, hi = np.percentile(xy, 1, axis=0), np.percentile(xy, 99, axis=0)
    pad = 0.08 * (hi - lo)
    ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0])  # a few far-out genes would squash the core
    ax.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
    ax.legend(handles=handles, loc="lower left", fontsize=8, framealpha=0.9)
    ax.set_title(f"Interactome ({inputs.dataset}): {g.number_of_nodes()} genes, "
                 f"{g.number_of_edges()} STRING interactions (largest component)")
    ax.axis("off")
    fig.tight_layout()
    return fig


def fig_drug_scores(inputs: vd.Inputs) -> Figure:
    """!
    @brief Network proximity of each eligible drug to the AD module (z < 0 = closer than
           random) and the reward w the solvers see, next to each candidate's target counts.
    """
    order = np.argsort(inputs.z)
    names = [inputs.names[i] for i in order]
    fig, (ax_z, ax_w, ax_t) = plt.subplots(1, 3, figsize=(13, 0.32 * len(names) + 1.6), sharey=True)
    y = np.arange(len(names))
    ax_z.barh(y, inputs.z[order], color="#4c72b0")
    ax_z.set(yticks=y, yticklabels=names, xlabel="proximity z-score", title="closeness to AD module")
    ax_z.axvline(0, color="black", lw=0.8)
    ax_z.invert_yaxis()
    ax_w.barh(y, inputs.instance.w[order], color="#dd8452")
    ax_w.set(xlabel="reward w (normalized)", title="solver reward w")
    dgidb = [inputs.dgidb_targets.get(n, 0) for n in names]
    used = [len(inputs.targets.get(n, [])) for n in names]
    ax_t.barh(y, dgidb, color="#cccccc", label="DGIdb targets")
    ax_t.barh(y, used, color="#55a868", label="in the interactome")
    ax_t.set(xlabel="targets", title="drug targets")
    ax_t.legend(fontsize=8, loc="lower right")
    ineligible = sorted(set(inputs.targets) - set(inputs.names))
    fig.suptitle(f"{len(names)} eligible of {len(inputs.targets)} candidate drugs "
                 f"({len(ineligible)} not closer to the AD module than random)")
    fig.tight_layout()
    return fig


def fig_penalty_matrix(instance: Instance) -> Figure:
    """!
    @brief The pairwise overlap penalty P (network separation of two drugs' targets): a
           high P_ij means drugs i and j act on the same neighborhood, so they are redundant.
    """
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(instance.P, cmap="magma_r", vmin=0, vmax=max(float(instance.P.max()), 1e-9))
    names = instance.drug_ids or [str(i) for i in range(instance.n)]
    ax.set_xticks(range(instance.n), names, rotation=90, fontsize=8)
    ax.set_yticks(range(instance.n), names, fontsize=8)
    fig.colorbar(im, ax=ax, shrink=0.8, label="penalty P (normalized)")
    ax.set_title(f"Overlap penalty P (λ = {instance.lam:g})")
    fig.tight_layout()
    return fig


# ---- module 1: exact search --------------------------------------------------------------

def fig_exact_landscape(landscape: dict, instance: Instance,
                        results: dict[str, RunResultsMessage] | None = None) -> Figure:
    """!
    @brief What exact search does: score all C(n, k) teams. Histogram of every team's
           energy, the optimum, and where each solver's answer landed.
    """
    e = landscape["energies"]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.hist(e, bins=min(120, max(20, len(e) // 50)), color="#bbbbbb", edgecolor="none")
    best = landscape["teams"][landscape["best"]]
    ax.axvline(e[landscape["best"]], color="black", lw=2, label=f"optimum: {_names(instance, best)}")
    for i, (platform, r) in enumerate((results or {}).items()):
        if r.best and r.n == instance.n:
            rank = int((e < r.e_solver - 1e-9).sum()) + 1
            ax.axvline(r.e_solver, color=_color(platform), lw=1.5, ls=(0, (4, 2 + i)),
                       label=f"{platform}: E = {r.e_solver:.4f} (rank {rank} of {len(e)})")
    ax.set(xlabel="team energy E = −Σw + λ ΣP  (lower is better)", ylabel="teams",
           title=f"Module 1, exact search: all C({instance.n}, {instance.k}) = {len(e):,} teams scored")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def fig_exact_scaling(history: pd.DataFrame) -> Figure:
    """!
    @brief Exact search time grows with the number of teams C(n, k) it must score.
    """
    ex = vd.exact_scaling(history)
    fig, ax = plt.subplots(figsize=(8, 5))
    if not ex.empty:
        ax.loglog(ex["teams"], ex["t_kernel"], "o-", color=PLATFORM_COLORS["exact_cpu"])
        for _, row in ex.iterrows():
            ax.annotate(f"n={row.n}, k={row.k}", (row.teams, row.t_kernel), fontsize=7,
                        xytext=(4, -10), textcoords="offset points")
    ax.set(xlabel="teams scored, C(n, k)", ylabel="median kernel time (s)",
           title="Module 1, exact search: time vs. search space")
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    return fig


# ---- module 2: simulated annealing -------------------------------------------------------

def fig_sa_energy(result: RunResultsMessage, t0: float, t1: float,
                  e_optimal: float | None = None) -> Figure:
    """!
    @brief Inside one SA solve: each chain's current energy (thin) and best-so-far
           (thick) at the end of every sweep, with the cooling schedule.
    """
    trace = np.asarray(result.extra["energy_trace"])  # chains x sweeps x 2
    chains, sweeps, _ = trace.shape
    x = np.arange(1, sweeps + 1)
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = plt.get_cmap("tab10").colors
    for c in range(chains):
        ax.plot(x, trace[c, :, 0], color=colors[c % 10], lw=0.6, alpha=0.6)
        ax.plot(x, trace[c, :, 1], color=colors[c % 10], lw=2, label=f"chain {c}")
    if e_optimal is not None:
        ax.axhline(e_optimal, color="black", ls="--", lw=1, label="optimum (exact)")
    ax.set(xscale="log", xlabel="sweep (n proposed swaps each)", ylabel="energy",
           title=f"Module 2, simulated annealing: {chains} chains × {sweeps} sweeps "
                 "(thin: current team, thick: best so far)")
    temp = ax.twinx()
    temp.plot(x, vd.sa_temperatures(t0, t1, sweeps), color="gray", ls=":", lw=1.5)
    temp.set(yscale="log", ylabel="temperature T (dotted)")
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    return fig


def fig_sa_acceptance(result: RunResultsMessage, window: int = 5) -> Figure:
    """!
    @brief Share of proposed swaps accepted, per sweep (from the accept/reject trace): high
           while hot, falling as the chain cools and settles.
    """
    trace = np.asarray(result.extra["trace"], dtype=float)  # chains x (sweeps * n)
    chains = trace.shape[0]
    n = result.n
    sweeps = trace.shape[1] // n
    per_sweep = trace[:, : sweeps * n].reshape(chains, sweeps, n).mean(axis=2)
    kernel = np.ones(window) / window
    fig, ax = plt.subplots(figsize=(10, 4))
    for c in range(chains):
        ax.plot(np.arange(1, sweeps + 1), per_sweep[c], lw=0.5, alpha=0.4, color=f"C{c}")
        if sweeps >= window:
            smooth = np.convolve(per_sweep[c], kernel, mode="valid")
            ax.plot(np.arange(window, sweeps + 1), smooth, lw=1.8, color=f"C{c}", label=f"chain {c}")
    ax.set(xscale="log", xlabel="sweep", ylabel="accepted share of swaps", ylim=(0, 1),
           title=f"Module 2: acceptance rate per sweep (overall {result.accepts / max(result.proposals, 1):.1%})")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def fig_sa_sweep_success(history: pd.DataFrame) -> Figure:
    """!
    @brief From the recorded runs: how often one SA chain finds the optimum, and how long
           it takes, for each sweep budget.
    """
    ss = vd.sweep_success(history)
    fig, (ax_s, ax_t) = plt.subplots(1, 2, figsize=(12, 4.6))
    for i, (inst, grp) in enumerate(ss.groupby("instance_id", sort=False)):
        grp = grp.sort_values("sweeps")
        label = f"n={grp.n.iloc[0]}, k={grp.k.iloc[0]} ({'real' if 'real' in inst else 'synthetic'})"
        ax_s.plot(grp["sweeps"], grp["success"], "o-", color=f"C{i}", label=label)
        ax_t.plot(grp["sweeps"], grp["t_kernel"] * 1e3, "o-", color=f"C{i}", label=label)
    ax_s.set(xscale="log", ylim=(-0.03, 1.03), xlabel="sweeps", ylabel="share of runs at the optimum",
             title="Single-chain SA: success vs. sweep budget")
    ax_t.set(xscale="log", yscale="log", xlabel="sweeps", ylabel="median kernel time (ms)",
             title="Single-chain SA: time vs. sweep budget")
    for ax in (ax_s, ax_t):
        ax.grid(True, which="both", alpha=0.3)
    ax_s.legend(fontsize=8)
    fig.tight_layout()
    return fig


# ---- module 3: QAOA ----------------------------------------------------------------------

def fig_qaoa_convergence(result: RunResultsMessage, e_optimal: float | None = None) -> Figure:
    """!
    @brief Inside the QAOA angle tuning: ⟨H⟩ of every circuit evaluation (the p = 1 grid,
           then COBYLA), and the grid as a (γ, β) landscape.
    """
    h = np.asarray(result.extra["history"])
    grid = int(result.extra.get("grid", 20))
    fig, (ax, ax_g) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.6, 1]})
    ax.plot(np.arange(1, len(h) + 1), h, lw=0.8, color=PLATFORM_COLORS["qaoa"], label="⟨H⟩ per evaluation")
    ax.plot(np.arange(1, len(h) + 1), np.minimum.accumulate(h), lw=2, color="black", label="best so far")
    if len(h) >= grid * grid:
        ax.axvspan(0.5, grid * grid + 0.5, color="#eeeeee", label=f"p = 1 grid ({grid}×{grid})")
    if e_optimal is not None:
        ax.axhline(e_optimal, color=GOOD, ls="--", lw=1, label="optimum (exact)")
    dec = result.extra.get("decomposition")
    if dec:  # one sub-solve per window, concatenated; the heatmap is the first window's grid
        for edge in np.cumsum(dec["sub_evals"])[:-1]:
            ax.axvline(edge + 0.5, color="gray", lw=0.8, ls=":")
    ax.set(xlabel="circuit evaluation" + (" (dotted: next window)" if dec else ""),
           ylabel="⟨H⟩ (QUBO energy units)",
           title=f"Module 3, QAOA: angle tuning ({len(h)} evaluations, p = {result.extra.get('p')})")
    ax.legend(fontsize=8)
    if len(h) >= grid * grid:
        land = h[: grid * grid].reshape(grid, grid)  # row: gamma, column: beta
        im = ax_g.imshow(land, origin="lower", aspect="auto", cmap="viridis",
                         extent=(0, np.pi / 2, 0, np.pi))
        g, b = result.extra["gammas"][0], result.extra["betas"][0]
        ax_g.plot(b, g, "r*", ms=14, mec="white", label="tuned angles (after COBYLA)")
        ax_g.set_xlim(min(0.0, b) - 0.1, max(np.pi / 2, b) + 0.1)
        ax_g.set_ylim(min(0.0, g) - 0.1, max(np.pi, g) + 0.1)
        ax_g.set(xlabel="β", ylabel="γ (scaled Ising units)", title="⟨H⟩ over the p = 1 grid")
        ax_g.legend(fontsize=8, loc="upper right")
        fig.colorbar(im, ax=ax_g, label="⟨H⟩")
    else:
        ax_g.axis("off")
    fig.tight_layout()
    return fig


def fig_qaoa_samples(result: RunResultsMessage, instance: Instance, e_optimal: float | None = None) -> Figure:
    """!
    @brief What the tuned circuit outputs: its most frequent measured teams, valid (exactly
           k drugs) or not, with the optimum marked, plus the angles and shot shares.
    """
    samples = result.extra["top_samples"]
    fig, (ax, ax_s) = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw={"width_ratios": [3, 1]})
    counts = [s["count"] for s in samples]
    colors = [GOOD if s["valid"] else BAD for s in samples]
    bars = ax.bar(range(len(samples)), counts, color=colors)
    names = instance.drug_ids or [str(i) for i in range(instance.n)]
    labels = []
    for s, bar in zip(samples, bars):
        labels.append(" + ".join(names[i][:6] for i in s["selection"]) or "(none)")
        if e_optimal is not None and s["valid"] and abs(s["energy"] - e_optimal) < 1e-6:
            bar.set_hatch("//")
            bar.set_edgecolor("black")
    ax.set_xticks(range(len(samples)), labels, rotation=90, fontsize=7)
    ax.set(ylabel=f"shots (of {result.extra.get('shots')})",
           title=f"Module 3, QAOA: {len(samples)} most frequent samples ({result.extra.get('qubits')} qubits"
                 + (", last window)" if "decomposition" in result.extra else ")"))
    ax.legend(handles=[Patch(color=GOOD, label=f"valid (exactly k = {instance.k})"),
                       Patch(color=BAD, label="invalid (wrong count)"),
                       Patch(facecolor="white", edgecolor="black", hatch="//", label="optimum")],
              fontsize=8)
    shares = {"valid": result.extra.get("valid_share", 0), "best": result.extra.get("best_share", 0)}
    share_bars = ax_s.bar(list(shares), list(shares.values()), color=[GOOD, "#4c72b0"])
    ax_s.bar_label(share_bars, labels=[f"{v:.2%}" for v in shares.values()], fontsize=9)
    ax_s.set(ylim=(0, 1), ylabel="share of shots", title="shot shares")
    angles = ", ".join(f"γ{i + 1}={g:.3f}, β{i + 1}={b:.3f}"
                       for i, (g, b) in enumerate(zip(result.extra["gammas"], result.extra["betas"])))
    ax_s.text(0.5, -0.18, angles, transform=ax_s.transAxes, ha="center", fontsize=8)
    fig.tight_layout()
    return fig


def fig_qaoa_decomposition(result: RunResultsMessage, e_optimal: float | None = None) -> Figure:
    """!
    @brief Sub-QUBO decomposition (ModuleConfig.qaoa_window): the team's energy after each
           round, and each window's best valid sample, against the optimum.
    """
    d = result.extra["decomposition"]
    rounds = np.arange(0, d["rounds"] + 1)
    team = [d["start_energy"]] + list(d["round_energies"])
    fig, (ax, ax_v) = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.6, 1]})
    ax.step(rounds, team, where="post", color="black", lw=2, label="team (global state)")
    ax.plot(rounds[1:], d["sub_best_energy"], "o", color=PLATFORM_COLORS["qaoa"],
            label="window's best valid sample")
    if e_optimal is not None:
        ax.axhline(e_optimal, color=GOOD, ls="--", lw=1, label="optimum (exact)")
    ax.set(xlabel="round (0 = start)", ylabel="energy",
           title=f"Module 3, Sub-QUBO decomposition: {d['window']}-qubit windows, {d['start']} start, "
                 f"{d['improvements']} improving round(s)")
    ax.legend(fontsize=8)
    ax_v.bar(rounds[1:], d["sub_valid_share"], color=GOOD)
    ax_v.set(xlabel="round", ylabel="share of valid shots", ylim=(0, 1), title="valid samples per window")
    fig.tight_layout()
    return fig


# ---- recorded runs -----------------------------------------------------------------------

def fig_runtime(history: pd.DataFrame) -> Figure:
    """!
    @brief Median kernel time per solver setting against the search space C(n, k).
    """
    pt = vd.platform_times(history)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for label, grp in pt.groupby("label"):
        grp = grp.groupby("teams", as_index=False)["t_kernel"].median()
        marker = "s" if label.startswith("exact") else "o"
        ax.loglog(grp["teams"], grp["t_kernel"], marker=marker, ls="-", lw=1, label=label,
                  color=_color(label), alpha=0.5 + 0.5 * label.startswith(("exact", "scalar 4")))
    ax.set(xlabel="search space, C(n, k)", ylabel="median kernel time (s)",
           title="Recorded runs: kernel time vs. problem size")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    return fig


def fig_speedup(history: pd.DataFrame) -> Figure:
    """!
    @brief Exact time / SA time per instance (> 1: SA is faster). SA only wins once
           C(n, k) is large, since exact search is very fast on small spaces.
    """
    pt = vd.platform_times(history)
    exact = pt[pt["label"] == "exact_cpu"].set_index("instance_id")["t_kernel"]
    sa = pt[pt["label"].str.startswith("scalar")]
    rows = []
    for (inst, label), grp in sa.groupby(["instance_id", "label"]):
        if inst in exact.index:
            rows.append(dict(instance=inst, label=label, teams=int(grp.teams.iloc[0]),
                             n=int(grp.n.iloc[0]), k=int(grp.k.iloc[0]),
                             speedup=exact[inst] / grp.t_kernel.iloc[0]))
    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(10, 5.5))
    if not df.empty:
        labels = sorted(df["label"].unique(), key=lambda s: tuple(int(v) for v in s.split()[1].split("x")))
        for j, label in enumerate(labels):
            sub = df[df["label"] == label].groupby("teams", as_index=False)["speedup"].median()
            ax.loglog(sub["teams"], sub["speedup"], "o-",
                      color=plt.get_cmap("Oranges")(0.35 + 0.6 * j / max(len(labels) - 1, 1)),
                      label=f"SA {label.split()[1]} (chains×sweeps)")
        ax.axhline(1, color="black", lw=0.8)
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=7, ncol=2)
    ax.set(xlabel="search space, C(n, k)")
    ax.set(ylabel="exact time / SA time", title="Speedup of SA over exact search (> 1: SA faster)")
    fig.tight_layout()
    return fig


def fig_validity(history: pd.DataFrame) -> Figure:
    """!
    @brief Correctness of every recorded run: valid and optimal, valid but not optimal,
           invalid, or no known optimum.
    """
    df = history.copy()
    df["outcome"] = np.select(
        [~df["valid"].astype(bool), df["e_optimal"].isna(), df["success"]],
        ["invalid", "valid, optimum unknown", "optimal"], "valid, not optimal")
    table = df.groupby(["platform", "outcome"]).size().unstack(fill_value=0)
    order = [c for c in ["optimal", "valid, not optimal", "valid, optimum unknown", "invalid"] if c in table]
    colors = {"optimal": GOOD, "valid, not optimal": "#ccb974", "valid, optimum unknown": "#bbbbbb",
              "invalid": BAD}
    fig, ax = plt.subplots(figsize=(8, 4))
    table[order].plot.barh(stacked=True, ax=ax, color=[colors[c] for c in order])
    for i, total in enumerate(table.sum(axis=1)):
        ax.text(total, i, f" {total}", va="center", fontsize=8)
    ax.set(xlabel="runs", ylabel="", title="Recorded runs: validity and optimality")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


# ---- everything --------------------------------------------------------------------------

def figures(bundle: vd.Bundle) -> dict[str, Figure]:
    """!
    @brief Every figure for one Bundle, keyed by file name (no extension). Figures of a
           platform that is not built here are left out.
    """
    inst = bundle.inputs.instance
    land = bundle.landscape
    e_opt = float(land["energies"][land["best"]])
    best_team = land["teams"][land["best"]].tolist()
    figs = {
        "01_interactome": fig_interactome(bundle.inputs, team=best_team),
        "02_drug_scores": fig_drug_scores(bundle.inputs),
        "03_penalty_matrix": fig_penalty_matrix(inst),
        "10_exact_landscape": fig_exact_landscape(land, inst, bundle.results),
    }
    if not bundle.history.empty:
        figs["11_exact_scaling"] = fig_exact_scaling(bundle.history)
    sa = bundle.results.get("scalar")
    if sa is not None:
        figs["20_sa_energy"] = fig_sa_energy(sa, bundle.sa_settings["T0"], bundle.sa_settings["T1"], e_opt)
        figs["21_sa_acceptance"] = fig_sa_acceptance(sa)
    if not bundle.history.empty:
        figs["22_sa_sweep_success"] = fig_sa_sweep_success(bundle.history)
    q = bundle.results.get("qaoa")
    if q is not None:
        ql = bundle.qaoa_landscape
        q_opt = float(ql["energies"][ql["best"]]) if ql else None
        figs["30_qaoa_convergence"] = fig_qaoa_convergence(q, q_opt)
        figs["31_qaoa_samples"] = fig_qaoa_samples(q, bundle.qaoa_instance, q_opt)
        if "decomposition" in q.extra:
            figs["32_qaoa_decomposition"] = fig_qaoa_decomposition(q, q_opt)
    if not bundle.history.empty:
        figs["40_runtime"] = fig_runtime(bundle.history)
        figs["41_speedup"] = fig_speedup(bundle.history)
        figs["42_validity"] = fig_validity(bundle.history)
    return figs


def save(figs: dict[str, Figure], out: Path, formats=("png", "pdf"), dpi: int = 150) -> list[Path]:
    """!
    @brief Writes every figure as out/<name>.<format>.
    @return The files written.
    """
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for name, fig in figs.items():
        for fmt in formats:
            path = out / f"{name}.{fmt}"
            fig.savefig(path, dpi=dpi, bbox_inches="tight")
            written.append(path)
        plt.close(fig)
    return written


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1].strip(),
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="no_pk_genes", choices=vd.datasets())
    p.add_argument("--k", type=int, default=3, help="team size (default 3)")
    p.add_argument("--lam", type=float, default=1.0, help="overlap penalty weight λ")
    p.add_argument("--chains", type=int, default=4, help="SA chains for the traced run")
    p.add_argument("--sweeps", type=int, default=300, help="SA sweeps for the traced run")
    p.add_argument("--qaoa-n", type=int, default=12,
                   help="QAOA solves the N highest-reward drugs, one qubit each (default 12; "
                        "the CPU simulator takes minutes at 14, a GPU build handles 21)")
    p.add_argument("--qaoa-p", type=int, default=None, help="QAOA depth (default: module default, 1)")
    p.add_argument("--qaoa-window", type=int, default=None,
                   help="solve the whole instance by Sub-QUBO decomposition with windows of this "
                        "many qubits (overrides --qaoa-n)")
    p.add_argument("--qaoa-start", choices=["greedy", "random"], default=None,
                   help="first team of the decomposition (default greedy)")
    p.add_argument("--skip-qaoa", action="store_true", help="leave out the QAOA figures")
    p.add_argument("--out", type=Path, default=vd.REPO_ROOT / "docs" / "figures")
    p.add_argument("--formats", default="png,pdf", help="comma-separated, e.g. png,pdf,svg")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    platforms = ("exact_cpu", "scalar") + (() if args.skip_qaoa else ("qaoa",))
    bundle = vd.gather(args.dataset, args.k, args.lam, chains=args.chains, sweeps=args.sweeps,
                       qaoa_n=args.qaoa_n, qaoa_p=args.qaoa_p, platforms=platforms,
                       qaoa_window=args.qaoa_window, qaoa_start=args.qaoa_start)
    written = save(figures(bundle), args.out, tuple(args.formats.split(",")))
    print(f"wrote {len(written)} files to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
