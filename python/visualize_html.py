"""!
@brief Interactive dashboard of the same views as visualize.py (inputs, inside modules
       1-3, recorded runs), as one self-contained HTML file with plotly.js embedded, so it
       opens offline. Hover for details; click legend entries to hide or show a series.

           ./run.sh --py python/visualize_html.py [--dataset no_pk_genes] [--k 3] [--out docs/figures/dashboard.html]

@see docs/modules/visualization.md
"""
from __future__ import annotations

import argparse
import html
import sys
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import plotly.offline
from matplotlib.colors import to_hex

import viz_data as vd
import visualize as mv

TEMPLATE = "plotly_white"


def _line_xy(points: list[tuple[float, float]], pairs) -> tuple[list, list]:
    xs, ys = [], []
    for a, b in pairs:
        xs += [points[a][0], points[b][0], None]
        ys += [points[a][1], points[b][1], None]
    return xs, ys


def interactome(inputs: vd.Inputs, team: list[int], layout: dict | None = None) -> go.Figure:
    """!
    @brief Zoomable interactome. Hover a gene for its AD-module membership and the drugs
           that target it; the dropdown highlights one drug's targets.
    """
    g = inputs.graph
    pos = layout or mv.interactome_layout(g)
    nodes = list(g.nodes)
    xs, ys = _line_xy({n: pos[n] for n in nodes}, g.edges)
    targeted_by: dict[str, list[str]] = {}
    for drug, genes in inputs.targets.items():
        for gene in genes:
            targeted_by.setdefault(gene, []).append(drug)
    ad = set(inputs.ad_module)

    def hover(n):
        drugs = sorted(targeted_by.get(n, []))
        return (f"<b>{n}</b>{' (AD module)' if n in ad else ''}<br>degree {g.degree(n)}"
                + (f"<br>targeted by: {', '.join(drugs)}" if drugs else ""))

    fig = go.Figure()
    fig.add_trace(go.Scattergl(x=xs, y=ys, mode="lines", line=dict(width=0.3, color="rgba(90,90,90,0.08)"),
                               hoverinfo="skip", name="interactions"))
    others = [n for n in nodes if n not in ad]
    fig.add_trace(go.Scattergl(
        x=[pos[n][0] for n in others], y=[pos[n][1] for n in others], mode="markers", name="genes",
        marker=dict(size=5, color=["#9ecae1" if n in targeted_by else "#cccccc" for n in others]),
        text=[hover(n) for n in others], hoverinfo="text"))
    fixed = 2  # traces always shown
    drug_order = [inputs.names[i] for i in team] + [d for d in inputs.names if d not in
                                                     {inputs.names[i] for i in team}]
    for slot, drug in enumerate(drug_order):
        genes = inputs.targets.get(drug, [])
        color = to_hex(mv.TEAM_COLORS[slot % len(mv.TEAM_COLORS)])
        fig.add_trace(go.Scattergl(
            x=[pos[n][0] for n in genes], y=[pos[n][1] for n in genes], mode="markers",
            name=f"{drug} targets ({len(genes)})", visible=slot < len(team),
            marker=dict(size=10, color=color, line=dict(width=0.8, color="black")),
            text=[hover(n) for n in genes], hoverinfo="text"))
    fig.add_trace(go.Scatter(
        x=[pos[n][0] for n in inputs.ad_module], y=[pos[n][1] for n in inputs.ad_module],
        mode="markers+text", name=f"AD module ({len(ad)})", text=inputs.ad_module,
        textposition="top center", textfont=dict(color=mv.AD_COLOR, size=10),
        marker=dict(symbol="star", size=15, color=mv.AD_COLOR, line=dict(width=0.8, color="black")),
        hovertext=[hover(n) for n in inputs.ad_module], hoverinfo="text"))
    n_drugs = len(drug_order)

    def visible(which):
        return [True] * fixed + which + [True]

    buttons = [dict(label="best team", method="update",
                    args=[{"visible": visible([i < len(team) for i in range(n_drugs)])}]),
               dict(label="all eligible drugs", method="update",
                    args=[{"visible": visible([True] * n_drugs)}])]
    buttons += [dict(label=d, method="update", args=[{"visible": visible([i == j for i in range(n_drugs)])}])
                for j, d in enumerate(drug_order)]
    xy = np.array([pos[n] for n in nodes])
    lo, hi = np.percentile(xy, 1, axis=0), np.percentile(xy, 99, axis=0)
    pad = 0.08 * (hi - lo)  # start zoomed on the core; a few far-out genes would squash it
    fig.update_layout(
        template=TEMPLATE, height=760, hovermode="closest",
        title=f"Interactome ({inputs.dataset}): {g.number_of_nodes()} genes, {g.number_of_edges()} interactions",
        xaxis=dict(visible=False, range=[lo[0] - pad[0], hi[0] + pad[0]]),
        yaxis=dict(visible=False, range=[lo[1] - pad[1], hi[1] + pad[1]]),
        updatemenus=[dict(buttons=buttons, x=1, xanchor="right", y=1.02, yanchor="bottom",
                          showactive=True, direction="down")],
        legend=dict(x=1, xanchor="right", y=0, yanchor="bottom", bgcolor="rgba(255,255,255,0.8)"))
    return fig


def drug_table(inputs: vd.Inputs) -> go.Figure:
    """!
    @brief Every candidate drug: eligibility, z-score, reward and target counts.
    """
    rows = []
    z_of = dict(zip(inputs.names, inputs.z))
    w_of = dict(zip(inputs.names, inputs.instance.w))
    for drug in sorted(inputs.targets, key=lambda d: (d not in z_of, z_of.get(d, 0), d)):
        eligible = drug in z_of
        rows.append([drug, "eligible" if eligible else "not eligible",
                     f"{z_of[drug]:.3f}" if eligible else "", f"{w_of[drug]:.3f}" if eligible else "",
                     inputs.dgidb_targets.get(drug, 0), len(inputs.targets.get(drug, []))])
    cols = list(zip(*rows))
    fig = go.Figure(go.Table(
        header=dict(values=["drug", "status", "z-score", "reward w", "DGIdb targets", "in interactome"],
                    fill_color="#e8e8e8", align="left"),
        cells=dict(values=cols, align="left",
                   fill_color=[["#eef7ee" if s == "eligible" else "#f7eeee" for s in cols[1]]])))
    fig.update_layout(template=TEMPLATE, height=min(900, 60 + 26 * len(rows)),
                      title="Candidate drugs (eligible: z < 0, closer to the AD module than random)",
                      margin=dict(t=50, b=10))
    return fig


def penalty_matrix(instance) -> go.Figure:
    names = instance.drug_ids
    fig = go.Figure(go.Heatmap(z=instance.P, x=names, y=names, colorscale="Magma", reversescale=True,
                               hovertemplate="%{y} + %{x}<br>P = %{z:.3f}<extra></extra>"))
    fig.update_layout(template=TEMPLATE, height=650, title=f"Overlap penalty P (λ = {instance.lam:g})",
                      yaxis=dict(autorange="reversed"))
    return fig


def exact_landscape(landscape: dict, instance, results: dict) -> go.Figure:
    e = landscape["energies"]
    teams = landscape["teams"]
    order = np.argsort(e)
    top = order[:20]
    fig = go.Figure(go.Histogram(x=e, nbinsx=min(120, max(20, len(e) // 50)), marker_color="#bbbbbb",
                                 name="all teams", hovertemplate="E ≈ %{x}<br>%{y} teams<extra></extra>"))
    fig.add_trace(go.Scatter(
        x=e[top], y=np.zeros(len(top)), mode="markers", name="20 best teams",
        marker=dict(color="black", size=8, symbol="triangle-up"),
        text=[f"#{r + 1}: {mv._names(instance, teams[i])}<br>E = {e[i]:.4f}" for r, i in enumerate(top)],
        hoverinfo="text"))
    for platform, r in results.items():
        if r.best and r.n == instance.n:
            fig.add_vline(x=r.e_solver, line=dict(color=mv._color(platform), dash="dash"),
                          annotation_text=platform, annotation_position="top")
    fig.update_layout(template=TEMPLATE, height=450, bargap=0.02,
                      title=f"Module 1, exact search: all C({instance.n}, {instance.k}) = {len(e):,} teams",
                      xaxis_title="team energy (lower is better)", yaxis_title="teams")
    return fig


def sa_energy(result, t0: float, t1: float, e_optimal: float) -> go.Figure:
    trace = np.asarray(result.extra["energy_trace"])
    chains, sweeps, _ = trace.shape
    x = np.arange(1, sweeps + 1)
    fig = go.Figure()
    for c in range(chains):
        rgb = tuple(int(255 * v) for v in mv.TEAM_COLORS[c % len(mv.TEAM_COLORS)])
        fig.add_trace(go.Scatter(x=x, y=trace[c, :, 0], name=f"chain {c} current", legendgroup=str(c),
                                 line=dict(width=1, color=f"rgba{rgb + (0.45,)}")))
        fig.add_trace(go.Scatter(x=x, y=trace[c, :, 1], name=f"chain {c} best", legendgroup=str(c),
                                 line=dict(width=3, color=f"rgb{rgb}")))
    fig.add_trace(go.Scatter(x=x, y=vd.sa_temperatures(t0, t1, sweeps), name="temperature",
                             yaxis="y2", line=dict(color="gray", dash="dot")))
    fig.add_hline(y=e_optimal, line=dict(color="black", dash="dash"), annotation_text="optimum")
    fig.update_layout(template=TEMPLATE, height=480, hovermode="x unified",
                      title=f"Module 2, simulated annealing: {chains} chains × {sweeps} sweeps",
                      xaxis=dict(title="sweep", type="log"), yaxis=dict(title="energy"),
                      yaxis2=dict(title="temperature", overlaying="y", side="right", type="log"))
    return fig


def sa_sweep_success(history) -> go.Figure:
    ss = vd.sweep_success(history)
    fig = go.Figure()
    for inst, grp in ss.groupby("instance_id", sort=False):
        grp = grp.sort_values("sweeps")
        fig.add_trace(go.Scatter(
            x=grp["sweeps"], y=grp["success"], mode="lines+markers",
            name=f"n={grp.n.iloc[0]}, k={grp.k.iloc[0]} ({'real' if 'real' in inst else 'synthetic'})",
            customdata=np.stack([grp["runs"], grp["t_kernel"] * 1e3], axis=1),
            hovertemplate="%{x} sweeps: %{y:.0%} of %{customdata[0]} runs<br>"
                          "median %{customdata[1]:.3f} ms<extra></extra>"))
    fig.update_layout(template=TEMPLATE, height=420, title="Single-chain SA: success vs. sweep budget",
                      xaxis=dict(title="sweeps", type="log"),
                      yaxis=dict(title="share of runs at the optimum", range=[-0.03, 1.03], tickformat=".0%"))
    return fig


def qaoa_convergence(result, e_optimal: float | None) -> go.Figure:
    h = np.asarray(result.extra["history"])
    grid = int(result.extra.get("grid", 20))
    x = np.arange(1, len(h) + 1)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=h, name="⟨H⟩ per evaluation", line=dict(color=mv.PLATFORM_COLORS["qaoa"], width=1)))
    fig.add_trace(go.Scatter(x=x, y=np.minimum.accumulate(h), name="best so far", line=dict(color="black", width=2)))
    if len(h) >= grid * grid:
        fig.add_vrect(x0=0.5, x1=grid * grid + 0.5, fillcolor="#dddddd", opacity=0.4, line_width=0,
                      annotation_text=f"p = 1 grid ({grid}×{grid})", annotation_position="top left")
    if e_optimal is not None:
        fig.add_hline(y=e_optimal, line=dict(color=mv.GOOD, dash="dash"), annotation_text="optimum")
    fig.update_layout(template=TEMPLATE, height=420, hovermode="x unified",
                      title=f"Module 3, QAOA: angle tuning ({len(h)} circuit evaluations)",
                      xaxis_title="circuit evaluation", yaxis_title="⟨H⟩ (QUBO energy units)")
    return fig


def qaoa_grid(result) -> go.Figure | None:
    h = np.asarray(result.extra["history"])
    grid = int(result.extra.get("grid", 20))
    if len(h) < grid * grid:
        return None
    gammas = np.pi * (np.arange(grid) + 0.5) / grid
    betas = 0.5 * np.pi * (np.arange(grid) + 0.5) / grid
    fig = go.Figure(go.Heatmap(z=h[: grid * grid].reshape(grid, grid), x=betas, y=gammas, colorscale="Viridis",
                               colorbar=dict(title="⟨H⟩"),
                               hovertemplate="β = %{x:.3f}, γ = %{y:.3f}<br>⟨H⟩ = %{z:.3f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[result.extra["betas"][0]], y=[result.extra["gammas"][0]], mode="markers",
                             name="tuned angles", marker=dict(symbol="star", size=16, color="red",
                                                              line=dict(color="white", width=1))))
    fig.update_layout(template=TEMPLATE, height=480, title="⟨H⟩ over the p = 1 (γ, β) grid",
                      xaxis_title="β", yaxis_title="γ (scaled Ising units)")
    return fig


def qaoa_samples(result, instance, e_optimal: float | None) -> go.Figure:
    samples = result.extra["top_samples"]
    names = instance.drug_ids
    labels = [" + ".join(names[i] for i in s["selection"]) or "(none)" for s in samples]
    colors = [mv.GOOD if s["valid"] else mv.BAD for s in samples]
    patterns = ["/" if e_optimal is not None and s["valid"] and abs(s["energy"] - e_optimal) < 1e-6 else ""
                for s in samples]
    fig = go.Figure(go.Bar(
        x=list(range(1, len(samples) + 1)), y=[s["count"] for s in samples],
        marker=dict(color=colors, pattern_shape=patterns),
        text=[f"{l}<br>bits {s['bits']}<br>{'valid' if s['valid'] else 'invalid'}, E = {s['energy']:.4f}"
              for l, s in zip(labels, samples)],
        hoverinfo="text+y", textposition="none"))
    fig.update_layout(
        template=TEMPLATE, height=420, xaxis_title="sample rank (hover for the team)",
        yaxis_title=f"shots (of {result.extra.get('shots')})",
        title=(f"Module 3, QAOA: most frequent samples ({result.extra.get('qubits')} qubits); "
               f"green valid, red invalid; valid share {result.extra.get('valid_share', 0):.1%}, "
               f"best share {result.extra.get('best_share', 0):.2%}"))
    return fig


def qaoa_decomposition(result, e_optimal: float | None) -> go.Figure:
    d = result.extra["decomposition"]
    rounds = list(range(0, d["rounds"] + 1))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=rounds, y=[d["start_energy"]] + list(d["round_energies"]), name="team",
                             line=dict(shape="hv", color="black", width=3)))
    fig.add_trace(go.Scatter(x=rounds[1:], y=d["sub_best_energy"], mode="markers", name="window's best valid sample",
                             marker=dict(color=mv.PLATFORM_COLORS["qaoa"], size=9),
                             customdata=d["sub_valid_share"],
                             hovertemplate="round %{x}: E = %{y:.4f}<br>valid shots %{customdata:.1%}<extra></extra>"))
    if e_optimal is not None:
        fig.add_hline(y=e_optimal, line=dict(color=mv.GOOD, dash="dash"), annotation_text="optimum")
    fig.update_layout(template=TEMPLATE, height=420, xaxis_title="round (0 = start)", yaxis_title="energy",
                      title=f"Sub-QUBO decomposition: {d['window']}-qubit windows, {d['start']} start, "
                            f"{d['improvements']} improving round(s)")
    return fig


def runtime(history) -> go.Figure:
    pt = vd.platform_times(history)
    fig = go.Figure()
    for label, grp in pt.groupby("label"):
        g = grp.groupby("teams", as_index=False).agg(t_kernel=("t_kernel", "median"),
                                                     instance_id=("instance_id", "first"))
        fig.add_trace(go.Scatter(x=g["teams"], y=g["t_kernel"], mode="lines+markers", name=label,
                                 line=dict(color=mv._color(label)),
                                 marker=dict(symbol="square" if label.startswith("exact") else "circle"),
                                 text=g["instance_id"],
                                 hovertemplate="%{text}<br>C = %{x:,}<br>%{y:.3g} s<extra>" + label + "</extra>"))
    fig.update_layout(template=TEMPLATE, height=480, title="Recorded runs: kernel time vs. problem size "
                      "(click the legend to filter)",
                      xaxis=dict(title="search space, C(n, k)", type="log"),
                      yaxis=dict(title="median kernel time (s)", type="log"))
    return fig


def validity(history) -> go.Figure:
    df = history.copy()
    df["outcome"] = np.select([~df["valid"].astype(bool), df["e_optimal"].isna(), df["success"]],
                              ["invalid", "optimum unknown", "optimal"], "valid, not optimal")
    colors = {"optimal": mv.GOOD, "valid, not optimal": "#ccb974", "optimum unknown": "#bbbbbb", "invalid": mv.BAD}
    table = df.groupby(["platform", "outcome"]).size().unstack(fill_value=0)
    fig = go.Figure([go.Bar(y=table.index, x=table[c], name=c, orientation="h", marker_color=colors[c])
                     for c in colors if c in table])
    fig.update_layout(template=TEMPLATE, barmode="stack", height=300, title="Recorded runs: validity and optimality",
                      xaxis_title="runs")
    return fig


def dashboard(bundle: vd.Bundle) -> list[tuple[str, str, list[go.Figure]]]:
    """!
    @brief The dashboard's sections: (heading, explanation, figures).
    """
    inst = bundle.inputs.instance
    land = bundle.landscape
    e_opt = float(land["energies"][land["best"]])
    team = land["teams"][land["best"]].tolist()
    sections = [
        ("Inputs", f"The STRING interactome, the {len(bundle.inputs.ad_module)} AD-module genes and every "
                   f"candidate drug's DGIdb targets. Drugs whose targets sit closer to the AD module than "
                   f"random (z < 0) become the {inst.n} choices the solvers see; P penalizes pairs that hit "
                   f"the same neighborhood. Best team for k = {inst.k}: {mv._names(inst, team)}.",
         [interactome(bundle.inputs, team), drug_table(bundle.inputs), penalty_matrix(inst)]),
        ("Module 1: exact search", "Scores every team and keeps the lowest energy: the ground truth "
                                   "the other modules are graded against.",
         [exact_landscape(land, inst, bundle.results)]),
    ]
    sa = bundle.results.get("scalar")
    sa_figs = []
    if sa is not None:
        sa_figs.append(sa_energy(sa, bundle.sa_settings["T0"], bundle.sa_settings["T1"], e_opt))
    if not bundle.history.empty:
        sa_figs.append(sa_sweep_success(bundle.history))
    if sa_figs:
        sections.append(("Module 2: simulated annealing",
                         "Each chain swaps one drug in and one out per proposal, accepting uphill moves "
                         "with probability exp(−Δ/T) while T cools. The scalar and AVX2 backends make the "
                         "same decisions for the same seed, so this trace stands for both.", sa_figs))
    q = bundle.results.get("qaoa")
    if q is not None:
        ql = bundle.qaoa_landscape
        q_opt = float(ql["energies"][ql["best"]]) if ql else None
        figs = [qaoa_convergence(q, q_opt), qaoa_grid(q), qaoa_samples(q, bundle.qaoa_instance, q_opt)]
        if "decomposition" in q.extra:
            figs.append(qaoa_decomposition(q, q_opt))
        subset = (f" on the {bundle.qaoa_instance.n} highest-reward drugs (one qubit each)"
                  if bundle.qaoa_instance.n < inst.n else "")
        sections.append(("Module 3: QAOA",
                         f"QAOA{subset}: the angles are tuned on ⟨H⟩ (a grid, then COBYLA), then the "
                         f"circuit is sampled and the lowest-energy valid sample is the answer.",
                         [f for f in figs if f is not None]))
    if not bundle.history.empty:
        sections.append(("Recorded runs", "Every run in data/*.jsonl.",
                         [runtime(bundle.history), validity(bundle.history)]))
    return sections


def render(sections, title: str = "AD drug-combination solvers") -> str:
    """!
    @brief One HTML page with plotly.js inlined once.
    """
    parts = []
    for heading, text, figs in sections:
        parts.append(f"<section><h2>{html.escape(heading)}</h2><p>{html.escape(text)}</p>")
        for fig in figs:
            parts.append(fig.to_html(full_html=False, include_plotlyjs=False,
                                     config={"displaylogo": False, "responsive": True}))
        parts.append("</section>")
    nav = " · ".join(f'<a href="#s{i}">{html.escape(h)}</a>' for i, (h, _, _) in enumerate(sections))
    body = "".join(parts)
    for i in range(len(sections)):
        body = body.replace("<section>", f'<section id="s{i}">', 1)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<script>{plotly.offline.get_plotlyjs()}</script>
<style>
  body {{ font-family: system-ui, sans-serif; margin: 0 auto; max-width: 1200px; padding: 16px; background: #fff; color: #222; }}
  nav {{ position: sticky; top: 0; background: #fff; padding: 8px 0; border-bottom: 1px solid #ddd; z-index: 10; }}
  section {{ margin: 32px 0; }} h2 {{ border-bottom: 2px solid #eee; padding-bottom: 4px; }} p {{ max-width: 80ch; line-height: 1.5; }}
</style></head>
<body><h1>{html.escape(title)}</h1><nav>{nav}</nav>{body}</body></html>"""


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Write the interactive dashboard.")
    p.add_argument("--dataset", default="no_pk_genes", choices=vd.datasets())
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--lam", type=float, default=1.0)
    p.add_argument("--chains", type=int, default=4)
    p.add_argument("--sweeps", type=int, default=300)
    p.add_argument("--qaoa-n", type=int, default=12)
    p.add_argument("--qaoa-p", type=int, default=None)
    p.add_argument("--qaoa-window", type=int, default=None)
    p.add_argument("--qaoa-start", choices=["greedy", "random"], default=None)
    p.add_argument("--skip-qaoa", action="store_true")
    p.add_argument("--out", type=Path, default=vd.REPO_ROOT / "docs" / "figures" / "dashboard.html")
    args = p.parse_args(argv)
    platforms = ("exact_cpu", "scalar") + (() if args.skip_qaoa else ("qaoa",))
    bundle = vd.gather(args.dataset, args.k, args.lam, chains=args.chains, sweeps=args.sweeps,
                       qaoa_n=args.qaoa_n, qaoa_p=args.qaoa_p, platforms=platforms,
                       qaoa_window=args.qaoa_window, qaoa_start=args.qaoa_start)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(render(dashboard(bundle)))
    print(f"wrote {args.out} ({args.out.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
