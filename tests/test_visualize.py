"""!
@brief Checks the visualization layer (python/viz_data.py, visualize.py, visualize_html.py):
       the data it computes matches the solvers, and every figure and the dashboard build.
       Uses a small synthetic Inputs so it runs without the cached raw data (data/raw is
       not in git); the real-data checks run only when that cache is present.
@see docs/modules/visualization.md
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))

import viz_data as vd  # noqa: E402
import visualize as mv  # noqa: E402
import visualize_html as vh  # noqa: E402
from data_collectors import synthetic_instance  # noqa: E402
from module_interface import ModuleConfig, _native_module, run_module  # noqa: E402
from validation import judge  # noqa: E402


def _have(platform: str) -> bool:
    try:
        _native_module(platform)
        return True
    except NotImplementedError:
        return False


def _synthetic_inputs(n: int = 8, k: int = 3) -> vd.Inputs:
    inst = synthetic_instance(n, k, seed=3)
    inst.drug_ids = [f"drug{i}" for i in range(n)]
    graph = nx.barabasi_albert_graph(60, 2, seed=1)
    graph = nx.relabel_nodes(graph, {v: f"G{v}" for v in graph})
    rng = np.random.default_rng(0)
    genes = list(graph)
    targets = {name: list(rng.choice(genes, size=4, replace=False)) for name in inst.drug_ids}
    targets["ineligible"] = genes[:2]
    return vd.Inputs(dataset="synthetic", instance=inst, names=inst.drug_ids,
                     z=-np.sort(rng.random(n))[::-1], graph=graph, ad_module=genes[-5:],
                     targets=targets, dgidb_targets={d: len(t) + 2 for d, t in targets.items()})


def _bundle(inputs: vd.Inputs, platforms=("exact_cpu", "scalar", "qaoa")) -> vd.Bundle:
    inst = inputs.instance
    results = {}
    for p in platforms:
        if not _have(p):
            continue
        extra = dict(chains=2, sweeps=40) if p == "scalar" else {}
        if p == "qaoa":
            extra = dict(shots=500)
        results[p] = vd.run_traced(inst, p, **extra)
    land = vd.exact_landscape(inst)
    return vd.Bundle(inputs=inputs, landscape=land, results=results, qaoa_instance=inst,
                     qaoa_landscape=land if "qaoa" in results else None, history=vd.load_history(),
                     sa_settings=dict(chains=2, sweeps=40, T0=vd.DEFAULT_T0, T1=vd.DEFAULT_T1))


def test_landscape_matches_the_judge_and_the_exact_module():
    inst = synthetic_instance(9, 4, seed=5)
    land = vd.exact_landscape(inst)
    assert land["count"] == math.comb(9, 4) == len(land["energies"])
    for i in (0, 17, land["count"] - 1):
        assert land["energies"][i] == pytest.approx(judge(inst, land["teams"][i].tolist()))
    if _have("exact_cpu"):
        exact = run_module(inst, ModuleConfig(platform="exact_cpu"))
        assert land["teams"][land["best"]].tolist() == exact.best
        assert land["energies"][land["best"]] == pytest.approx(exact.e_solver)


def test_sub_instance_keeps_the_highest_rewards():
    inst = synthetic_instance(10, 3, seed=2)
    sub, keep = vd.sub_instance(inst, 5)
    assert sub.n == 5 and keep == sorted(np.argsort(-inst.w)[:5].tolist())
    assert np.array_equal(sub.P, inst.P[np.ix_(keep, keep)])
    assert vd.sub_instance(inst, 99)[0] is inst


def test_temperature_schedule_endpoints():
    t = vd.sa_temperatures(2.0, 0.05, 300)
    assert len(t) == 300 and t[0] == pytest.approx(2.0) and t[-1] == pytest.approx(0.05)
    assert np.all(np.diff(t) < 0)


def test_history_columns():
    h = vd.load_history()
    if h.empty:
        pytest.skip("no recorded runs")
    assert {"success", "e_optimal", "teams", "source"} <= set(h.columns)
    assert not vd.platform_times(h).empty


def test_every_figure_and_the_dashboard_build():
    bundle = _bundle(_synthetic_inputs())
    figs = mv.figures(bundle)
    assert {"01_interactome", "02_drug_scores", "03_penalty_matrix", "10_exact_landscape"} <= set(figs)
    if "scalar" in bundle.results:
        assert {"20_sa_energy", "21_sa_acceptance"} <= set(figs)
    if "qaoa" in bundle.results:
        assert {"30_qaoa_convergence", "31_qaoa_samples"} <= set(figs)
    for fig in figs.values():
        matplotlib.pyplot.close(fig)

    page = vh.render(vh.dashboard(bundle))
    assert page.startswith("<!doctype html>") and "Plotly.newPlot" in page
    assert "Module 1: exact search" in page


def test_save_writes_files(tmp_path):
    inputs = _synthetic_inputs()
    written = mv.save({"x": mv.fig_penalty_matrix(inputs.instance)}, tmp_path, formats=("png", "svg"))
    assert [p.name for p in written] == ["x.png", "x.svg"] and all(p.stat().st_size > 0 for p in written)


@pytest.mark.skipif("no_pk_genes" not in vd.datasets(), reason="cached raw data not present")
def test_real_dataset_matches_the_report():
    inputs = vd.load_inputs("no_pk_genes", k=3)
    assert inputs.instance.n == 21 and len(inputs.ad_module) == 16
    land = vd.exact_landscape(inputs.instance)
    best = [inputs.names[i] for i in land["teams"][land["best"]]]
    assert best == ["rivastigmine", "simvastatin", "levetiracetam"]  # data/real_data_report.md
    assert land["energies"][land["best"]] == pytest.approx(-2.336, abs=1e-3)
