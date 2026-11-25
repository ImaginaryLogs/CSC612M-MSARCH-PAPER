"""!
@brief Data layer for the figures (visualize.py) and the dashboard (visualize_html.py):
       loads the cached inputs, runs the solvers with ModuleConfig.record_process, and
       shapes the recorded run history. Read-only: it never downloads and never writes the
       provenance manifest (the collect_*() functions in data_collectors do both).
@see docs/modules/visualization.md
"""
from __future__ import annotations

import itertools
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

import benchmark_analysis as ba
from data_collectors import Instance, RAW_DIR, REPO_ROOT
from module_interface import BrokenWorker, ModuleConfig, RunResultsMessage, run_module

EXTENDED_DIR = RAW_DIR / "extended"
## Recorded runs, in the order they are concatenated; missing files are skipped.
RUN_FILES = [REPO_ROOT / "data" / name for name in ("real_runs.jsonl", "bench_runs.jsonl", "runs.jsonl")]
## SA temperatures used when the caller gives none (the same as the tests use).
DEFAULT_T0, DEFAULT_T1 = 2.0, 0.05
## Above this many teams the exact landscape is not enumerated in Python.
MAX_LANDSCAPE_TEAMS = 3_000_000


@dataclass
class Inputs:
    """!
    @brief Everything the input figures need, for one cached dataset.
    Genes are named by their STRING symbol (preferredName), so nothing needs resolving.
    """
    dataset: str
    instance: Instance                 ##< what the solvers see (eligible drugs only)
    names: list[str]                   ##< eligible drug names, instance order
    z: np.ndarray                      ##< network proximity z-score per eligible drug
    graph: nx.Graph                    ##< interactome, largest connected component
    ad_module: list[str]               ##< AD module genes in the graph
    targets: dict[str, list[str]] = field(default_factory=dict)  ##< every candidate -> its targets in the graph
    dgidb_targets: dict[str, int] = field(default_factory=dict)  ##< every candidate -> DGIdb target count


def datasets() -> list[str]:
    """!
    @brief The cached datasets load_inputs() can read.
    @return Names of the folders under data/raw/extended/ that hold an instance.
    """
    return sorted(p.parent.name for p in EXTENDED_DIR.glob("*/instance_seed1234.npz"))


def _read_interactome(path: Path) -> nx.Graph:
    lines = path.read_text().strip().splitlines()
    header = lines[0].split("\t")
    a, b, score = (header.index(c) for c in ("preferredName_A", "preferredName_B", "score"))
    graph = nx.Graph()
    for row in lines[1:]:
        cols = row.split("\t")
        graph.add_edge(cols[a], cols[b], score=float(cols[score]))
    return graph.subgraph(max(nx.connected_components(graph), key=len)).copy()


def _dgidb_symbols(path: Path) -> list[str]:
    payload = json.loads(path.read_text())
    nodes = ((payload.get("data") or {}).get("drugs") or {}).get("nodes") or []
    return sorted({i["gene"]["name"] for node in nodes for i in node.get("interactions", [])})


def load_inputs(dataset: str = "no_pk_genes", k: int = 3, lam: float = 1.0) -> Inputs:
    """!
    @brief Loads one cached dataset (the one behind data/real_data_report.md by default).
    @param dataset Folder under data/raw/extended/ (see datasets()).
    @param k Team size for the returned Instance.
    @param lam Overlap penalty weight for the returned Instance.
    @return The instance, the interactome and every candidate's targets.
    """
    folder = EXTENDED_DIR / dataset
    npz_path = folder / "instance_seed1234.npz"
    if not npz_path.exists():
        raise FileNotFoundError(f"no cached dataset '{dataset}' (have: {', '.join(datasets())})")
    saved = np.load(npz_path)
    names = [str(n) for n in saved["names"]]
    sources = json.loads(str(saved["sources"]))
    n = len(names)
    instance = Instance(
        id=f"real_extended_n{n}_k{k}_seed{sources.get('seed', 1234)}",
        n=n, k=k, lam=lam,
        w=saved["w"].astype(np.float32), P=saved["P"].astype(np.float32),
        drug_ids=names, sources=sources)

    graph = _read_interactome(folder / "interactome_string.tsv")
    ad_module = [g for g in json.loads((EXTENDED_DIR / "ad_module.json").read_text()) if g in graph]

    targets, dgidb_targets = {}, {}
    for path in sorted(EXTENDED_DIR.glob("dgidb_*.json")):
        drug = path.stem.removeprefix("dgidb_")
        symbols = _dgidb_symbols(path)
        dgidb_targets[drug] = len(symbols)
        targets[drug] = [s for s in symbols if s in graph]

    return Inputs(dataset=dataset, instance=instance, names=names, z=saved["z"].astype(float),
                  graph=graph, ad_module=ad_module, targets=targets, dgidb_targets=dgidb_targets)


def team_energies(instance: Instance, teams: np.ndarray) -> np.ndarray:
    """!
    @brief Vectorized validation.judge(): E = -sum(w) + lambda * sum_{i<j} P_ij per team.
    @param instance Problem instance.
    @param teams Integer array (teams, k) of drug indices.
    @return Energy per team (float64).
    """
    teams = np.asarray(teams, dtype=np.intp)
    w = instance.w.astype(np.float64)
    P = instance.P.astype(np.float64)
    energy = -w[teams].sum(axis=1)
    for a in range(teams.shape[1]):
        for b in range(a + 1, teams.shape[1]):
            energy += instance.lam * P[teams[:, a], teams[:, b]]
    return energy


def exact_landscape(instance: Instance) -> dict:
    """!
    @brief What module 1 (exact search) does: scores every one of the C(n, k) teams.
    @param instance Problem instance.
    @return teams (C, k), energies (C,), best (index of the lowest energy; lowest
            lexicographic team on ties, as the exact module reports), count.
    """
    count = math.comb(instance.n, instance.k)
    if count > MAX_LANDSCAPE_TEAMS:
        raise ValueError(f"C({instance.n}, {instance.k}) = {count} teams is too many to plot")
    teams = np.array(list(itertools.combinations(range(instance.n), instance.k)), dtype=np.intp)
    teams = teams.reshape(count, instance.k)
    energies = team_energies(instance, teams)
    return {"teams": teams, "energies": energies, "best": int(np.argmin(energies)), "count": count}


def sa_temperatures(t0: float, t1: float, sweeps: int) -> np.ndarray:
    """!
    @brief The SA schedule, T_s = T0 * (T1/T0)^(s/(S-1)), as in src/sa_scalar.c.
    @return One temperature per sweep.
    """
    progress = np.arange(sweeps) / (sweeps - 1) if sweeps > 1 else np.zeros(1)
    return t0 * (t1 / t0) ** progress


def run_traced(instance: Instance, platform: str, **fields) -> RunResultsMessage | None:
    """!
    @brief One solve with ModuleConfig.record_process set, for the "inside the module" figures.
    @param instance Problem instance.
    @param platform "exact_cpu", "scalar" or "qaoa" ("avx2" cannot record; see module_interface).
    @param fields Other ModuleConfig fields. SA defaults: chains 4, sweeps 300, T0/T1 above.
    @return The result, or None when the platform's module is not built here.
    """
    if platform in ("scalar", "avx2"):
        fields.setdefault("chains", 4)
        fields.setdefault("sweeps", 300)
        fields.setdefault("T0", DEFAULT_T0)
        fields.setdefault("T1", DEFAULT_T1)
        fields.setdefault("trace_steps", fields["sweeps"] * instance.n)
    fields.setdefault("seed", 1234)
    try:
        return run_module(instance, ModuleConfig(platform=platform, record_process=True, **fields))
    except (NotImplementedError, BrokenWorker) as exc:
        print(f"note: platform '{platform}' skipped: {exc}")
        return None


def load_history(paths: list[Path] | None = None) -> pd.DataFrame:
    """!
    @brief Every recorded run, with n/k filled in and whether it found the known optimum.
    @param paths JSONL files to read (default RUN_FILES).
    @return Runs with extra columns: source (file name), e_optimal (NaN when unknown),
            success (e_solver within 1e-6 of e_optimal), teams (C(n, k)).
    """
    frames = []
    for path in paths or RUN_FILES:
        df = ba.load_runs(path)
        if not df.empty:
            frames.append(df.assign(source=path.name))
    if not frames:
        return pd.DataFrame()
    df = ba._with_problem_size(pd.concat(frames, ignore_index=True))
    df["e_optimal"] = df["extra"].map(lambda e: (e or {}).get("e_optimal", np.nan)).astype(float)
    df["success"] = (df["e_solver"] - df["e_optimal"]).abs() < 1e-6
    df["teams"] = [math.comb(n, k) if n >= k > 0 else 0 for n, k in zip(df["n"], df["k"])]
    return df


def sweep_success(history: pd.DataFrame) -> pd.DataFrame:
    """!
    @brief Single-chain SA: how often a run of each sweep budget finds the optimum.
    @return One row per (instance_id, n, k, platform, sweeps): runs, success (share), t_kernel (median).
    """
    sa = history[(history["platform"] != "exact_cpu") & (history["chains"] == 1)
                 & history["e_optimal"].notna()]
    return (sa.groupby(["instance_id", "n", "k", "platform", "sweeps"], as_index=False)
              .agg(runs=("success", "size"), success=("success", "mean"),
                   t_kernel=("t_kernel", "median")))


def exact_scaling(history: pd.DataFrame) -> pd.DataFrame:
    """!
    @brief Exact search time against the number of teams it scores.
    @return One row per (instance_id, n, k): teams, t_kernel (median), runs.
    """
    ex = history[(history["platform"] == "exact_cpu") & (history["t_kernel"] > 0)]
    return (ex.groupby(["instance_id", "n", "k", "teams"], as_index=False)
              .agg(t_kernel=("t_kernel", "median"), runs=("t_kernel", "size"))
              .sort_values("teams"))


def sub_instance(instance: Instance, size: int) -> tuple[Instance, list[int]]:
    """!
    @brief The `size` highest-reward drugs of an instance, as a smaller instance. Used to
           keep the QAOA view affordable on a CPU simulator (one qubit per drug).
    @param instance Problem instance.
    @param size Drugs to keep (>= instance.k); the whole instance when size >= n.
    @return The smaller instance and, per its drug, the index in the original one.
    """
    if size >= instance.n:
        return instance, list(range(instance.n))
    if size < instance.k:
        raise ValueError(f"size {size} < k {instance.k}")
    keep = sorted(np.argsort(-instance.w, kind="stable")[:size].tolist())
    names = [instance.drug_ids[i] for i in keep] if instance.drug_ids else []
    sub = Instance(id=f"{instance.id}_top{size}", n=size, k=instance.k, lam=instance.lam,
                   w=instance.w[keep].copy(), P=instance.P[np.ix_(keep, keep)].copy(),
                   drug_ids=names, sources=dict(instance.sources, subset_of=instance.id))
    return sub, keep


def platform_times(history: pd.DataFrame) -> pd.DataFrame:
    """!
    @brief Median kernel time per instance and solver setting, for the runtime and
           speedup figures. Runs of different platforms never share a seed/chains/sweeps
           group, so benchmark_analysis.speedup_table() cannot pair exact with SA; this does.
    @return One row per (instance_id, n, k, teams, label): t_kernel (median), runs, where label
            is "exact_cpu" or "<platform> <chains>x<sweeps>".
    """
    df = history[history["t_kernel"] > 0].copy()
    df["label"] = [p if p.startswith("exact") else f"{p} {c}x{s}"
                   for p, c, s in zip(df["platform"], df["chains"], df["sweeps"])]
    return (df.groupby(["instance_id", "n", "k", "teams", "label"], as_index=False)
              .agg(t_kernel=("t_kernel", "median"), runs=("t_kernel", "size"))
              .sort_values(["teams", "label"]))


@dataclass
class Bundle:
    """!
    @brief Everything both front-ends draw, computed once by gather().
    """
    inputs: Inputs
    landscape: dict
    results: dict[str, RunResultsMessage]       ##< platform -> traced result (built ones only)
    qaoa_instance: Instance                       ##< what the QAOA view solved (maybe a subset)
    qaoa_landscape: dict | None                   ##< exact landscape of qaoa_instance
    history: pd.DataFrame
    sa_settings: dict                             ##< chains, sweeps, T0, T1 of the traced SA run


def gather(dataset: str = "no_pk_genes", k: int = 3, lam: float = 1.0, chains: int = 4,
           sweeps: int = 300, t0: float = DEFAULT_T0, t1: float = DEFAULT_T1,
           qaoa_n: int = 12, qaoa_p: int | None = None, platforms=("exact_cpu", "scalar", "qaoa"),
           qaoa_window: int | None = None, qaoa_start: str | None = None,
           seed: int = 1234) -> Bundle:
    """!
    @brief Loads the inputs, runs each platform once with record_process, reads the history.
    @param qaoa_window If set, QAOA solves the whole instance by Sub-QUBO decomposition with
                       windows of this many qubits (qaoa_n is then ignored).
    @param qaoa_start First team of the decomposition, "greedy" or "random".
    @param qaoa_n QAOA solves the qaoa_n highest-reward drugs (sub_instance()); one qubit
                  per drug, so keep it small on the CPU simulator (12: seconds; 14: minutes).
    @return A Bundle.
    """
    inputs = load_inputs(dataset, k, lam)
    instance = inputs.instance
    results: dict[str, RunResultsMessage] = {}
    for platform in platforms:
        if platform == "qaoa":
            continue
        extra = dict(chains=chains, sweeps=sweeps, T0=t0, T1=t1) if platform in ("scalar", "avx2") else {}
        r = run_traced(instance, platform, seed=seed, **extra)
        if r is not None:
            results[platform] = r
    qaoa_instance, _ = sub_instance(instance, instance.n if qaoa_window else qaoa_n)
    qaoa_landscape = None
    if "qaoa" in platforms:
        r = run_traced(qaoa_instance, "qaoa", seed=seed, qaoa_p=qaoa_p, qaoa_window=qaoa_window,
                       qaoa_start=qaoa_start)
        if r is not None:
            results["qaoa"] = r
            qaoa_landscape = exact_landscape(qaoa_instance)
    return Bundle(inputs=inputs, landscape=exact_landscape(instance), results=results,
                  qaoa_instance=qaoa_instance, qaoa_landscape=qaoa_landscape,
                  history=load_history(),
                  sa_settings=dict(chains=chains, sweeps=sweeps, T0=t0, T1=t1))
