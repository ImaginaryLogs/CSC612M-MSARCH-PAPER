# Visualization: `python/viz_data.py`, `visualize.py`, `visualize_html.py`

Figures of the inputs, of what happens inside modules 1–3, and of the recorded runs, in two forms from one data layer:

```
viz_data.py        load cached inputs, run one traced solve per platform, shape the run history
visualize.py       matplotlib figures (PNG/PDF for the paper, and report.ipynb)
visualize_html.py  one self-contained interactive page (plotly.js inlined, works offline)
```

```sh
uv run python/visualize.py                      # -> docs/figures/*.png, *.pdf
uv run python/visualize_html.py                 # -> docs/figures/dashboard.html
uv run python/visualize.py --k 7 --qaoa-n 10 --formats png,svg --out /tmp/figs
```

Options (both scripts): `--dataset` (a folder under `data/raw/extended/`, default `no_pk_genes`, the data behind `data/real_data_report.md`), `--k`, `--lam`, `--chains`/`--sweeps` (the traced SA run), `--qaoa-n`, `--qaoa-p`, `--qaoa-window`/`--qaoa-start` (solve the whole instance by Sub-QUBO decomposition instead of a top-N subset), `--skip-qaoa`. The matplotlib and plotly libraries are in the `viz` dependency group, which `uv sync` installs by default.

## Data (`viz_data.py`)

- `load_inputs(dataset, k, lam)` reads the cached instance (`instance_seed1234.npz`: names, w, P, z), that dataset's STRING `interactome_string.tsv`, `ad_module.json` and every `dgidb_*.json`. It is **read-only**: unlike the `collect_*()` functions it never downloads and never writes `data/frozen/manifest.json`. Genes are named by their STRING symbol, so nothing is resolved to Entrez IDs. This is why the graph has 626 genes / 14,789 edges rather than the report's 625 / 14,738 (a few symbols have no Entrez ID).
- `exact_landscape(instance)` does what module 1 does: it scores all C(n, k) teams (vectorized `validation.judge`). Its optimum matches `exact_cpu` (tested).
- `run_traced(instance, platform, ...)` calls `run_module` with `ModuleConfig.record_process=True` (see [`module-interface.md`](module-interface.md)). It returns `None` for a platform that isn't built here.
- `sub_instance(instance, size)` keeps the `size` highest-reward drugs. QAOA needs one qubit per drug: on the CPU simulator 12 qubits take seconds and 14 take about two minutes, so the QAOA view defaults to `--qaoa-n 12`. A GPU build (`AD_CUDAQ_TARGET=nvidia`) handles all 21.
- `load_history()` concatenates `data/real_runs.jsonl`, `bench_runs.jsonl` and `runs.jsonl`, adding `success` (within 1e-6 of `extra["e_optimal"]`) and `teams` (C(n, k)). `sweep_success()`, `exact_scaling()` and `platform_times()` summarize it. `platform_times()` exists because exact and SA runs never share a seed/chains/sweeps group, so `benchmark_analysis.speedup_table()` cannot pair them.
- `gather(...)` builds a `Bundle` holding all of the above, which both front-ends draw from.

## Figures

| File | What it shows |
|---|---|
| `01_interactome` | STRING network (largest component), AD-module genes, the optimal team's drug targets |
| `02_drug_scores` | proximity z, reward w and target counts per eligible drug |
| `03_penalty_matrix` | the overlap penalty P |
| `10_exact_landscape` | module 1: histogram of every team's energy, the optimum, each solver's answer and its rank |
| `11_exact_scaling` | exact time vs. C(n, k) from the run history |
| `20_sa_energy` | module 2: each chain's current and best-so-far energy per sweep, with the cooling schedule |
| `21_sa_acceptance` | module 2: share of swaps accepted per sweep |
| `22_sa_sweep_success` | single-chain SA: success rate and time vs. sweep budget |
| `30_qaoa_convergence` | module 3: ⟨H⟩ per circuit evaluation (grid, then COBYLA), and ⟨H⟩ over the p = 1 (γ, β) grid |
| `31_qaoa_samples` | module 3: the most frequent measured teams (valid or not, optimum hatched), valid/best shot shares, angles |
| `32_qaoa_decomposition` | with `--qaoa-window`: the team's energy per decomposition round, each window's best valid sample, valid shares |
| `40_runtime`, `41_speedup`, `42_validity` | the recorded runs: time vs. C(n, k), exact/SA time ratio, validity and optimality |
| `50_decomp_quality`, `51_decomp_time`, `52_decomp_rounds` | written by `python/bench_decomposition.py`: optimal share and gap per solver on the real instances, time vs. n (one circuit vs. decomposition), rounds and progress from a random team |

The dashboard has the same sections. Its interactome is zoomable, hovering a gene shows the drugs that target it, and a dropdown highlights one drug's targets. Click legend entries to hide or show series. `python/report.ipynb` draws the figures inline.

Only the scalar backend records an SA energy trace. The AVX2 backend makes the same decisions for the same seed (test T7), so the scalar trace stands for both.

Tests: `tests/test_visualize.py` uses a synthetic `Inputs`, so it doesn't need `data/raw` (which isn't in git). The real-data check runs only when the cache is present.
