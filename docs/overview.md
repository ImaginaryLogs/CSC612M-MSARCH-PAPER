# Overview

## The problem

Pick the best combination of *k* drugs against an Alzheimer's-disease (AD) gene module: each drug gets a reward `w_i` (network closeness to the AD module — the stronger its biological case), and each pair gets a penalty `P_ij` (how much their targets overlap — redundant coverage is worth less than complementary coverage). The objective solvers optimize is

```
E(selection) = -sum(w_i) + lambda * sum_{i<j in selection} P_ij
```

lower is better. This is a small combinatorial optimization problem (choose `k` of `n`), which makes it a clean testbed for comparing solver platforms: the same objective, same input, four different pieces of hardware/software to produce an answer.

The full derivation (closeness scores, separation, QUBO/Ising encoding) is in `docs/paper/01_drug_candidacy_proposal/appendices/formulation.tex`; this doc stays at the pipeline level.

## The pipeline

```
data_collectors.py  ->  Instance  ->  module_interface.py (per platform)  ->  validation.py  ->  benchmark_analysis.py
     (collect)          (consolidate)         (solve)                          (grade)              (compare timing)
```

`python/evaluate.py` (`./run.sh` option P; on native Windows `run.bat` option P) runs the whole evaluation on top of these: tests, agreement, timing, time to answer, memory and a report ([`modules/evaluation.md`](modules/evaluation.md)). `orchestrator.py` runs these in sequence; `main.py` is just the CLI front door. See `docs/architecture.md` for the file layout and `docs/modules/orchestrator.md` for the stage-by-stage contract.

1. **Collect** (`data_collectors.py`) — pulls drugs, their gene targets, the AD gene module, and a protein-protein interactome from live, cited public APIs (DGIdb, NCBI, STRING), caching every raw response under `data/raw/` with a SHA-256 manifest for provenance.
2. **Consolidate** (`data_collectors.build_instance()`) — turns that into one solver-ready `Instance`: `n` drugs, reward vector `w`, penalty matrix `P`, choose `k`.
3. **Solve** (`module_interface.py`) — dispatches the same `Instance` to whichever platforms were requested. Every backend speaks the same two dataclasses: `ModuleConfig` in, `RunResultsMessage` out. Nothing downstream needs to know whether a result came from C++, assembly, a GPU kernel, or a quantum circuit simulator.
4. **Grade** (`validation.py`) — `judge()` independently recomputes `E(selection)` for every result (a solver never grades its own answer), and `Validator(brute_force=True)` can additionally compute the true optimum to check a heuristic actually found it.
5. **Compare** (`benchmark_analysis.py`) — turns accumulated `RunResultsMessage` records into the sequential-vs-parallel timing tables/figures the course asks for.

## Platforms, and where each one stands

| Platform | What it is | Status |
|---|---|---|
| `exact_cpu` | C++ brute force: every `k`-combination, `O(C(n,k)*k^2)` — the verified oracle every other platform is checked against | **Built** (`include/module.hpp` + `src/module_1.cpp`) |
| `exact_avx2` | The same exact search, each team's last drug scored four at a time in NASM assembly (`ymm` registers) | **Built** (`src/asm/exact_avx2.asm` + `src/exact_avx2.cpp` + `src/module_1_avx.cpp`); same team, energy and tie count as `exact_cpu`, bit for bit; 6.3–10.5× faster by whole call — see [`modules/exact-avx2.md`](modules/exact-avx2.md) |
| `scalar` | Simulated annealing (swap moves), plain scalar C — the reference the SIMD/GPU versions must match decision-for-decision | **Built**, float mode (`src/sa_scalar.c` + `src/module_2.cpp`); the proposal's integer deterministic mode was not built |
| `avx2` | The same SA, hot loop in NASM assembly (`ymm` registers): g update, 8-lane Philox, 8-wide speculative accept test | **Built** (`src/asm/sa_avx2.asm` + `src/sa_avx2.c` + `src/module_2_avx.cpp`); same decisions as `scalar`; 2.4–3.5× faster at 64 chains — see [`modules/sa-avx2.md`](modules/sa-avx2.md) |
| `cuda` | SA with many independent chains, one GPU thread per chain (v1) | **Built** (`src/sa_cuda.cu` + `src/module_4_cuda.cpp`); same decisions as `scalar` and `avx2` — see [`modules/sa-cuda.md`](modules/sa-cuda.md) |
| `cuda_v2` | The same, one warp (32 threads) per chain, `g` in shared memory (v2); also accepted as `cuda_warp` | **Built** (`src/sa_cuda_v2.cu`); same decisions as `cuda`, `scalar` and `avx2`; faster than v1 at every size and chain count measured, except a tie at n = 64 with 16,384 or more chains; 28–60× the swaps per second of one AVX2 thread, each at its best chain count (CPU rates at high chain counts are estimates) |
| `qaoa` | QAOA on CUDA-Q's GPU state-vector simulator (no quantum hardware): a penalty-encoded standard circuit or an XY circuit that keeps exactly `k` drugs; Sub-QUBO decomposition (windows) past 26 qubits | **Built** (`src/module_3_qaoa.cpp`, `src/qaoa/`) — see [`modules/qaoa-cudaq.md`](modules/qaoa-cudaq.md) |
| `exact_cuda` | GPU exact search, cross-checked against `exact_cpu` | **Built** (`src/exact_cuda.cu` + `src/module_4_cuda.cpp`); same team, energy and tie count as `exact_cpu`, bit for bit; up to 44.7× faster by whole call — see [`modules/exact-cuda.md`](modules/exact-cuda.md) |

The speed figures in this table are from the [full evaluation run of 2026-11-30](modules/evaluation.md#results-full-run-2026-11-30) (Core Ultra 7 265KF with one CPU thread, RTX 5070 Ti, WSL), except the v1-against-v2 comparison, which is from the sweep in [`modules/sa-cuda.md`](modules/sa-cuda.md).

`exact_cpu` exists specifically to make the rest of this list checkable: `OrchestratorConfig.brute_force_check=True` runs the same instance through the oracle and flags any heuristic answer that isn't actually optimal.

## Why this split (Python orchestrates, C++/CUDA/CUDA-Q solve)

Keeping every solver behind one typed boundary (`ModuleConfig`/`RunResultsMessage`) means the orchestration, grading, and benchmarking code never changes as new platforms land — only `module_interface.py`'s dispatch and a new `src/module_*.cpp` (or `.cu`, or CUDA-Q script) are added. This is also what makes a fair sequential-vs-parallel timing comparison possible: every platform is handed the exact same `Instance` and graded by the exact same `judge()`.

## See also

- [`architecture.md`](architecture.md) — file structure and where logic lives
- [`modules/`](modules) — one doc per `python/` module
- Final paper, in two versions: [laptop GPU results (RTX 3050 Ti)](paper/02_publication_manuscript/main.pdf) and [desktop results (RTX 5070 Ti)](paper/03_publication_manuscript_rtx5070ti/main.pdf)
- [Final presentation slides](presentation/CSC612M_Final_Project_Slides.pdf)
- `docs/paper/01_drug_candidacy_proposal/` — the proposal's sources (problem, related work, formulation, evaluation plan)
