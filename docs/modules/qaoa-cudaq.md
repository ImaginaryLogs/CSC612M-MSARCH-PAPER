# `src/qaoa/`: QAOA with CUDA-Q (platform `qaoa`)

The `qaoa` backend is native C++ compiled by CUDA-Q's `nvq++`, like the scalar/AVX2/CUDA SA backends. Everything after the Python handoff runs in C++: encoding, every circuit evaluation, the COBYLA loop, sampling and decoding. `t_kernel` times exactly that span, so QAOA is not penalised by Python overhead in the cross-platform comparison. The math follows the proposal: `docs/paper/01_drug_candidacy_proposal/appendices/quantum.tex` and `formulation.tex`. Install: [`docs/setup/cuda-q.md`](../setup/cuda-q.md).

## The pipeline

```
data_collectors.Instance ─▶ module_3_qaoa.solve()                 (pybind11 adapter)
                               │
   CombinationProblem ──ConstraintEncoding──▶ Qubo                 encoding.hpp
                               │
                    DecomposedSolver: split ─▶ [SubProblem…]       decomposition.hpp
                               │                 │ each Qubo
                               │        QaoaSolver.solve(Qubo)      solver.hpp
                               │          ├ IsingModel::from_qubo   problem.hpp
                               │          ├ Ansatz.bind / expectation / sample   ansatz.hpp  ◀ only CUDA-Q user
                               │          ├ AngleOptimizer.optimize(cost = <H>)  optimizer.hpp
                               │          └ Decoder.decode(counts)  decoder.hpp
                               │                 │ SolveReport
                    merge ◀────────────────────── ┘
                               │
            dict: best, e_solver, t_kernel, …, extra{valid_share, n_evals, …}
```

| Stage | Pattern | Now | Slot for |
|---|---|---|---|
| `ConstraintEncoding` | Strategy | `PenaltyEncoding`: `A = mult · max(w_max, λ·R_max)` | XY-mixer encoding (no penalty) |
| `Ansatz` | Strategy | `StandardQaoa`: \|+⟩ⁿ, then p × [RZ(2γh), CX·RZ(2γJ)·CX, RX(2β)] | `XYMixerQaoa` from a Dicke state |
| `AngleOptimizer` | Strategy | `InterpCobyla`: p=1 20×20 grid → COBYLA; p>1 INTERP + 2 random starts, ≤ 300 evals each | other optimizers |
| `Decoder` | — | best *valid* sample (exactly `target_ones` ones), never repaired; ties, valid share | — |
| `QaoaSolver` | Facade + Template Method | fixed order of the stages above; built by `make_solver(QaoaConfig)` (Factory) | — |
| `Decomposer` / `Merger` | Strategy, wrapped by `DecomposedSolver` | `IdentityDecomposer` (one full circuit) or `TeamWindowDecomposer` (Sub-QUBO, `qaoa_window`); `GreedyMerger` | other window choices |

The data types are plain structs: `CombinationProblem`, `Qubo`, `IsingModel`, `QaoaParams`, `QaoaConfig`, `SampleStats`, `Decoded`, `SolveReport`, `SubProblem`, `GlobalState`.

## Sub-QUBO decomposition

`QaoaSolver` takes a `Qubo`, never an `Instance`, so a sub-QUBO is solved by the same code. With `ModuleConfig.qaoa_window = m` (CLI `--qaoa-window M`) and m < n, `module_3_qaoa` runs the method of the proposal (`limitations.tex`, "Splitting large problems for QAOA"; related to qbsolv, Booth et al. 2017):

1. **Start** from a valid team: `greedy_start()` (add the drug that lowers the energy most, k times) or, with `qaoa_start="random"`, `random_start()`.
2. **Split** (`TeamWindowDecomposer`): the window is the current team plus m − k outsiders. Half are the outsiders with the lowest g_j = a_j + Σ_{i∈team} b_ij (the energy change if j joined the team, the quantity SA tracks as g). The other half are random, seeded per round, so later rounds look at other drugs. Every other drug is fixed to 0, and `Qubo::restrict()` folds the fixed drugs in. The window must still choose exactly k, and the current team is one of its valid answers.
3. **Solve** the m-qubit window with the unchanged `QaoaSolver`.
4. **Merge** (`GreedyMerger`): take the window's best valid sample only if it lowers the global energy. The team's energy therefore never increases (tested).
5. **Repeat** until `patience` (3) rounds in a row bring no improvement, or `qaoa_rounds` (default 20) rounds have run.

This lifts the 26-qubit limit: a 27-drug instance runs as 8-qubit circuits (tested). It is exact *inside* a window but local *between* windows. It can stop at a team that no small change improves, when the optimum differs in more drugs than a window has free slots (see `test_decomposition_improves_monotonically`, case n=16, k=4, m=9).

**What QAOA contributes.** The greedy start is strong. On the real 21-drug data (`no_pk_genes`) it is already optimal for k=3 and k=7, so a greedy-start run "finds the optimum" with zero improving rounds. To measure QAOA itself, use `qaoa_start="random"`. From a random team, 10- and 12-qubit windows reach the true optimum on that data for both k=3 (one improving round) and k=7 (three to four), in 3–13 s on the RTX 3050 Ti. One full 21-qubit p=1 circuit does not reach it (E = −1.931 vs −2.336 at k=3).

`extra["decomposition"]` reports `method`, `window`, `start`, `rounds`, `improvements`, `start_energy`, `round_energies` (the team's f after each round), `sub_valid_share`, `sub_best_energy` and `sub_evals`. With decomposition, `n_evals`, `t_optimize`, `t_sample`, `proposals` and `accepts` are summed over every sub-solve. `qubits` is the widest circuit. The per-solve fields (`valid_share`, `best_share`, `expectation`, `gammas`, `betas`, `top_samples`) describe the last window, and `ties` is 0. `python/visualize.py --qaoa-window M` draws the rounds (`32_qaoa_decomposition`).

**Performance study.** `python/bench_decomposition.py` compares decomposed QAOA (windows 8/10/12, greedy and random starts, 5 seeds) with one full circuit, SA (4 × 1000) and exact search. It runs on the real instances and on synthetic instances up to 64 drugs. Results go to `data/qaoa_decomp_runs.jsonl` (resumable), the summary to [`data/qaoa_decomposition_report.md`](../../data/qaoa_decomposition_report.md), and the figures to `docs/figures/50–52_*`. `--report` rebuilds the report from the saved runs.

Another window choice is a new `Decomposer`. A smarter acceptance rule is a new `Merger`.

**λ study.** `python/qaoa_lambda_study.py` runs exact search, one full circuit (3 seeds) and decomposed QAOA (m = 10, random start, 3 seeds) on both real datasets for k ∈ {2, 3} and λ ∈ {0.5, 1, 2, 3, 5}. It shows how λ changes the exact team, and how often QAOA picks it. Runs go to `data/qaoa_lambda_runs.jsonl` (resumable), the summary to [`data/qaoa_lambda_report.md`](../../data/qaoa_lambda_report.md) and the figure to `docs/figures/53_qaoa_lambda.*`.

**Memory.** CUDA-Q keeps memory from every circuit evaluation, about 60–90 MB per decomposed n = 16 solve, so the worker process grows without bound. Both studies call `module_interface.recycle_isolated_workers()` after each run, restarting the worker past 2 GiB (`--worker-max-gb`). For extra safety, run long studies under a memory cap, e.g. `systemd-run --user --scope -p MemoryMax=5G -p MemorySwapMax=0 uv run python/bench_decomposition.py`.

## Configuration

`ModuleConfig` fields: `qaoa_p` (default 1), `qaoa_penalty_mult` (default 1.1, must be > 1), `shots` (default 8192), `seed`, and for decomposition `qaoa_window` (default: none, one circuit), `qaoa_rounds` (default 20) and `qaoa_start` (`"greedy"` or `"random"`). On the CLI they are `--qaoa-p`, `--penalty-mult`, `--shots`, `--qaoa-window`, `--qaoa-rounds` and `--qaoa-start`. `max_qubits` is 26: 2²⁶ fp32 amplitudes take 512 MiB, which fits the 4 GB RTX 3050 Ti. A larger circuit is refused with a pointer to `qaoa_window`.

## What comes back

| field | meaning |
|---|---|
| `best` | the best valid sample's drugs; `[]` if no sample was valid (graded invalid) |
| `e_solver` | f(best), recomputed from w and P |
| `t_kernel` | seconds in C++, from encoding through decoding |
| `proposals` / `accepts` | shots drawn / shots that were valid |
| `extra` | `valid_share`, `best_share`, `mean_valid_energy` (for the quality ratio r), `n_evals`, `expectation`, `gammas`, `betas`, `penalty_A`, `qubits`, `two_q_gates_per_layer`, `t_optimize`, `t_sample`, `target`, `subproblems`, `rounds`, and `decomposition` (with `qaoa_window`, see above) |

`best_share` is the share of shots that hit the best energy *found*. With `--brute-force-check` it equals P_opt whenever `is_optimal` is true.

## Process isolation

The module runs in its own worker process (`python/_isolated_worker.py`), behind `module_interface._IsolatedModule`. Why: CUDA-Q's plugins only load when made global, and once CUDA-Q's libc++ runtime is global, C++ exceptions from the GCC-built modules abort Python. The worker starts once and costs about 0.3 ms per call. That cost falls outside `t_kernel`.

## Tests

- `tests/qaoa_math_test.cpp` (`ctest --test-dir build-cudaq`, no GPU): exhaustive checks of the Ising round-trip, QUBO = f on valid patterns, the penalty bound (T3), `restrict`, INTERP, the decoder, and the decomposition (`greedy_start`, `random_start`, team windows and their sub-QUBOs against the parent, `GreedyMerger` never accepting a worse team).
- `tests/test_qaoa.py`: qubit order (T6), optimality against the brute-force oracle (n ≤ 12, p ∈ {1, 2}), the penalty bound, reproducibility, bad-input errors, and decomposition (monotone rounds, reaching the optimum, 27 drugs in 8-qubit windows, random start, recording).
- `tests/test_cudaq_load.py`: the CUDA-Q load path.

## Measured (RTX 3050 Ti, seed 3)

All runs found the brute-force optimum:

| n | k | p | valid share | evals | t_kernel |
|---|---|---|---|---|---|
| 8 | 2 | 1 | 0.47 | 437 | 0.48 s |
| 12 | 3 | 1 | 0.42 | 435 | 0.91 s |
| 12 | 3 | 2 | 0.53 | 1271 | 4.23 s |
| 16 | 4 | 2 | 0.45 | 1338 | 10.3 s |
