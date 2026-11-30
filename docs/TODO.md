# TODO

Build-out plan, in the order things actually need to happen: **C++ scalar SA and AVX2 first** (Phase 1 — the reference every other platform is checked against), **then CUDA and CUDA-Q** (Phase 2, once that reference exists and Milestone 2 has passed). Dates follow the academic-week schedule in `docs/paper/01_drug_candidacy_proposal/sections/milestones.tex`, anchored to the actual proposal submission (Week 6 = 2026-10-12, this repo's initial commit). Status last checked 2026-11-26 — Week 12.

## Phase 0 — Problem setup (Week 6–7, Oct 12 – Oct 25)

- [x] Frozen, cited data pipeline (`data_collectors.py`): drugs, targets, AD module, interactome, all from live public APIs with a SHA-256 manifest
- [x] Solver-ready `Instance` consolidation (`build_instance()`)
- [x] `judge()` — the independent energy function every result is graded against
- [x] `ModuleConfig`/`RunResultsMessage` — the typed boundary every native backend speaks

## Phase 1 — C++ exact search + scalar/AVX2 SA (Week 7–9, Oct 19 – Nov 8)

The **must-have** priority tier: everything Milestone 2 (Week 10) demos.

- [x] `include/module.hpp` — shared `Instance`/`Config`/`Result` structs, the interface every backend implements
- [x] `src/module_1.cpp` — **exact_cpu**: C++ brute-force oracle, pybind11-bound, built via `scripts/build_native.sh` *(done 2026-10-31)*
- [x] `tests/test_module_1.py` — cross-checked against the independent Python oracle (`Validator.brute_force()`)
- [x] **Target: Nov 1 (end of Week 8)** — scalar C++ SA (swap moves), integer deterministic mode (Philox-seeded, shared accept/reject lookup table) as the reference every later platform must match decision-for-decision — `src/sa_scalar.c`, platform `scalar` (`module_2`), `tests/sa_scalar_test.c`, `tests/test_scalar_sa.py`
- [x] **Target: Nov 8 (end of Week 9)** — AVX2 SA: NASM kernel (`ymm` registers) for the whole chain loop — g update, 8-lane Philox, 8-wide speculative accept test — in `src/asm/sa_avx2.asm`, platform `avx2` (`module_2_avx`); unit-tested against the scalar code bit for bit *(done 2026-11-09, see `docs/modules/sa-avx2.md`)*
  - [ ] the C++ intrinsics twin as a second cross-check (the scalar backend plays that role through T7 for now)
- [x] **Target: Nov 8** — cross-platform agreement test (T7): scalar vs. AVX2 produce identical decisions for a fixed seed (`ModuleConfig.trace_steps`) — `tests/sa_avx2_test.c`, `tests/test_avx2_sa.py` *(done 2026-11-09)*
- [x] **Target: Nov 8** — first sequential-vs-parallel timing table for exact search and SA (`benchmark_analysis.speedup_table()`) — SA scalar vs. AVX2 done in `bench/sa_bench.c` (results in `docs/modules/sa-avx2.md`); `speedup_table()` implemented and printed by `main.py` *(2026-11-09)*; real instances (n = 16, 21) and synthetic ones up to n = 30 timed in `data/real_runs.jsonl`, `data/bench_runs.jsonl`; figures `docs/figures/40_runtime`, `41_speedup`
- [x] **Target: Nov 8** — first best AD combinations for `k in {2, 3}` at two values of `lambda` — `data/real_data_report.md` (λ ∈ {0.5, 1, 2, 3, 5}; best pair rivastigmine + simvastatin, triple + levetiracetam)

### Milestone 2 — mid-project demo (Week 10, Nov 9 – Nov 15)

- [x] Exhaustive Python check over all 2^16 patterns on a 16-drug instance confirms the QUBO's best pattern is valid and matches the exact-search answer — `tests/test_qubo_exhaustive.py` (real n = 16 and synthetic, k ∈ {3, 5}, penalty multipliers 1.1/2/4; minimizer, energy and tie count vs. `Validator.brute_force()` and `exact_cpu`) *(2026-11-26)*
- [x] CPU exact search matches the independent oracle's best combination and tie count — `tests/test_module_1.py`
- [x] Scalar C++, AVX2, and (if ready) CUDA v1 SA make identical decisions for a fixed seed — scalar vs. AVX2 (T7); CUDA not built
- [x] Live demo + first timing table — midterm video linked in the README

## Phase 2 — CUDA + CUDA-Q (Week 11–13, Nov 16 – Dec 6)

The **should-have**/**optional** tier, built only once Phase 1's reference exists (SA correctness depends on having something to check against first).

- [x] **Target: Nov 15** — CUDA exact-search kernel, cross-checked against `exact_cpu` — platform `exact_cuda` (`src/exact_cuda.cu`, `module_4_cuda`); same team, energy (bit for bit) and tie count, `tests/test_exact_cuda.py`; 6–12× over `exact_cpu` on 1–77 M teams, see `docs/modules/exact-cuda.md` *(2026-11-26)*
- [x] **Target: Nov 22** — CUDA SA v1 (one thread per chain), platform `cuda` (`src/sa_cuda.cu`, `module_4_cuda`); same decisions as `scalar` for a fixed seed, bit for bit (T7: `tests/sa_cuda_test.cpp`, `tests/test_cuda_sa.py`) — see `docs/modules/cuda-sa.md` *(2026-11-30)*
- [x] **Target: Nov 22** — install CUDA-Q; standard QAOA (penalty-encoded `k`-exactly constraint) on `n <= 16`, checked against the exact-search answer
  - [x] Sub-QUBO decomposition (`qaoa_window`): team windows of m qubits, up to n = 64 tested, past the 26-qubit limit — `include/qaoa/decomposition.hpp`, `python/bench_decomposition.py` *(2026-11-26)*
  - [x] Decomposition performance study complete (295 runs, `data/qaoa_decomposition_report.md`, figures `50–52`): random start 75% optimal, greedy start 100%, one full circuit 21%. The CUDA-Q worker leaks memory per circuit, which caused the earlier OOM; long loops now restart it past 2 GiB (`module_interface.recycle_isolated_workers()`) *(2026-11-26)*
- [x] **Target: Nov 29** — CUDA SA v2 (warp per chain), platform `cuda_warp`, same T7 checks *(2026-11-30)*
  - [x] Throughput / time-to-answer / energy (nvidia-smi) study: `python/bench_cuda_sa.py`, `python/gpu_energy.py` → `data/cuda_sa_report.md`, figures `60–61` *(2026-11-30)*
  - [ ] Nsight profiling: `scripts/profile_nsight.sh` + `python/nsight_summary.py`. Tools installed (`nsys` 2026.5, `ncu` 2026.4, pacman `extra`) *(2026-11-30)*
    - [x] Nsight Systems: `docs/profiling/nsight_systems_summary.md` — kernels 99.93% of GPU time, transfers 4.5 ms, v2 7.8x faster than v1; in the paper *(2026-11-30)*
    - [ ] `ncu` part: blocked by `ERR_NVGPUCTRPERM` (driver `RmProfilingAdminOnly: 1`). Either run `sudo -E scripts/profile_nsight.sh --ncu-only`, or set `options nvidia NVreg_RestrictProfilingToAdminUsers=0` in `/etc/modprobe.d/nvidia-prof.conf` and reboot
- [x] **Target: Nov 29** — QAOA for `n` up to 24; study the effect of `lambda` on the chosen combination — n = 24 done (one circuit, ~2 min; decomposition, seconds). λ study: `python/qaoa_lambda_study.py`, `data/qaoa_lambda_report.md`, figure `53_qaoa_lambda` (140 runs, both real datasets, k ∈ {2, 3}, λ ∈ {0.5…5}). The exact team does not change across λ ∈ [0.5, 5]. Decomposed QAOA finds it in 100% of runs, one full circuit in 37% (0% at n = 16, k = 3, where only ~0–1% of shots are valid) *(2026-11-26)*
- [x] **Target: Nov 29** — large-instance speed tests: scalar vs CUDA v1/v2 for n up to 2048 and R up to 16384 (`data/cuda_sa_report.md`); AVX2 measured separately on Windows (`docs/modules/sa-avx2.md`) *(2026-11-30)*
- [x] *(stretch)* XY-mixer QAOA from a Dicke state — `XYMixerQaoa` (`qaoa_ansatz="xy"`): Bärtschi–Eidenbenz Dicke preparation + ring XY mixer on the unpenalized QUBO; every shot is valid (`tests/test_qaoa.py`: Dicke uniformity, 100% valid shots) *(2026-11-30)*
  - [x] Decomposition search options: `qaoa_window_rule="rotate"`, `qaoa_impact="swap"`, `qaoa_kicks` (iterated local search), `qaoa_restarts`; defaults unchanged *(2026-11-30)*
  - [x] Exact-window ablation (`qaoa_inner="exact"`): QAOA windows and exact windows end at the same energy on all 135 paired runs (`data/qaoa_ablation_report.md`) *(2026-11-30)*
  - [x] Improvement study `python/qaoa_improvements_study.py` → `data/qaoa_improvements_report.md`: one circuit 12% → 92% (XY), decomposition 42% → 89% (kicks + restarts) *(2026-11-30)*

### Milestone 3 — final submission (Week 13, Nov 30 – Dec 6)

- [x] `benchmark_analysis.speedup_table()` *(done 2026-11-09)*
- [x] `benchmark_analysis.time_to_answer()` — the `evaluation.tex` form, t_run · ⌈ln 0.01 / ln(1 − p_succ)⌉ over seeds, each platform at its fastest setting; no solver changes needed *(2026-11-26)*
  - [ ] *(optional)* first-hit times reported by the solvers, for early stopping in time-to-answer runs
- [x] `literature_crosscheck()` wired to a real `collect_validation_list()` — works from the cached ClinicalTrials.gov file; now matches whole words, so "Rivastigmine 9.5 mg/24 h" counts (`tests/test_literature_crosscheck.py`) *(2026-11-26)*
- [x] `report.ipynb` — the sequential-vs-parallel narrative, figures F2–F5, tables T1–T2 (`evaluation.tex`) — figures, timing and correctness sections done (`python/visualize.py`); parallel-algorithms discussion, time-to-answer table, `exact_cuda` check, T7 cell and literature section added *(2026-11-26)*; F5 cell (SA time to answer on scalar / CUDA v1 / CUDA v2, with Wilson intervals) and the all-modules summary cell added *(2026-11-30)*
- [ ] GitHub submission: source, build/benchmark scripts, parallel-algorithm discussion, timing results — all present in the repo (`README.md` → `docs/overview.md`, `docs/modules/*`, `data/*_report.md`); remaining: tag a release and commit the latest runs
- [ ] *(optional)* conference-paper writeup — `docs/paper/02_publication_manuscript/` (IEEE, `main.tex` + `preamble/` + `sections/` (Results split into `sections/results/`), compiles, 12 pages: must be cut to 6–8)
  - [x] 95% Wilson intervals on every success rate: `stats_util.wilson()`, in `benchmark_analysis.time_to_answer()` (`p_lo`, `p_hi`, `t_answer_lo`, `t_answer_hi`), the decomposition, λ, ablation, GPU-SA and summary reports, and the paper *(2026-11-30)*
  - [x] All-modules-vs-exact-CPU table at λ = 2 with measured scaling in n and k (`python/summary_study.py`, `data/summary_report.md`, figure `70_scaling`) *(2026-11-30)*
  - [x] Pipeline diagram (TikZ), AVX2 `ymm` listing, AVX2 speedup figure (`python/plot_avx2.py`, `43_avx2_speedup`), dataset definitions ("no PK genes" = 65 CYP/UGT/ABC/SLC/ALB/FMO5 genes removed) *(2026-11-30)*
  - [x] Extended study (laptop): 20 SA seeds, n up to 256, real k = 2–7, XY variants, 6,604 runs (`data/summary_ext_report.md`, figure `71_scaling_ext`); paper Table IV now uses it — CUDA SA v2 17,200x over exact CPU at n = 256 *(2026-11-30)*
  - [ ] Same studies on the friend's WSL machine (main machine from now on): `docs/setup/run-on-another-machine.md`; compare with the laptop results
  - [x] Why decomposition drops to 0% at large n (`python/decomposition_diagnosis.py`, `data/decomposition_diagnosis_report.md`): not QAOA — (1) window coverage (base run sees 11% of drugs at n = 256), (2) dense random synthetic P makes a rugged landscape (141 local optima at n = 128 vs 1 for the real 8%-dense P). At realistic density the improved decomposition is 100% up to n = 256. In the paper's discussion and limitations *(2026-11-30)*
  - [ ] Scaling at realistic density: `summary_study.py --extended --density 0.08` (runbook step 4.4b, friend's machine)
  - [x] `ModuleConfig.qaoa_max_qubits` checked: a 27-qubit XY circuit ran on the 4 GB laptop GPU (100% valid shots) *(2026-11-30)*
  - [x] Confirmed from the full texts (`docs/refs/`) that Wu et al. 2023 (CSBJ) and Funari et al. 2025 (Biotechnol. Rep.) rank single drugs only; bib entries completed *(2026-11-30)*
  - [x] XY mixer + decomposition search results in the paper (`data/qaoa_improvements_report.md`, figure `54`) *(2026-11-30)*
  - [ ] Nsight results; acknowledgment

## Out of scope this term

Real quantum hardware, safety/side-effect data, parallel tempering, multi-core CPU parallelism — see `docs/paper/01_drug_candidacy_proposal/appendices/limitations.tex` for the full, reasoned list.
