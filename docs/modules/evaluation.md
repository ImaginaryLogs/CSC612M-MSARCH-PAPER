# The evaluation pipeline: `python/evaluate.py`

One command that runs the project's whole test pipeline across C (`scalar`, `exact_cpu`), AVX2 (`avx2`), CUDA (`exact_cuda`, `cuda`, `cuda_v2`) and, where CUDA-Q is built, the quantum solver (`qaoa`), and measures what the proposal asks for (`evaluation.tex`): speed with its timing method, large problems picking 3, 5 and 8, time to answer, peak memory, and GPU memory bandwidth and occupancy.

| File | What it is |
|---|---|
| `python/evaluate.py` | The stages, in order, and the report |
| `python/eval_protocol.py` | The timing method, temperature calibration, the machine record, the peak-memory worker |
| `python/nsight_report.py` | Reads Nsight Compute reports (`scripts/profile_cuda.sh ncu`, or `profile_cuda.ps1 -Tool ncu`) |
| `include/sa_mem.h`, `src/sa_mem.c`, `src/sa_mem_hooks.h` | Counts the C and AVX2 solvers' heap memory |
| `tests/test_evaluate.py` | The method, the memory figures and a tiny end-to-end run |

## Running it

In WSL (or Linux):

```sh
./run.sh                      # choose P, then 1 (quick) or 2 (full)
./run.sh --pipeline           # quick, without the menu; exit code 1 if a stage failed
./run.sh --pipeline full
```

`./run.sh` first builds what changed (into `build-linux/`), then runs `python/evaluate.py` with `ctest`; `--nsight` also runs Nsight Compute first. By hand, with the project's Python (`./run.sh --py`): `./run.sh --py python/evaluate.py --mode quick|full [--out DIR] [--build-dir DIR] [--ctest PATH] [--skip-tests] [--nsight] [--ncu-dir DIR]`. On native Windows, `run.bat --pipeline [quick|full]` does the same with the build in `build\` (run as Administrator, it adds `--nsight`).

Close other programs first. **Quick** uses 128 and 512 drugs, 10 seeds (about 7 minutes in WSL with the quantum solver, 3.5 without). **Full** (the proposal's 128–2,048 drugs, 20 seeds) takes much longer, mostly in time to answer.

Results go to `data/evaluation/<mode>-<date>/` (git-ignored): `report.md`, the CSV files behind every table (`timing.csv`, `tta.csv`, `tta_settings.csv`, `tta_kernel_only.csv`, `memory.csv`, `exact_timing.csv`, `agreement.csv`, `real_data.csv`, `hardware_counters.csv`, `qaoa.csv`, `qaoa_memory.csv`), every timed run (`*_runs.jsonl`), the settings file (`settings.json`: each problem's temperatures and reference answer), `machine.json` and `stages.json`. `data/evaluation/latest-<mode>.md` is a copy of the newest report. It does not write to `data/runs.jsonl` or any other data file.

## Stages

| # | Stage | What passes |
|---:|---|---|
| 1 | Machine and settings | CPU, power plan, GPU, driver, clocks, how busy the GPU is; which platforms run. Then pins the timing thread to logical CPU 0 (in WSL a virtual CPU; the report names Windows' power plan, which still sets the clocks). CUDA-Q's worker process starts during the platform check, so it is not pinned |
| 2 | Tests | `ctest` and `pytest` pass (plot tests are left out if matplotlib is not installed) |
| 3 | Real AD data | The project's pipeline on the cached data (collect, build, k = 2 and 3, every solver including `qaoa` where available, the judge). Read only and offline: skipped if the data is not downloaded |
| 4 | Temperatures | T0 and T1 per large problem |
| 5 | Agreement | On every large problem, all annealers make identical decisions and return the same result; `exact_avx2` and `exact_cuda` match `exact_cpu` where the CPU is fast enough |
| 6 | Reference answers | Exact where feasible, otherwise "best known" |
| 7 | Exact search timing | `exact_cpu`, [`exact_avx2`](exact-avx2.md) and `exact_cuda` with the timing method (`exact_avx2` on the same cases as `exact_cpu`) |
| 8 | Speed | Latency and throughput with the timing method; every repeat gives the same answer |
| 9 | Time to answer | Each platform at its best chain count |
| 10 | Quantum solver (QAOA) | Single circuits against the exact optimum, window mode on the large problems against their references, and memory. Every answer agrees with the judge, a seed repeats its answer, and nothing beats an exact optimum. Skipped where `qaoa` is not built (native Windows) |
| 11 | Peak memory | Each case in a fresh process |
| 12 | GPU hardware counters | The newest Nsight Compute reports, or how to make them |

A stage that cannot run (no GPU, no cached data, no counters) is skipped with the reason. A failed stage does not stop the others, and the exit code is 1.

## How each thing is measured

**Problems.** The "Large (speed)" family: random synthetic instances (labeled synthetic), n = 128, 256, 512, 1,024, 2,048 (quick: 128, 512), k = 3, 5, 8, λ = 1, seed 2026.

**Temperatures** (`classical_solvers.tex`): geometric from T0 to T1, chosen per problem so the mean acceptance of uphill swaps is 80% at T0 and 0.1% at T1. It is measured on 20,000 random swaps from random teams, using the same ΔE the solvers compute. The values are saved in `settings.json`.

**Timing method** (`evaluation.tex`): 2 warm-up runs, then 10 timed runs with the same seed. The report gives the median and interquartile range. Before each GPU setting, the GPU is also kept busy for 0.5 s (`eval_protocol.wake_gpu`). After idling, for example while the CPU is timed, this GPU drops its memory clock to 405 MHz, and two millisecond-long warm-ups do not bring it back: exact search at n = 512 then timed 35% slower. Times are kept apart:

- **kernel:** CPU, `steady_clock` around the solver call; GPU, CUDA events around the kernels.
- **copies:** GPU copies to and from the device (CUDA events).
- **solver call:** the whole native call. For the GPU annealers it includes building λP on the host and allocating GPU memory; `exact_cuda` has no whole-call timer, so it is kernels plus copies.
- **total:** the Python module call.

Throughput is proposals (or teams) divided by the median solver call, with the GPU's kernel-only rate beside it. Speed runs use max(20, 25,600 / n) sweeps, the same as `sa_cuda_bench`. Latency is one chain. The CPU is timed at 1 and 64 chains, the GPU at 1, 64 and 4,096 (full: also 512 and 16,384), and every comparison is at **equal chain counts**. A CPU solve first builds λP once, on one thread (about 30 ms at n = 2,048, 0.5 s at 8,192), so CPU rates rise with the chain count. At counts the CPU was not timed at, its rate (≈ in the report) comes from time = setup + chains × per-chain time, fitted to its 1- and 64-chain medians. At n = 2,048, such a fit predicted a 256-chain run within 1.4% (`cpu_setup.csv` has every fit).

**Reference answers.** Exact search while C(n, k) fits the mode's budget (quick: 10¹⁰ teams; full: 4·10¹¹, which covers k = 3 at every size and k = 5 up to n = 512). Otherwise the best of two long GPU runs, labeled **best known**, never optimal. If a time-to-answer run beats a best-known answer, it becomes the reference. If one ever beats an exact answer, the stage fails.

**Time to answer** (`evaluation.tex`): `t_run · ⌈ln 0.01 / ln(1 − p_succ)⌉`, computed by `benchmark_analysis.time_to_answer()` with `t_run` = the median **solver call** over the seeds (20; quick: 10) and `p_succ` = the share of seeds that reach the reference. Every platform gets the same max(20, 102,400 / n) sweeps and temperatures, and its own best chain count (CPU: 1–256; GPU: 64–16,384). Chain counts run from small to large. A time to answer is at least one run, so once both warm-ups of a setting take longer than the platform's best time to answer, that setting and all larger ones are skipped. `tta_kernel_only.csv` repeats the table with GPU kernel time.

**Peak memory** is reported several ways, each case in a fresh process:

- **Solver host:** the most heap the solver held. For C and AVX2, `src/sa_mem_hooks.h` is force-included into `sa_scalar.c` and `sa_avx2.c`, which routes their `malloc`/`_aligned_malloc`/`posix_memalign`/`free` through `src/sa_mem.c` (no code for it in those sources). The tests check the counts byte for byte. For CUDA and exact search it is their host arrays. The caller's `w` and `P` are not counted.
- **GPU asked:** the most GPU memory requested at once (`cudaMalloc`). **GPU driver:** how far the driver's free memory fell, which includes what CUDA reserves for itself.
- **Shared/block:** v2's on-chip memory per block.
- **Process growth:** how much the operating system's peak working set grew during the solve (on Linux `VmHWM`; `getrusage`'s `ru_maxrss` would start a fresh worker at its parent's peak). The worker loads `w` and `P` from files so its earlier peak stays low. For the GPU this includes starting the CUDA runtime.

**Quantum solver** (`qaoa`, see [`qaoa-cudaq.md`](qaoa-cudaq.md)): CUDA-Q simulates the circuits on the GPU; no quantum hardware is used. It is not an annealer (no chains or temperatures), so it has its own stage and settings:

- **Single circuits** (one qubit per drug): the large family's generator at n = 12 and 16 (full: also 20) with k = 3 and 5, scored against the exact optimum, with both the `standard` and `xy` circuits.
- **Window mode** on every large problem: the default decomposition, 10 drugs per circuit (12 for k ≥ 7), starting from the greedy team. It is scored against the same reference as the annealers, and the time-to-answer table gets a "QAOA windows" column. The report also gives the greedy start's energy and how many seeds beat it: where the greedy team already equals the reference, a success says nothing about the circuits. The stronger search (XY windows with kicks and restarts) took 67–128 s per solve on this PC, too slow to run here; `summary_study.py --extended` runs it.
- **Timing:** 2 warm-up runs (seed 1), then one run per seed (quick: 5 for single circuits and 3 for windows; full: 10 and 5). The solve time is the whole C++ solve (angle tuning and sampling). The timing thread is not pinned in this stage, because CUDA-Q tunes the angles on the CPU. Time to answer uses the same formula as stage 9.
- **Memory:** the state vector's size (computed: 8 bytes × 2^qubits) and how much CUDA-Q's worker process grew during the solve, in a fresh process per case.

**GPU bandwidth and occupancy** come from Nsight Compute, which needs access to the GPU performance counters (see [`sa-cuda.md`](sa-cuda.md#profiling)). The GPU counters stage includes the newest reports in the build folder's `profiles/ncu` (`build-linux/` in WSL, `build\` on Windows) and shows when they were measured.

## Results (full run, 2026-11-30)

Intel Core Ultra 7 265KF (one thread, "High performance" power plan) and NVIDIA GeForce RTX 5070 Ti, with the PC in normal use. The code was commit `bf50c16` plus the changes that added this pipeline. All 11 stages passed in 27 minutes.

- **Agreement:** all four annealers made identical decisions on all 15 large problems, and `exact_cuda` matched `exact_cpu` on the three the CPU could check. On the real data (n = 3), every solver found the exact answer and the judge agreed.
- **References:** 8 exact (k = 3 at every size, k = 5 up to n = 512) and 7 best known.
- **Exact search:** at k = 3, `exact_cuda` was 55× `exact_cpu` at n = 2,048 (85 ms against 4.66 s). At n = 128, k = 5 it was 58×. C(256, 5) = 8.8·10⁹ teams took 0.93 s.
- **Throughput at equal chain counts** (best GPU chain count): CUDA v2 was **29–62× AVX2** and 52–125× the C version. v1 was 5.7–35× AVX2. AVX2 was 1.4–2.1× the C version at 64 chains. k barely changes speed.
- **Time to answer:**
  - CUDA v2 reached the reference first on 9 of 15 problems, including every one at n = 1,024 and 2,048, where it was **3.2–52× sooner than AVX2**.
  - AVX2 was first on the six smaller, easier ones (n = 128, n = 256 with k ≤ 5, n = 512 with k = 3). There at most 16 CPU chains suffice, and the GPU's cost per call (several milliseconds even for one chain) outweighs its speed.
  - v2 beat v1 on all 15 (9–20×). v1 beat AVX2 only on the three hardest (1,024 with k = 8; 2,048 with k = 5 and 8).
- **Peak memory:** C and AVX2 hold about 4n² bytes (16 MiB at n = 2,048), however many chains. The GPU's grows with the chains: at n = 2,048 it asks for 16 MiB at 1 chain and 80 MiB at 4,096, the same for v1 and v2. v2 adds up to 48 KiB of shared memory per block. For the GPU platforms the process grows by about 115–135 MiB, mostly the CUDA runtime starting.
- **Reproducibility:** a first full run, before the GPU wake-up step, used the same code otherwise. All 150 GPU annealing settings and 59 of 60 CPU ones were within 10% of the second run. Time to answer had the same successes on all 60 entries and the same best chain count on 59, with times 0.97–1.11× apart. References, temperatures and memory were identical. The only timings more than 15% apart were three GPU exact searches in the first run, slowed by the idle GPU's clocks (5.95 ms against 1.67 ms at n = 512).

**Quantum solver, full settings** (2026-11-30, WSL, RTX 5070 Ti; the quantum stage alone, after the temperature and reference stages; it took 13.5 minutes):

- **Single circuits** (n = 12, 16, 20; k = 3, 5; 10 seeds): XY reached the exact optimum in 59 of 60 runs, standard in 28 of 60 (0 of 20 at k = 3 with n = 16 and 20). Solves took about 1–8 s.
- **Window mode** (all 15 large problems, 5 seeds): 5 of 75 runs reached the reference, all at n = 128, k = 5, where the greedy start is already optimal. The circuits improved on the greedy start on 5 of the 15 problems, all with n ≤ 512, and never enough to reach the reference. Solves took about 2–4 s.
- **Memory:** the state vector is at most 8 MiB (20 qubits); CUDA-Q's process grew by 200–320 MiB.

## Differences from the proposal

- Deterministic mode is float, in the same operation order on every platform, not the proposal's integer mode. The agreement stage shows identical decisions.
- With MSVC, the C "scalar" baseline is partly auto-vectorized, and MSVC cannot turn that off. A GCC build disables it (`CMakeLists.txt`).
- Time to answer runs every chain for all its sweeps. It does not stop at the first hit, so it needs no first-hit times from the solvers.
