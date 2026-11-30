# `src/sa_cuda.cu`: simulated annealing on the GPU (platforms `cuda`, `cuda_warp`)

The same swap-move SA as `src/sa_scalar.c`, run as thousands of independent chains at once. Two kernels, both in `module_4_cuda` next to `exact_cuda`:

| platform | kernel | mapping | where `g` lives |
|---|---|---|---|
| `cuda` (v1) | `sa_v1_kernel` | one thread runs one chain, 128 chains per block | global memory, chain-interleaved: `g[v * R + t]` |
| `cuda_warp` (v2) | `sa_v2_kernel` | one warp (32 lanes) runs one chain, 4 chains per 128-thread block | shared memory when 4·n floats fit (n ≤ 6,144 on the RTX 3050 Ti with the opt-in limit), else global |

C API: `include/sa_cuda.h` (`sa_cuda_solve(problem, settings, result, trace, version)`, same contract as `sa_scalar_solve()`), plus `sa_cuda_last_timing()` for the CUDA-event times and launch details.

## Same decisions as the scalar backend (T7)

Every step is the scalar code, operation for operation:

- the same Philox4x32-10 stream, keyed by (seed, stream, chain, step), so chain *c* on the GPU draws exactly what chain *c* draws on the CPU;
- the same multiply-shift `random_below()`, the same float expressions `(g_j − g_i) − λP_ij`, `T · L[r >> 20]` and `g + (λP_j − λP_i)`;
- the temperature and accept (`−ln u`) tables are built on the host with the same libm calls and copied over;
- the same rebuild of `g` and `E` every 1,000 accepted swaps;
- `--fmad=false`, so nvcc never fuses a multiply and an add (which would round differently).

The winner is picked on the host as in `run_all_chains()`: each chain's best team re-scored in double from the original inputs, lowest chain id on ties.

`tests/sa_cuda_test.cpp` (ctest) compares both versions against `sa_scalar_solve()` on ten configurations: every accept/reject decision of every chain (up to 4,000 steps each), the best team, the energy (exactly equal) and the proposal/accept counters. They include hot runs (almost every swap accepted, so many `g` rebuilds), cold runs, n not a multiple of 32, and n = 2,500, where v2's `g` no longer fits in shared memory. `tests/test_cuda_sa.py` repeats the trace check through the Python boundary and checks the real 21-drug instance against brute force.

## v2 in detail

All 32 lanes compute the same Philox draw, the same proposal and the same decision, so control flow is uniform: no divergence and no shuffles. (Having lane 0 draw and broadcast would cost the same, since the other lanes wait on that work anyway.) On an accepted swap:

```
__syncwarp();                          // every lane has read g[i], g[j], order[a], order[b]
for (v = lane; v < n; v += 32)         // coalesced: 32 consecutive floats per row per pass
    g[v] += row_j[v] - row_i[v];
if (lane == 0) { order[a] = j; order[b] = i; }
__syncwarp();                          // g and order final before the next proposal reads them
```

The O(n·k) rebuild of `g` is split the same way. Each lane runs the scalar loop over the team for its own entries, so every entry is bit-identical.

## Why v1 is slow

In v1 each thread's accepted swap streams *its own* two rows of λP. A warp's 32 threads read 32 unrelated rows: no coalescing, and at large n the rows no longer fit in L2. The chain-interleaved layout makes the `g` accesses coalesced, but the λP row reads dominate. v1 also leaves the GPU idle until there are thousands of chains. v2 fixes the access pattern by giving each chain 32 lanes. The cost is that 31 lanes do redundant work on every *rejected* step, which in the cold part of the anneal is nearly every step.

## Measured

See [`data/cuda_sa_report.md`](../../data/cuda_sa_report.md) (from `python/bench_cuda_sa.py`) for the full tables: throughput against chains R, time to answer (TTS99), and energy. Figures: `docs/figures/60_cuda_sa_throughput.*` and `61_cuda_sa_energy.*`.

## Energy (nvidia-smi)

`python/gpu_energy.py` samples `power.draw.instant` with `nvidia-smi -lms 20` in a background process while a configuration runs back to back for at least 2 s. It integrates power over that window (trapezoid rule) and divides by the number of runs. It also samples the idle power first and reports *total* and *dynamic* (= (P_mean − P_idle) · t) energy. For throughput rows, the run is lengthened until the kernel takes at least 0.25 s, so the window measures kernel work rather than launch gaps. `en_kernel_share` records how much of each call was kernel time. CPU energy comes from RAPL (`/sys/class/powercap/intel-rapl:0/energy_uj`) when readable; it is root-only by default (`sudo chmod o+r` on that file for the session).

GeForce cards report power, not an energy counter, and the sensor is averaged over tens of milliseconds. Per-run figures for sub-millisecond runs are therefore dominated by host and launch overhead. They are reported as end-to-end energy per call, not kernel energy.

## Profiling (Nsight)

`scripts/profile_nsight.sh` runs the standalone driver `build/sa_cuda_bench` (no Python in the profile) under:

- **Nsight Systems**: timeline and `nsys stats` summaries (kernel time, copy time, API time) for v1 and v2;
- **Nsight Compute**: per kernel, the SpeedOfLight, MemoryWorkloadAnalysis, Occupancy, LaunchStats, WarpStateStats, SchedulerStats and ComputeWorkloadAnalysis sections. `python/nsight_summary.py` condenses them into `docs/profiling/nsight_summary.md`: duration, SM and memory throughput, achieved occupancy, L1/L2 hit rates, DRAM bandwidth, registers, and the top three warp stall reasons.

The kernels are built with `-lineinfo`, so the Nsight Compute GUI maps stalls to source lines. Nsight Compute needs access to GPU performance counters: run the script with sudo, or set `NVreg_RestrictProfilingToAdminUsers=0` (see the script header).

## Not done

- An integer deterministic mode. Like the scalar and AVX2 backends this one is float. Identical decisions come from identical float operations, not from integers.
- Energy traces (`record_process`), which are refused; use `scalar`, which makes the same decisions.
- A hybrid that switches v1 to v2 by n and R.
