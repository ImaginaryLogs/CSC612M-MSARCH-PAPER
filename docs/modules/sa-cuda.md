# CUDA simulated annealing: v1 (`cuda`) and v2 (`cuda_v2`)

The swap-move simulated annealing of `src/sa_scalar.c` on the GPU, in the proposal's two forms:

- **v1, platform `cuda`:** one GPU thread per chain.
- **v2, platform `cuda_v2`:** one warp (32 threads) per chain.

For the same seed, both make **exactly the same accept/reject decisions** as the `scalar` and `avx2` backends, and as each other. They return the same best team, energy and counters (paper test T7).

| File | What it is |
|---|---|
| `src/sa_cuda_common.cuh` | Shared by both: Philox, the float model, argument checks, launch splitting, choosing the winning chain |
| `src/sa_cuda.cu` | v1 kernels |
| `src/sa_cuda_v2.cu` | v2 kernels |
| `include/sa_cuda.hpp` | `sa_cuda_solve()`, `sa_cuda_v2_solve()` (same contract as `sa_scalar_solve()`), launch options, GPU stats, `sa_cuda_v2_max_n()` |
| `src/module_4_cuda.cpp` | pybind11 module serving `exact_cuda`, `cuda` and `cuda_v2` (the annealers go through `src/sa_binding.hpp`) |
| `tests/sa_cuda_test.cpp` | Standalone test (`ctest`): every GPU kernel against `scalar` and `avx2`, and v2 against v1 |
| `tests/test_cuda_sa.py` | The same through Python, plus errors, timings and the pipeline |
| `bench/sa_cuda_bench.cpp` | v1 against v2 and the CPU annealers over a range of chain counts |

## What "deterministic mode" means here

The proposal describes an **integer** deterministic mode. It is **not built**: `scalar` and `avx2` are float, and they agree because they do the same float operations in the same order. Both CUDA versions match them the same way:

- The same Philox4x32-10 counters (seed; stream, chain, step), so every step draws the same words.
- `w`, `lambda*P`, the `-ln u` table and the temperatures are computed **on the host** exactly as `sa_scalar.c` computes them, then copied over.
- Each float add, subtract and multiply is the scalar one, in the same order. GPU single-precision add, subtract and multiply are IEEE-754 correctly rounded; `--ftz=false` keeps denormals.
- The winning chain is chosen on the host from exact double energies; the lower chain number wins ties.

How the work is run (launch splitting, chains per block, v2's two ways of choosing proposals) changes no decision.

`--fmad=false` (no fused multiply-add) is set as a safeguard. The SA kernels never multiply and then add in float, so a build with FMA on passes every test too (checked on v1). `exact_cuda` does multiply then add (in double), and a small test kernel confirmed that default flags change a float `a*b + c` result.

**Launch splitting (both versions).** Windows resets a display GPU whose kernel runs longer than about 2 s (TDR). A run is split into launches of about 0.1 s each, sized from the previous launch's time. Each chain's state is kept in GPU memory between launches.

## v1: one thread per chain

- **Setup kernel:** each thread builds its chain's random starting team (partial Fisher-Yates), `g`, `E` and best team.
- **Annealing kernel:** each thread runs its own chain: propose, accept test, commit, refresh every 1000 accepts. Chains never communicate, so there is no synchronization.

### Memory layout and the update loop

Per-chain arrays are interleaved across chains (`order[v * R + t]`, with R chains). `g` is interleaved in **groups of 4 drugs**: group x of chain t is the `float4` number `x * R + t`. The 32 threads of a warp working on the same group therefore touch one contiguous block. Rows of `lambda*P` are zero-padded to a multiple of 4. The g update loads 8 `float4` groups (32 drugs) per iteration from each row through the read-only cache (`__ldg`). The launch uses 32 threads (one warp) per block, so even a few hundred chains spread over many SMs.

These choices were measured (RTX 5070 Ti, quick-mode runs, k = 5, T 2 → 0.02, Msteps/s):

| Version (each row adds to or replaces the one above) | n = 256, 4,096 chains | n = 256, 16,384 chains |
|---|---:|---:|
| First version: one scalar load at a time, `g` interleaved per drug, 256 threads/block, "propose until accepted, then update together" loop | 99 | |
| One shared step loop instead (simpler, and faster) | 165 | |
| 32 threads per block | 205 | |
| Update unrolled ×8, scalar loads through `__ldg` | 411 | |
| `float4` loads, `g` in groups of 4, ×4 per iteration | 800 | 1,869 |
| **`float4` loads, `g` in groups of 4, ×8 per iteration (used)** | **995** | **1,872** |
| *Alternative:* `g` contiguous per chain (no interleaving), ×4 | 478 | 720 |

At n = 2,048 with 4,096 chains: 10 Msteps/s for the first version, 28 with contiguous `g`, 65 with ×4 and **90** with ×8.

The main bottleneck was **load latency**. With one load at a time, each loop iteration waited for its loads before it could issue the next ones. Interleaving in 4-drug groups, which is the proposal's layout made coarser, beats contiguous storage by up to 2.6×. The "propose until accepted" loop meant to reduce warp divergence was slower every time.

## v2: one warp per chain

The proposal's `sa_v2`: 32 threads share one chain, 4 chains per 128-thread block, and `g` and the team in shared memory. Lane 0 draws the random numbers and decides, the decision goes to the other lanes with `__shfl_sync`, and on accept all 32 lanes update `g` together. The chains never communicate, so only `__syncwarp` is needed.

**How it is built**

- **Shared memory:** each chain's `g` (floats) and team order (16-bit drug numbers), about 6 bytes per drug. At n = 2,048 that is 12 KB per chain, so 4 chains fill the default 48 KB per block exactly. For larger n the kernel opts into up to 99 KB per block (this GPU) and puts fewer chains in a block. One chain per block fits **n ≤ 16,896**. A larger n raises `ValueError` and points to `cuda`.
- **Warp-wide update:** lane l takes the 4-drug groups l, l + 32, … of rows `lambda*P[j]` and `lambda*P[i]`. Each iteration, the warp's loads cover contiguous 512-byte blocks (coalesced), and each lane has 8 groups in flight.
- **Also shared by the warp:** the starting `g` and its rebuild every 1000 accepts, saving the best team, and saving and loading the chain between launches. The initial shuffle is sequential and runs on lane 0.

**Choosing the proposal: two ways (`SaCudaOptions::v2_speculate`)**

- **Lane 0 decides** (the proposal's description). While lane 0 judges a proposal, the other 31 lanes wait, and rejected steps cost almost as much as accepted ones.
- **Speculative (default).** Lane l judges proposal step s + l against the current state, all 32 at once. `__ballot_sync` finds the first accepted lane m. Lanes 0…m−1 would also have been rejected one at a time, because nothing changed in between. Their steps are done; lane m is committed, and the later steps are judged again. This is exact because Philox depends only on (seed, chain, step), never on the state. A pass never crosses a sweep boundary, so all of it uses one temperature. It is the GPU form of the AVX2 kernel's 8-wide speculative pass.

**Measured choices** (RTX 5070 Ti, k = 5, T 2 → 0.02, end-to-end Msteps/s):

| Choice | Used | Measured against |
|---|---|---|
| Choosing the proposal | speculative | Lane 0 decides: speculative was faster at every size and chain count measured, 1.9–2.5× at n = 64, 1.2–1.3× at n = 2,048 and 1.02–1.07× at n = 8,192, where the update dominates |
| Update granularity | a 4-drug `float4` per lane | The proposal's literal "lane l updates drugs l, l+32, …", one float each: 318 vs 460 Msteps/s at n = 2,048 and 4,096 chains (tuning runs, ×4 unrolled) |
| Update unroll | ×8 | ×1, ×2, ×4: at n = 2,048 and 4,096 chains, ×8 gave 541–555, ×1 515–522 and ×4 460–471 (two rounds of 5 runs each). At n = 256 the differences were within run-to-run noise |
| Chains per block | 4 (the proposal's) | No setting wins everywhere. At n = 256, 1 chain per block was 40–55% faster at 4,096–16,384 chains. At n = 2,048, 4 per block was 25–30% faster than 1 at 512 chains. At n = 64, 128, 384, 512, 768 and 1,024 the two were within about 10%. The cause has not been profiled; `sa_cuda_bench --per-block` repeats the comparison |

## Building on Windows

This machine has CUDA 13.2 and Visual Studio 2026 (MSVC 19.52).

- CUDA's front end (`cudafe++`) crashes on VS 2026's headers unless given `-allow-unsupported-compiler -D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH`. CMake adds these through `CUDAFLAGS` for MSVC 19.50 and later.
- CMake's Visual Studio generator finds CUDA only if CUDA's VS integration is installed (it is not here). Use a Ninja generator from a VS developer prompt. `run.bat` does this automatically when `nvcc` is present ("Ninja Multi-Config", so outputs still land in `build\Release\`).

```bat
run.bat --skip-cudaq               & rem option 5 rebuilds; option 3 also runs sa_cuda_bench
build\Release\sa_cuda_test.exe
build\Release\sa_cuda_bench.exe    & rem --quick, --n, --chains, --lane0, --per-block, --csv
.venv\Scripts\python.exe python\main.py --synthetic 2048 --platforms avx2 cuda cuda_v2 --k 5 --chains 4096 --sweeps 20 --t0 2.0 --t1 0.02
```

(`--skip-cudaq` is only needed because `run.bat` also checks WSL for CUDA-Q, which the `qaoa` platform uses.) The Linux build path is unchanged; the SA kernels have only been run on Windows.

## Testing

`sa_cuda_test` runs every check on three kernels: v1, v2, and v2 with lane 0 deciding. Each is compared with `scalar` and `avx2`, and both v2 kernels also directly with v1.

- **GPU Philox:** the published Random123 known answers, plus 5,000 random counters against the scalar Philox.
- **T7:** 63 configurations (21 sizes from n = 2 to 600 × standard, hot and cold temperatures) give identical traces, teams, energies and counters.
- **T7 as the proposal states it:** the first 1,000,000 decisions of chains 0–63 are identical on every kernel (15,122,230 accepts in 64,000,000 proposals).
- **Boundaries:** chain counts 1–700 around v1's and v2's block sizes, and 22 sizes from n = 5 to 2,048 around the groups, warp and unrolled blocks of v2's update.
- **v2 chains per block** (1, 2, 3, 4, 5, 8, 32) and **launch splitting** (caps from 1 to 10⁶ proposals) change nothing.
- **Long runs** with many refreshes stay identical, and zero-energy (sideways) moves are all accepted even at a denormal temperature.
- **Edge cases:** k = 0, k = n and n = 0 give the same results; every bad input gets the same status as `scalar`; v2 refuses an n above its limit.
- **By hand** (too large for `ctest`, the matrix is 1.1 GB): at n = 16,896, v2's largest size (one chain per block, all 99 KB), v2 matched `scalar` decision for decision.
- **Deliberate bugs:** 11 planted in v1's first version and 13 in v2 were all caught, and the unchanged kernels pass. The v2 bugs were: the wrong accepted lane, a pass crossing a sweep, the wrong broadcast lane, skipped steps not counted, a wrong step on lane 0, a wrong row in the unrolled update, a short update tail, a short best-team copy, unsaved `g`, an unsaved team order, an unsaved refresh counter, a refresh that skips the energy, and a short starting shuffle. The wrong-row bug runs only above n = 896; only the n = 1,023 boundary size caught it.

## Results

Intel Core Ultra 7 265KF and NVIDIA GeForce RTX 5070 Ti (driver 610.88), Windows 11, MSVC 19.52 + CUDA 13.2. Random instances, k = 5, T 2 → 0.02, λ = 1. Each chain gets 25,600 proposals up to n = 1,024, then 20 sweeps (40,960 at n = 2,048; 81,920 at 4,096; 163,840 at 8,192). Best of 3, except n = 4,096 and 8,192 (marked \*: one run, up to 4,096 chains). Rates are **end to end**: the whole solve call, including host setup and copies. CPU numbers are one thread pinned to a P-core; in this MSVC build the "scalar" C code is partly auto-vectorized. At 64 chains every GPU kernel returned the same answer as AVX2 at every n.

**Best throughput** (million proposals per second; chain count in brackets)

| n | AVX2, 1 thread | v1, best | v2, best | v2 vs AVX2 | v1 vs AVX2 |
|---:|---:|---:|---:|---:|---:|
| 64 | 129 | 8,033 (16,384) | 8,393 (65,536) | 65× | 62× |
| 256 | 102 | 1,990 (16,384) | 3,386 (65,536) | 33× | 19× |
| 1,024 | 20.5 | 301 (4,096) | 1,376 (65,536) | 67× | 15× |
| 2,048 | 7.0 | 96 (4,096) | **723** (65,536) | **103×** | 14× |
| 4,096\* | 3.0 | 28 (4,096) | 179 (4,096) | 60× | 9× |
| 8,192\* | 1.3 | 10.6 (4,096) | 35 (4,096) | 26× | 8× |

**v2 ÷ v1 throughput** (speculative, by number of chains)

| n | 1 | 64 | 512 | 4,096 | 16,384 | 65,536 |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 2.0 | 4.4 | 4.1 | 1.9 | 1.01 | 1.09 |
| 256 | 3.5 | 12 | 12 | 2.7 | 1.7 | 2.4 |
| 1,024 | 5.0 | 17 | 16 | 4.1 | 6.4 | 7.2 |
| 2,048 | 4.6 | 16 | 15 | 6.4 | 8.0 | 8.5 |
| 4,096\* | 3.9 | 16 | 14 | 6.4 | | |
| 8,192\* | 4.8 | 17 | 9.6 | 3.3 | | |

**v2 ÷ v1 with lane 0 deciding** (the proposal's design)

| n | 1 | 64 | 512 | 4,096 | 16,384 | 65,536 |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 1.02 | 2.3 | 2.1 | **0.82** | **0.40** | **0.43** |
| 256 | 1.9 | 6.2 | 6.0 | 2.1 | 1.4 | 2.1 |
| 1,024 | 3.6 | 12 | 12 | 3.6 | 5.7 | 6.5 |
| 2,048 | 3.7 | 13 | 12 | 5.1 | 6.4 | 6.7 |
| 4,096\* | 3.6 | 15 | 13 | 5.4 | | |
| 8,192\* | 4.7 | 17 | 9.2 | 3.1 | | |

**Where v1 and v2 cross over.** The proposal expected the faster version to depend on n, and asked for the crossover.
- **Lane 0 deciding** (the proposal's design): there is one. At n = 64 with 4,096 or more chains, v1 wins (v2 reaches only 0.40–0.82× of v1). From n = 256 up, v2 wins at every chain count measured.
- **Speculative:** the crossover disappears. v2 was at least as fast as v1 at every point measured, and tied with it at n = 64 with 16,384 or more chains.

At small n the update is tiny, and v1 runs 32 chains per warp where v2 runs one. Speculation puts v2's idle lanes to work, which is why it matches v1 there.

**Latency** (one chain, end to end, ms)

| n | AVX2 | v1 | v2 | v2, lane 0 |
|---:|---:|---:|---:|---:|
| 64 | 0.20 | 8.3 | 4.0 | 8.1 |
| 256 | 0.34 | 19.7 | 5.7 | 10.6 |
| 1,024 | 6.1 | 78 | 17 | 23 |
| 2,048 | 33 | 257 | 55 | 67 |
| 4,096\* | 138 | 1,556 | 397 | 422 |
| 8,192\* | 537 | 8,518 | 1,803 | 1,847 |

v2 cuts v1's single-chain time 2–5×, since 32 lanes share each update. The CPU is still faster for one chain: AVX2 beats v2 by 1.7× (n = 2,048) to 20× (n = 64). The GPU wins on throughput once hundreds of chains run at once.

**How throughput scales.** v1 falls off once each chain's `g` and `order` (8 bytes per drug per chain, in global memory) grow well past the 48 MB L2 cache: past 16,384 chains at n = 256, and past 4,096 at n = 1,024. v2 keeps each running chain in shared memory, and its throughput kept rising or held level up to 65,536 chains. That fits an L2-capacity explanation for v1, but it has not been confirmed with Nsight.

## Limits and what is not done

- The CPU comparison is **single-threaded**. No multi-core CPU backend exists, so these ratios do not say how the GPU compares with all 20 CPU threads.
- `benchmark_analysis.speedup_table()` compares `t_kernel`. For the GPU platforms that is the GPU kernels only; host setup, allocation and copies are not in it (the whole call is `extra["t_solve_wall"]`). The CPU `t_kernel` includes their setup. With few chains or short runs, compare `t_solve_wall`.
- v2 runs only up to n = 16,896 on this GPU (one chain's state per block's shared memory). v1 has no such limit.
- **Nsight profiling** and the **integer** deterministic mode are not done. The explanations above for L2 capacity and the chains-per-block outliers are therefore untested.
- In v1, a warp waits while any of its lanes runs the O(n) update (SIMT divergence), because each lane is a different chain. In v2 all 32 lanes work on the same chain.
