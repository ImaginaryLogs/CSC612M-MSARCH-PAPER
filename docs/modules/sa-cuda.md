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
| `bench/sa_cuda_bench.cpp` | v1 against v2 and the CPU annealers over a range of chain counts; `--single` and `--decisions` for profiling |
| `scripts/profile_cuda.sh` (Linux, WSL), `scripts/profile_cuda.ps1` (Windows) | Run Nsight Systems or Nsight Compute over the sizes in [Profiling](#profiling) |
| `python/nsight_summary.py` | Tables the Linux script's Nsight Compute reports, with the top warp stall reasons |
| `python/bench_cuda_sa.py`, `python/gpu_energy.py` | Throughput, time-to-answer and [GPU energy](#gpu-energy-and-an-earlier-study) study |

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
- **The rebuild of `g`** (at setup and every 1000 accepts) reads whole rows, `lambda*P[order[m]]`, where `sa_scalar.c` reads columns. The values are the same because the matrix is exactly symmetric. Profiling led to this change ([Profiling](#profiling)).

### Memory layout and the update loop

Per-chain arrays are interleaved across chains (`order[v * R + t]`, with R chains). `g` is interleaved in **groups of 4 drugs**: group x of chain t is the `float4` number `x * R + t`. The 32 threads of a warp working on the same group therefore touch one contiguous block. Rows of `lambda*P` are zero-padded to a multiple of 4. The g update loads 8 `float4` groups (32 drugs) per iteration from each row through the read-only cache (`__ldg`). The launch uses 32 threads (one warp) per block, so even a few hundred chains spread over many SMs.

These choices were measured (RTX 5070 Ti, quick-mode runs, k = 5, T 2 → 0.02, Msteps/s), before the rebuild change above:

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

- **Shared memory:** each chain's `g` (floats) and team order (16-bit drug numbers), about 6 bytes per drug. At n = 2,048 that is 12 KB per chain, so 4 chains fill the default 48 KB per block exactly. For larger n the kernel opts into up to 99 KB per block (this GPU) and puts fewer chains in a block. One chain per block fits **n ≤ 16,896**.
- **Above that, `g` stays in global memory** and only the team stays in shared memory, which works up to **n = 50,688** on this GPU. A larger n raises `ValueError` and points to `cuda`. The annealing kernel is compiled once for each case. `extra["g_in_shared"]` says which one ran. Its speed above 16,896 has not been measured.
- **Warp-wide update:** lane l takes the 4-drug groups l, l + 32, … of rows `lambda*P[j]` and `lambda*P[i]`. Each iteration, the warp's loads cover contiguous 512-byte blocks (coalesced), and each lane has 8 groups in flight.
- **Also shared by the warp:** the starting `g` and its rebuild every 1000 accepts, saving the best team, and saving and loading the chain between launches. The initial shuffle is sequential and runs on lane 0.

**Choosing the proposal: two ways (`SaCudaOptions::v2_speculate`)**

- **Lane 0 decides** (the proposal's description). While lane 0 judges a proposal, the other 31 lanes wait, and rejected steps cost almost as much as accepted ones.
- **Speculative (default).** Lane l judges proposal step s + l against the current state, all 32 at once. `__ballot_sync` finds the first accepted lane m. Lanes 0…m−1 would also have been rejected one at a time, because nothing changed in between. Their steps are done; lane m is committed, and the later steps are judged again. This is exact because Philox depends only on (seed, chain, step), never on the state. A pass never crosses a sweep boundary, so all of it uses one temperature. It is the GPU form of the AVX2 kernel's 8-wide speculative pass.

**Measured choices** (RTX 5070 Ti, k = 5, T 2 → 0.02, end-to-end Msteps/s):

| Choice | Used | Measured against |
|---|---|---|
| Choosing the proposal | speculative | Lane 0 decides: speculative was faster at every size and chain count measured, 1.9–2.5× at n = 64, 1.1–1.3× at n = 2,048 and 1.02–1.07× at n = 8,192, where the update dominates |
| Update granularity | a 4-drug `float4` per lane | The proposal's literal "lane l updates drugs l, l+32, …", one float each: 318 vs 460 Msteps/s at n = 2,048 and 4,096 chains (tuning runs, ×4 unrolled) |
| Update unroll | ×8 | ×1, ×2, ×4: at n = 2,048 and 4,096 chains, ×8 gave 541–555, ×1 515–522 and ×4 460–471 (two rounds of 5 runs each). At n = 256 the differences were within run-to-run noise |
| Chains per block | 4 (the proposal's) | No setting wins everywhere. At n = 256, 1 chain per block was 40–55% faster at 4,096–16,384 chains. At n = 2,048, 4 per block was 25–30% faster than 1 at 512 chains. At n = 64, 128, 384, 512, 768 and 1,024 the two were within about 10%. The cause has not been profiled; `sa_cuda_bench --per-block` repeats the comparison |

## Building in WSL (Linux)

`./run.sh --build` (which runs `scripts/build_native.sh`) configures CMake with Ninja into `build-linux/`. For the CUDA compiler it takes the first `nvcc` that can compile for this GPU itself (`CUDACXX` first, then every installed one, newest first). With only an older `nvcc`, it builds PTX for `compute_80` at most, which the driver compiles for the GPU when it runs. On Ubuntu 26.04, CUDA 13.1 comes from the Ubuntu archive (`cuda-compiler-13-1`, `cuda-cudart-dev-13-1`). WSL uses the Windows NVIDIA driver: don't install a Linux GPU driver inside it.

```sh
./run.sh --build
build-linux/Release/sa_cuda_test
build-linux/Release/sa_cuda_bench      # --quick, --n, --chains, --lane0, --per-block, --csv
./run.sh --synthetic 2048 --platforms avx2 cuda cuda_v2 --k 5 --chains 4096 --sweeps 20 --t0 2.0 --t1 0.02
```

Tested in WSL on 2026-11-30 (Ubuntu 26.04, RTX 5070 Ti, driver 610.88; GCC 15.2, CMake 4.2.3, NASM 3.01, CUDA 13.1.1):

- `./run.sh --pipeline quick` passed every stage except the GPU counters, which it skips when there are no Nsight reports. ctest passed 4 of 4. pytest had 143 passes and 9 skips without CUDA-Q, and 172 passes and 7 skips with it.
- On all six large problems, `scalar`, `avx2`, `cuda` and `cuda_v2` agreed.
- The older-compiler path (Ubuntu's CUDA 12.4, PTX for `compute_80`) built `sa_cuda_test`, which passed.
- For `qaoa` in WSL, see [`../setup/cuda-q.md`](../setup/cuda-q.md).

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

(`--skip-cudaq` is only needed because `run.bat` also checks WSL for CUDA-Q, which the `qaoa` platform uses.)

## Testing

`sa_cuda_test` runs every check on three kernels: v1, v2, and v2 with lane 0 deciding. Each is compared with `scalar` and `avx2`, and both v2 kernels also directly with v1.

- **GPU Philox:** the published Random123 known answers, plus 5,000 random counters against the scalar Philox.
- **T7:** 63 configurations (21 sizes from n = 2 to 600 × standard, hot and cold temperatures) give identical traces, teams, energies and counters.
- **T7 as the proposal states it:** the first 1,000,000 decisions of chains 0–63 are identical on every kernel (15,122,230 accepts in 64,000,000 proposals).
- **Boundaries:** chain counts 1–700 around v1's and v2's block sizes, and 22 sizes from n = 5 to 2,048 around the groups, warp and unrolled blocks of v2's update.
- **v2 chains per block** (1, 2, 3, 4, 5, 8, 32) and **launch splitting** (caps from 1 to 10⁶ proposals) change nothing.
- **Long runs** with many refreshes stay identical, and zero-energy (sideways) moves are all accepted even at a denormal temperature.
- **Edge cases:** k = 0, k = n and n = 0 give the same results; every bad input gets the same status as `scalar`; v2 refuses an n above its limit.
- **v2 with `g` in global memory**, forced at sizes where it would fit in shared memory (`SaCudaOptions::v2_g_in_global`): 28 runs match `scalar` (7 problems up to n = 2,500, including long hot ones, × both v2 kernels × two launch sizes).
- **By hand** (too large for `ctest`, each matrix is over 1 GB): at n = 16,896, the largest n with `g` in shared memory (one chain per block, all 99 KB), v2 matched `scalar` decision for decision. At n = 17,000, where `g` has to stay in global memory, it matched all 34,000 decisions of 2 chains over one sweep.
- **Deliberate bugs:** 11 planted in v1's first version and 13 in v2 were all caught, and the unchanged kernels pass. The v2 bugs were: the wrong accepted lane, a pass crossing a sweep, the wrong broadcast lane, skipped steps not counted, a wrong step on lane 0, a wrong row in the unrolled update, a short update tail, a short best-team copy, unsaved `g`, an unsaved team order, an unsaved refresh counter, a refresh that skips the energy, and a short starting shuffle. The wrong-row bug runs only above n = 896; only the n = 1,023 boundary size caught it.

## Results

Intel Core Ultra 7 265KF and NVIDIA GeForce RTX 5070 Ti (driver 610.88), Windows 11, MSVC 19.52 + CUDA 13.2. Random instances, k = 5, T 2 → 0.02, λ = 1. Each chain gets 25,600 proposals up to n = 1,024, then 20 sweeps (40,960 at n = 2,048; 81,920 at 4,096; 163,840 at 8,192). Best of 3, except n = 4,096 and 8,192 (marked \*: one run, up to 4,096 chains). Sizes from n = 2,048 up were run in two passes, and each entry keeps the better one. Rates are **end to end**: the whole solve call, including host setup and copies. CPU numbers are one thread pinned to a P-core, with many chains (see the correction below the first table); in this MSVC build the "scalar" C code is partly auto-vectorized. At 64 chains every GPU kernel returned the same answer as AVX2 at every n.

These tables are from v1 with the row-wise rebuild of `g` ([Profiling](#profiling)). The PC was in normal use, with other programs open. v2 and AVX2, whose code did not change, came out within 7% of an earlier run of the same tables in all but one case (AVX2 at n = 4,096, 9% lower), so read differences of a few percent as noise. [Profiling](#profiling) also found that more chains do not help the \* sizes.

**Best throughput** (million proposals per second; chain count in brackets)

| n | AVX2, 1 thread, many chains | v1, best | v2, best | v2 vs AVX2 | v1 vs AVX2 |
|---:|---:|---:|---:|---:|---:|
| 64 | 131 | 7,968 (16,384) | 8,213 (65,536) | 63× | 61× |
| 256 | 106 | 1,963 (16,384) | 3,288 (65,536) | 31× | 19× |
| 1,024 | 44.8 | 327 (4,096) | 1,332 (65,536) | 30× | 7.3× |
| 2,048 | 18.5 | 100 (4,096) | 707 (65,536) | 38× | 5.4× |
| 4,096\* | 6.3 | 30 (4,096) | 178 (4,096) | 28× | 4.8× |
| 8,192\* | 2.6 | 13.3 (4,096) | 35 (4,096) | 13× | 5.1× |

**Correction (2026-11-30).** Earlier versions of this table timed AVX2 with 8 chains, and their GPU-to-AVX2 ratios were too high from n = 1,024 up (for example 105× at n = 2,048, now 38×). Each CPU solve first builds `lambda*P` on one thread (about 30 ms at n = 2,048 and 0.5 s at 8,192), and with 8 chains that setup dominated, so AVX2 came out 2–2.8× too slow. The GPU figures, from thousands of chains, hardly feel it. The AVX2 column is now the rate with many chains: `sa_cuda_bench` times 8 and 64 chains and fits time = setup + chains × per-chain time. At n = 2,048 that fit predicted a 256-chain run within 1.4%. The [evaluation pipeline](evaluation.md) compares at equal chain counts.

**v2 ÷ v1 throughput** (speculative, by number of chains)

| n | 1 | 64 | 512 | 4,096 | 16,384 | 65,536 |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 2.0 | 4.4 | 4.1 | 1.9 | 0.99 | 1.07 |
| 256 | 3.5 | 11 | 11 | 2.4 | 1.6 | 2.4 |
| 1,024 | 4.8 | 15 | 14 | 3.5 | 6.4 | 7.1 |
| 2,048 | 5.1 | 13 | 13 | 6.0 | 8.0 | 8.5 |
| 4,096\* | 4.3 | 14 | 11 | 5.9 | | |
| 8,192\* | 4.7 | 13 | 7.2 | 2.6 | | |

**v2 ÷ v1 with lane 0 deciding** (the proposal's design)

| n | 1 | 64 | 512 | 4,096 | 16,384 | 65,536 |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 1.02 | 2.2 | 2.1 | **0.83** | **0.40** | **0.43** |
| 256 | 1.9 | 5.7 | 5.5 | 1.9 | 1.4 | 2.1 |
| 1,024 | 3.4 | 11 | 11 | 3.2 | 5.8 | 6.3 |
| 2,048 | 4.5 | 12 | 11 | 4.8 | 6.4 | 6.7 |
| 4,096\* | 3.9 | 13 | 11 | 4.9 | | |
| 8,192\* | 4.6 | 13 | 7.0 | 2.4 | | |

**Where v1 and v2 cross over.** The proposal expected the faster version to depend on n, and asked for the crossover.
- **Lane 0 deciding** (the proposal's design): there is one. At n = 64 with 4,096 or more chains, v1 wins (v2 reaches only 0.40–0.83× of v1). From n = 256 up, v2 wins at every chain count measured.
- **Speculative:** there is no real crossover. At n = 64 with 16,384 or more chains the two are tied (v2 ÷ v1 = 0.99 and 1.07). At every other point measured, v2 was at least 1.6× as fast.

At small n the update is tiny, and v1 runs 32 chains per warp where v2 runs one. Speculation puts v2's idle lanes to work, which is why it matches v1 there.

**Latency** (one chain, end to end, ms)

| n | AVX2 | v1 | v2 | v2, lane 0 |
|---:|---:|---:|---:|---:|
| 64 | 0.20 | 8.2 | 4.0 | 8.1 |
| 256 | 0.34 | 19.5 | 5.7 | 10.6 |
| 1,024 | 6.3 | 78 | 16 | 23 |
| 2,048 | 31 | 308 | 59 | 67 |
| 4,096\* | 137 | 2,148 | 449 | 466 |
| 8,192\* | 567 | 8,337 | 1,835 | 1,918 |

v2 cuts v1's single-chain time 2–5×, since 32 lanes share each update. The CPU is still faster for one chain: AVX2 beats v2 by 1.9× (n = 2,048) to 20× (n = 64). The GPU wins on throughput once hundreds of chains run at once.

**Single-chain GPU times on this PC are unstable.** They differ by about 2× between sessions: the same v1 took 248 ms in one and 539 ms in another at n = 2,048. In the slow runs checked, both GPU clocks were at full speed, so the cause is unknown. Treat the GPU columns from n = 1,024 up as rough, and compare single-chain times only when they were measured together.

**How throughput scales.** v1 falls off once each chain's `g` and `order` (8 bytes per drug per chain, in global memory) grow well past the 48 MB L2 cache: past 16,384 chains at n = 256, and past 4,096 at n = 1,024. v2 keeps each running chain in shared memory, and its throughput kept rising or held level up to 65,536 chains. That fits an L2-capacity explanation for v1, which a controlled timing and the [Nsight Compute counters](#nsight-compute-counters) in Profiling support.

## Profiling

Done on 2026-11-30 with the machine above (Nsight Systems 2025.6.3). It led to a faster rebuild of `g` in v1 ([below](#v1s-rebuild-of-g)); the v1 numbers here are measured with it, except where marked "before".

- **Nsight Systems** (timelines): done.
- **Nsight Compute** (hardware counters): done, in an Administrator PowerShell, with Nsight Compute 2026.1.0. Reading GPU performance counters needs administrator rights on this PC (`ERR_NVGPUCTRPERM`). The counters are in [their own subsection](#nsight-compute-counters). The other subsections use timings, kernel settings from the Nsight Systems trace, arithmetic from the code, and counts from the solver's own decisions.

```powershell
powershell -ExecutionPolicy Bypass -File scripts\profile_cuda.ps1 -Tool nsys   # any PowerShell
powershell -ExecutionPolicy Bypass -File scripts\profile_cuda.ps1 -Tool ncu    # Administrator PowerShell
build\Release\sa_cuda_bench.exe --decisions --n 2048 --chains 4096
```

In WSL or Linux, `scripts/profile_cuda.sh` makes the same runs and file names into `build-linux/profiles/`:

```sh
scripts/profile_cuda.sh nsys
scripts/profile_cuda.sh ncu                  # needs access to the GPU performance counters
scripts/profile_cuda.sh ncu --summary-only   # rebuild nsight_summary.md from saved reports
scripts/profile_cuda.sh nsys --n 1024 --chains 1024   # one size of your own
```

It needs Nsight versions that know the GPU (the ones in Ubuntu's `nvidia-cuda-toolkit` are older than the RTX 50 series). In WSL, Windows' NVIDIA Control Panel (Developer settings) has to allow all users to read the counters. Profiling does not work in WSL on this PC yet (tried 2026-11-30 on one small size). Ubuntu's Nsight Systems 2023.4 ran the benchmark but could not write a report, because its importer is missing. Nsight Compute 2024.1 stopped with no access to the GPU counters. Ubuntu 26.04 also offers newer ones (`cuda-nsight-systems-13-1` and `cuda-nsight-compute-13-1`, about 290 MB and 340 MB to download), which have not been tried.

(`-ExecutionPolicy Bypass` lets that one run use the script under Windows' default policy; it changes no saved setting.) Both need the `build\` that `run.bat` makes; the reports go to `build\profiles\`. The `ncu` run takes one launch early and one late in the run for v1 and v2 at n = 64, 256, 2,048 and 8,192 (lane 0 too at 64 and 256): 20 reports, in a few minutes.

The runs here use the benchmark's instance and schedule at 4,096 chains (16,384 at n = 64). Rates are **GPU kernel** time, taken from runs without the profiler, so they differ a little from the end-to-end tables above.

### Timeline

| What | Measured, over 15 solves (n = 64–8,192) |
|---|---|
| Gaps between annealing launches | 0.1–1.6% of the time from the first launch to the last (0.06–0.4% in an earlier session): splitting a run into launches costs little |
| Setup kernel plus copies | at most 0.4% of the annealing kernels' time (host-side work is not in this trace) |
| Longest launch (target 100 ms) | v2: 106 ms. v1: 154 ms at n = 8,192 (271 ms before the [rebuild change](#v1s-rebuild-of-g)). Windows' limit is about 2 s |
| Registers per thread | v1: 116; v2: 68 |
| v2 shared memory per block | 1.5 KB (n = 64), 6 KB (256), 24 KB (1,024), 48 KB (2,048), 96 KB (4,096; and 8,192 with 2 chains per block) |

A multiprocessor (SM) of this GPU has 100 KB of shared memory. So at most **560, 280 and 140** v2 chains can be resident at n = 2,048, 4,096 and 8,192 (70 SMs); the others wait for a place.

### Busy and idle lanes

Every backend makes the same decisions, so the accept/reject trace shows what each warp had to do (`--decisions`; n = 2,048, 4,096 chains):

| Part of the run | Accept rate | v1: steps where a warp runs the update | v1: of its 32 lanes, updating | v2: proposals decided per pass |
|---|---:|---:|---:|---:|
| 1st quarter | 70% | 100% | 22.5 | 1.4 |
| 2nd quarter | 26% | 98% | 8.3 | 3.9 |
| 3rd quarter | 1.3% | 28.5% | 1.4 | 25.5 |
| 4th quarter | under 0.05% | 1.5% | 1.0 | 31.6 |
| **Whole run** | 24% | 57% | **13.6** | **3.9** |

- **v1:** over the whole run, only 12–14 of 32 lanes (about 40%) update when a warp runs the update (n = 64, 256 and 2,048). Late in the run it is usually one lane, while 31 wait.
- **v2 speculative:** early on, a pass decides barely more than lane 0 alone would (1 per pass); late on, nearly all 32 of its proposals count. In the benchmark tables, speculation made v2 1.9–2.5× as fast as lane 0 deciding at n = 64, 1.2–1.9× at n = 256 and 1.1–1.3× at n = 2,048.
- **v2's update** has work for all 32 lanes only when a row has at least 32 groups of 4 drugs. At n = 64 a row has 16, so half the lanes idle.

### Memory traffic

For each accepted swap, v1's update reads two rows of `lambda*P` and reads and writes `g`: about 16n bytes of global memory. v2 keeps `g` in shared memory, so it moves about 8n. "GB/s" below is those bytes divided by kernel time. It leaves out the proposals and rebuilds, and it does not say whether a byte came from cache or DRAM. Each value is a median of 3.

| n | `lambda*P` table | v1's `g`, all chains | v1 Msteps/s | v2 Msteps/s | v1 GB/s | v2 GB/s |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 16 KB | 4 MB | 8,104 | 8,120 | 1,985 | 994 |
| 256 | 256 KB | 4 MB | 1,223 | 3,093 | 1,190 | 1,505 |
| 1,024 | 4 MB | 16 MB | 351 | 1,308 | 1,391 | 2,590 |
| 2,048 | 16 MB | 32 MB | 104 | 701 | 830 | 2,790 |
| 4,096 | 64 MB | 64 MB | 31.2 | 206 | 496 | 1,634 |
| 8,192 | 256 MB | 128 MB | 13.7 | 37.8 | 435 | 600 |

The L2 cache is 48 MB. The DRAM peak is **883 GB/s** at the 13,801 MHz memory clock `nvidia-smi` showed during runs. At n = 1,024–2,048, v2 moves 2.6–2.8 TB/s, about three times that peak, so most of those reads come from cache.

Doubling n doubles the update's work, so by itself it should at most halve the speed. v1 slows 3.4× from n = 1,024 to 2,048, and v2 slows 3.4× from 2,048 to 4,096 and 5.4× from 4,096 to 8,192. Two controlled tests show why. In both, "GB/s per chain" is the update traffic, counted as in the table above, divided by the number of chains on the GPU at once. Each value is a median of 3.

**v1 slows when its data outgrows the L2.** The number of chains is held fixed, so only n changes. The data is the table plus every chain's `g` and `order`.

| | n = 512 | n = 1,024 | n = 2,048 |
|---|---:|---:|---:|
| 1,024 chains: data | 5 MB | 12 MB | 32 MB |
| 1,024 chains: GB/s per chain | 0.349 | 0.370 | 0.381 |
| 4,096 chains: data | 17 MB | 36 MB | **80 MB** |
| 4,096 chains: GB/s per chain | 0.308 | 0.325 | **0.182** |

A chain keeps its rate while the data fits in 48 MB, and loses over 40% when it does not.

**v2 is held back by how few chains fit in shared memory.** Here every run has 70 blocks for the 70 SMs, with 1, 2 or 4 chains per block. This assumes one block lands on each SM; the trace does not show placement. GB/s per chain:

| Chains per SM | n = 2,048 | n = 4,096 | n = 8,192 |
|---:|---:|---:|---:|
| 1 | 6.85 | 6.19 | 4.40 |
| 2 | 6.64 | 6.12 | 4.33 |
| 4 | 6.43 | 5.96 | does not fit |

- Up to 4 chains per SM, a chain goes at nearly the same pace however many others run, so total speed rises almost in step with the number of chains.
- **DRAM bandwidth is not the limit at n = 8,192.** 140 chains move 606 GB/s, about twice what 70 move (308 GB/s). The full 4,096-chain run, with 140 resident, also reaches about that (600 GB/s).
- **2,048 → 4,096 (3.4× slower):** going from 560 to 280 resident chains costs 1.55× (701 → 452 Msteps/s, both at n = 2,048). At 8 chains per SM they slow each other, so this is less than 2×. At 280 chains, doubling n then costs 2.16× (452 → 210): twice the work, and each chain 7% slower. So the table outgrowing the L2 (16 → 64 MB) explains little of this step.
- **4,096 → 8,192 (5.4× slower):** half the resident chains (140 against 280, which costs 1.95× at n = 4,096), twice the work, and each chain 29% slower (6.12 → 4.33 GB/s). With a 256 MB table, more rows must come from DRAM, which makes each chain wait longer; the [Nsight Compute counters](#nsight-compute-counters) support this.

**More chains do not help the large sizes.** Kernel Msteps/s with 4 sweeps (a different schedule, so compare only within this table):

| Chains | v1, n = 4,096 | v2, n = 4,096 | v1, n = 8,192 | v2, n = 8,192 |
|---:|---:|---:|---:|---:|
| 1,024 | 13.3 | 159 | 5.5 | 29.5 |
| 4,096 | 29.0 | 169 | 12.5 | 32.0 |
| 16,384 | 28.3 | 167 | 12.1 | 30.5 |

Going from 4,096 to 16,384 chains makes neither version faster. The 4,096-chain cap on the \* rows above is therefore not why the large sizes are slow.

### v1's rebuild of `g`

Every 1,000 accepts, a chain rebuilds `g` from its team. Until this profiling, v1's `compute_g` read `lambda*P` **column by column**: for each drug v, row v at the team's k columns. That is cheap at setup, when a warp's lanes all read the same row at once. During annealing, chains reach 1,000 accepts at different steps, so a lane usually made n × k widely spaced reads while its warp waited.

**v1 now reads whole rows** (row `order[m]` at element v), as v2 does. The values are the same because the matrix is exactly symmetric, and they are added in the same order, so no decision changes: `sa_cuda_test`, including T7, passes.

The old and new builds were compared by running them in turn. **New ÷ old speed**, best of two rounds:

| n | 1 chain | 64 | 512 | 4,096 | 16,384 | 65,536 |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 1.00 | 1.01 | 1.00 | 1.01 | 1.01 | 0.99 |
| 256 | 1.02 | 1.11 | 1.12 | 1.10 | 1.02 | 0.99 |
| 1,024 | 1.02 | 1.15 | 1.13 | 1.12 | 0.98 | 0.99 |
| 2,048 | 1.03 | 1.18 | 1.15 | 1.04 | 1.01 | 1.02 |
| 4,096 | 1.16 | | | 1.13 | | |
| 8,192 | 1.03 | | | 1.22 | | |

- Rates are end to end, from `sa_cuda_bench`; the 1-chain column is old latency ÷ new. A round is the best of 3 runs up to n = 2,048 and 4,096 chains, and one run otherwise.
- The two 4,096-chain entries at n = 4,096 and 8,192 are different: kernel time from `--single`, median of 3 at 4,096 and one run at 8,192.
- **The gain is at 64–4,096 chains.** At n = 64, and with 16,384 or more chains, the two are within 2%; why the gain disappears there is not known.
- At n = 8,192, the longest launch in the trace fell from 271 to 154 ms.

### Nsight Compute counters

Each report covers one launch: **early**, starting about 10% into the run, where most swaps are accepted, or **late**, about 85% in, where almost none are. There is one launch per case. Nsight Compute locked the GPU at 2.47 GHz (normal runs reached 2.85 GHz) and, with its default cache setting, flushes the caches before it measures. So compare these times only with each other.

**Early launches** (v1 as it is now):

| n | Kernel | L2 hit rate | L2 bandwidth, % of peak | DRAM bandwidth, % of peak | SMs busy | Warps per SM (most possible) | Stalled warps waiting on global memory | Active threads per warp |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 64 | v1 | 99.8% | 80% | 0.2% | 11% | 7.2 (16) | 73% | 17.9 |
| 64 | v2 | (almost no L2 use) | 0.2% | 0.2% | 72% | 26 (28) | under 5% | 27.4 |
| 256 | v1 | 99.9% | 68% | 0.4% | 5% | 1.8 (16) | 76% | 14.9 |
| 256 | v2 | 99.9% | 71% | 0.8% | 31% | 26.6 (28) | 55% | 30.9 |
| 2,048 | v1 | 84% | 53% | 60% | 2% | 1.8 (16) | 96% | 23.1 |
| 2,048 | v2 | 99.7% | 83% | 3.6% | 11% | 7.6 (8) | 76% | 31.4 |
| 8,192 | v1 | 37% | 26% | 58% | 1% | 1.8 (16) | 94% | 15.7 |
| 8,192 | v2 | 47% | 17% | 34% | 1% | 1.9 (2) | 89% | 31.4 |

What they say about the explanations above:

- **v1 outgrowing the L2: confirmed.** v1's L2 hit rate falls from 99.9% (n = 256) to 84% (2,048) and 37% (8,192), and its DRAM traffic jumps from under 1% of peak to about 60%. v2 still hits 99.7% at n = 2,048, where its data fits.
- **v2 at n = 2,048 is near its L2 bandwidth limit** (83% of peak), with 7.6 of 8 possible warps per SM. This fits the finding that going from 4 to 8 chains per SM gains only 1.55×.
- **DRAM bandwidth does not limit v2 at n = 8,192: confirmed** (34% of peak). Its L2 hit rate is down to 47%, 89% of its stalled warps wait on global memory, and a warp needs 33.7 cycles per instruction issued (16.9 at n = 2,048), with only 1.9 warps per SM. So each chain waits on memory, and few chains are there to overlap the waits.
- **The shared-memory cap: confirmed** at n = 2,048 and 8,192. It allows 8 and 2 warps per SM (560 and 140 chains), and the GPU reached 7.6 and 1.9. n = 4,096 was not profiled.
- **v1 leaves the GPU mostly empty at 4,096 chains:** 1.8 warps per SM out of the 16 its 116 registers per thread allow.
- **At n = 64, v2 is limited by computing:** its SMs are 72% busy and little of its waiting is on memory. v1 mostly waits on global memory, at 80% of L2 bandwidth.
- **Idle lanes:** at n = 2,048 early, where v1's update dominates, a v1 warp had 23.1 active threads on average, close to the 22.5 counted from the decisions. Over all 20 reports, v1 had 11–28, v2 27–32 and lane 0 14–21. These averages cover all instructions, not only the update.

**Speed in these launches** (the same launch for each kernel; above 1 means the first is faster):

| n | v2 ÷ v1, early | v2 ÷ v1, late | v2 ÷ lane 0, early | v2 ÷ lane 0, late |
|---:|---:|---:|---:|---:|
| 64 | 0.75 | 3.7 | 1.2 | 23 |
| 256 | 2.1 | 5.1 | 0.70 | 9.4 |
| 2,048 | 4.9 | 6.9 | | |
| 8,192 | 2.2 | 3.9 | | |

- **n = 64:** v1 is faster early and v2 late, which is how the two come out tied over a whole run.
- **Speculation can lose early.** At n = 256, lane 0 deciding was 1.4× as fast as speculation in the early launch, and 9× slower in the late one. Early on, most of a speculative pass is thrown away. Using lane 0 early and speculation later might beat both; this has not been tried.
- **Late v2 launches mostly measure copying at large n.** Every launch copies each chain into shared memory and back: 134 MB per launch at n = 2,048 and 537 MB at 8,192. In these short late launches DRAM moved 118 and 529 MB, so their memory counters are left out here, and the late v2 speed ratios are lower bounds. In a normal 100 ms launch the same copies are only 1–5 GB/s.

## GPU energy and an earlier study

`python/bench_cuda_sa.py` measures annealing throughput, time to answer and energy for `scalar`, `avx2`, `cuda` and `cuda_v2`:

```powershell
.venv\Scripts\python.exe python\bench_cuda_sa.py --quick --out data\my_study
```

**Energy** (`python/gpu_energy.py`) samples `nvidia-smi`'s power reading every 20 ms while a setting runs back to back for at least 2 s, integrates it, and divides by the number of runs. It reports total energy and dynamic energy, which subtracts the idle power measured first. GeForce cards report power, not an energy counter, so figures for millisecond runs include overhead between runs. CPU energy is read only on Linux (RAPL). Dynamic energy needs an otherwise idle GPU: on this PC with other programs open, a quick run measured 53 W "idle".

**The saved study** (`data/cuda_sa_report.md`, `cuda_sa_runs.jsonl`, `cuda_sa_energy.jsonl`, figures `60`–`61`) came with commit `dc5317d`. It was measured on an RTX 3050 Ti Laptop under Linux with an **earlier pair of CUDA kernels** (platforms `cuda` and `cuda_warp`), which the kernels described here replace. Its speed and energy figures are therefore not these kernels'. `cuda_warp` is still accepted as another name for `cuda_v2`. The script will not add new runs to those files; give it `--out`.

**The later extended study** (`data/summary_ext_report.md`, `summary_ext_runs.jsonl`, figure `71_scaling_ext`) and [`nsight_systems_summary.md`](../profiling/nsight_systems_summary.md) come from the `QA-validation` branch, whose GPU code is that earlier pair, on the same kind of laptop. Their CUDA figures are not these kernels' either.

The two pairs were compared on this PC on 2026-11-30:
- Both made the same decisions as `scalar` (8 problems).
- The kernels here were faster in all 26 timed cases: by whole call, v1 3.1–7.8× and v2 1.3–3.0×.
- The earlier kernels ran each solve as one launch, which can pass Windows' GPU timeout.

**Its time-to-answer table counts GPU kernel time, but the whole solve on the CPU.** Using the whole-call times saved in its own records, the CPU is ahead at n = 64 (0.39 ms against 0.47 ms), where the table has v2 ahead. v2 still wins at n = 128, by 4.2× instead of 5.0×. For CPU-against-GPU comparisons use the [evaluation pipeline](evaluation.md), which times whole calls on every platform.

## Limits and what is not done

- The CPU comparison is **single-threaded**. No multi-core CPU backend exists, so these ratios do not say how the GPU compares with all 20 CPU threads.
- `benchmark_analysis.speedup_table()` compares `t_kernel`. For the GPU platforms that is the GPU kernels only; host setup, allocation and copies are not in it (the whole call is `extra["t_solve_wall"]`). The CPU `t_kernel` includes their setup. With few chains or short runs, compare `t_solve_wall`.
- v2 runs only up to n = 50,688 on this GPU (one chain's team per block's shared memory), and keeps `g` in global memory above 16,896. v1 has no such limit.
- [Nsight Compute counters](#nsight-compute-counters) cover one launch each at n = 64, 256, 2,048 and 8,192. Nothing was profiled at n = 1,024 or 4,096, and the chains-per-block outliers are still unexplained.
- The **integer** deterministic mode is not built.
- In v1, a warp waits while any of its lanes runs the O(n) update (SIMT divergence), because each lane is a different chain. In v2 all 32 lanes work on the same chain.
