# CUDA simulated annealing v1 (`cuda`)

The swap-move simulated annealing of `src/sa_scalar.c` on the GPU, **one thread per chain** (the proposal's v1). For the same seed it makes **exactly the same accept/reject decisions** as the `scalar` and `avx2` backends, and returns the same best team, energy and counters (paper test T7).

| File | What it is |
|---|---|
| `src/sa_cuda.cu` | The setup and annealing kernels, and the host code (model, launches, best chain) |
| `include/sa_cuda.hpp` | `sa_cuda_solve()`: same contract as `sa_scalar_solve()`, plus launch options and GPU timings |
| `src/module_4_cuda.cpp` | pybind11 module serving both `exact_cuda` and `cuda` (`cuda` goes through `src/sa_binding.hpp`) |
| `tests/sa_cuda_test.cpp` | Standalone test (`ctest`): decision for decision against `scalar` and `avx2` |
| `tests/test_cuda_sa.py` | The same through Python, plus errors, timings and the pipeline |
| `bench/sa_cuda_bench.cpp` | Throughput against the CPU annealers over a range of chain counts |

## What "deterministic mode" means here

The proposal describes an **integer** deterministic mode. It is **not built**: `scalar` and `avx2` are float, and they agree because they do the same float operations in the same order. CUDA v1 matches them the same way:

- The same Philox4x32-10 counters (seed; stream, chain, step), so every step draws the same words.
- `w`, `lambda*P`, the `-ln u` table and the temperatures are computed **on the host** exactly as `sa_scalar.c` computes them, then copied over.
- Each float add, subtract and multiply is the scalar one, in the same order. GPU single-precision add, subtract and multiply are IEEE-754 correctly rounded; `--ftz=false` keeps denormals.
- The winning chain is chosen on the host from exact double energies; the lower chain number wins ties.

`--fmad=false` (no fused multiply-add) is set as a safeguard. Today the SA kernel never multiplies and then adds in float, so a build with FMA on passes every test too. `exact_cuda` does multiply then add (in double), and a small test kernel confirmed that default flags change a float `a*b + c` result.

## How it works

- **Setup kernel:** each thread builds its chain's random starting team (partial Fisher-Yates), `g`, `E` and best team.
- **Annealing kernel:** each thread runs its own chain: propose, accept test, commit, refresh every 1000 accepts. Chains never communicate, so there is no synchronization.
- **Launch splitting:** Windows resets a display GPU whose kernel runs longer than about 2 s (TDR). A run is split into launches of about 0.1 s each, sized from the previous launch's time. Each chain's state stays in GPU memory between launches. `tests/sa_cuda_test.cpp` forces splits of 1, 7, 22, 23, 24, 100 and 10⁶ proposals; all give identical results.

### Memory layout and the update loop

Per-chain arrays are interleaved across chains (`order[v * R + t]`, with R chains). `g` is interleaved in **groups of 4 drugs**: group x of chain t is the `float4` number `x * R + t`. The 32 threads of a warp working on the same group therefore touch one contiguous block. Rows of `lambda*P` are zero-padded to a multiple of 4. The g update loads 8 `float4` groups (32 drugs) per iteration from each row through the read-only cache (`__ldg`). The launch uses 32 threads (one warp) per block, so even a few hundred chains spread over many SMs.

These choices were measured, not assumed (RTX 5070 Ti, quick-mode runs, k = 5, T 2 → 0.02, Msteps/s):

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

## Building on Windows

This machine has CUDA 13.2 and Visual Studio 2026 (MSVC 19.52).

- CUDA's front end (`cudafe++`) crashes on VS 2026's headers unless given `-allow-unsupported-compiler -D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH`. CMake adds these through `CUDAFLAGS` for MSVC 19.50 and later.
- CMake's Visual Studio generator finds CUDA only if CUDA's VS integration is installed (it is not here). Use a Ninja generator from a VS developer prompt. `run.bat` does this automatically when `nvcc` is present ("Ninja Multi-Config", so outputs still land in `build\Release\`).

```bat
run.bat --skip-cudaq               & rem option 5 rebuilds; option 3 also runs sa_cuda_bench
build\Release\sa_cuda_test.exe
build\Release\sa_cuda_bench.exe    & rem --quick, --n 256,2048, --chains 1,4096, --csv out.csv
.venv\Scripts\python.exe python\main.py --synthetic 512 --platforms avx2 cuda --k 5 --chains 4096 --sweeps 200 --t0 2.0 --t1 0.02
```

(`--skip-cudaq` is only needed because `run.bat` also checks WSL for CUDA-Q, which the `qaoa` platform uses.) The Linux build path is unchanged; the SA kernel has only been run on Windows.

## Testing

- **GPU Philox:** the published Random123 known answers, plus 5,000 random counters against the scalar Philox.
- **T7:** 63 configurations (21 sizes from n = 2 to 600 × standard, hot and cold temperatures) give identical traces, teams, energies and counters against **both** `scalar` and `avx2`.
- **T7 as the proposal states it:** the first 1,000,000 decisions of chains 0–63 are identical across all three (14,496,530 accepts in 64,000,000 proposals).
- **Chain counts** 1, 31, 32, 33, 255, 256, 257 and 700; **launch splitting** (above); **long runs** with many refreshes; **sideways moves** at a denormal temperature.
- **Edge cases:** k = 0, k = n and n = 0 give the same results, and every bad input gets the same status as `scalar`.
- **Deliberate bugs:** 11 were planted in the kernel (accept rule, refresh interval, lost refresh counter, schedule off by one, tie-break, table index, Philox rounds, best-team indexing, `g` lane index, update-loop tail, wrong row in the unrolled loop). The test caught all 11. The unchanged kernel and an FMA-on build pass.

## Results

Intel Core Ultra 7 265KF and NVIDIA GeForce RTX 5070 Ti (driver 610.88), Windows 11, MSVC 19.52 + CUDA 13.2. Random instances, k = 5, T 2 → 0.02, λ = 1, about 25,600 proposals per chain (40,960 at n = 2,048), best of 3. Rates are **end to end** (the whole solve call, including host setup and copies). The CPU numbers are one thread pinned to a P-core. In this MSVC build the "scalar" C code is partly auto-vectorized (use `sa_bench` with GCC for the CPU-vs-CPU comparison). At 64 chains CUDA and AVX2 returned the same answer for every n.

**Throughput (million proposals per second)**

| n | scalar, 1 thread | AVX2, 1 thread | CUDA 1 chain | 64 | 512 | 4,096 | 16,384 | 65,536 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 68.6 | 133.1 | 3.0 | 88 | 693 | 3,439 | **7,612** | 7,374 |
| 256 | 54.5 | 102.4 | 1.2 | 20 | 151 | 1,078 | **1,905** | 1,270 |
| 1,024 | 13.7 | 19.3 | 0.3 | 5.3 | 40.7 | **287** | 200 | 189 |
| 2,048 | 5.9 | 6.8 | 0.2 | 2.8 | 21.8 | **94.9** | 85.8 | 83.1 |

At its best chain count, CUDA is **57×** (n = 64), **19×** (256), **15×** (1,024) and **14×** (2,048) faster than one AVX2 thread. It overtakes one AVX2 thread somewhere between 64 and 512 chains.

**Latency (one chain, end to end)**

| n | AVX2 | CUDA |
|---:|---:|---:|
| 64 | 0.20 ms | 8.7 ms |
| 256 | 0.34 ms | 20.5 ms |
| 1,024 | 6.6 ms | 89.7 ms |
| 2,048 | 31.1 ms | 266 ms |

This matches the proposal's hypothesis: the GPU loses on latency (one slow thread per chain) and wins on throughput once hundreds of chains run at once.

**Where throughput peaks.** It falls off once each chain's mutable state (`g` and `order`, 8 bytes per drug per chain) grows well past the 48 MB L2 cache: past 16,384 chains at n = 256, and past 4,096 at n = 1,024. That pattern is consistent with L2 capacity, but it has not been confirmed with Nsight.

## Limits and what is not done

- The CPU comparison is **single-threaded**. No multi-core CPU backend exists, so these ratios do not say how the GPU compares with all 20 CPU threads.
- `benchmark_analysis.speedup_table()` compares `t_kernel`. For `cuda` that is the GPU kernels only; host setup, allocation and copies are not in it (the whole call is `extra["t_solve_wall"]`). The CPU `t_kernel` includes their setup. With few chains or short runs, compare `t_solve_wall`.
- CUDA v2 (a warp per chain), Nsight profiling and the integer deterministic mode are not built.
- A warp waits while any of its 32 lanes runs the O(n) update (SIMT divergence). This is inherent to v1.
