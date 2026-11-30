# `exact_cuda` — GPU exact search

Platform `exact_cuda`, extension `module_4_cuda` (`src/exact_cuda.cu` + `src/module_4_cuda.cpp`, header `include/exact_cuda.hpp`; the same module serves the `cuda` and `cuda_v2` annealers, see [`sa-cuda.md`](sa-cuda.md)). It tries every `k`-combination, like `exact_cpu`, and returns **the same answer bit for bit**: the same best team, the same energy (`==`, not approximately) and the same tie count. `tests/test_exact_cuda.py` checks this on synthetic and real instances, on an all-ties instance, with several launch shapes, and on the global-memory path (n = 150).

## How it works

- The C(n, k) teams are numbered 0 … C(n,k)−1 in `itertools.combinations` order. A binomial table goes to the GPU with `w` and `P`.
- Each thread takes a contiguous range of ranks. It unranks the first one with the combinatorial number system, then walks the rest with the same in-place advance as `exact_cpu`.
- Each team is scored as `combo::energy()` scores it: float `w`/`P` summed in double, in the same order. FMA contraction is turned off (`--fmad=false`), so the energies are identical to the CPU's.
- The block reduction, and then the host reduction over blocks, keep the lowest energy and break ties by the lowest rank. `exact_cpu` keeps the first team it sees, so this picks the same one. Tie counts are added up.
- `w` and `P` are copied into shared memory when they fit (n ≲ 110 on 48 KB), else read through the read-only cache.
- Launch: 256 threads per block and 16 blocks per SM by default. `ModuleConfig.chains > 1` sets the block count instead. The answer does not depend on the launch shape.
- **Split into short launches.** Windows resets a display GPU whose kernel runs longer than about 2 s (TDR), and one launch covered the whole search, so large searches would have been cut off. The ranks now go in launches of about 0.1 s each, sized from the previous one, and each block keeps a running best on the GPU. `extra["launches"]` counts them. This changes nothing in the answer: `test_split_into_many_launches` checks it, including ties that span launches. It allows exact reference answers such as C(512, 5) = 2.9·10¹¹ teams.
- Limits: `k ≤ 32` and `C(n, k) < 2^63`.

`t_h2d`, `t_kernel` and `t_d2h` are CUDA-event times. CUDA context creation is excluded.

## First timings (RTX 3050 Ti Laptop, kernel only, GPU shared with a QAOA run)

| n | k | C(n,k) | exact_cpu | exact_cuda | speedup |
|---|---|---|---|---|---|
| 30 | 5 | 142,506 | 1.4 ms | 0.56 ms | 3× |
| 40 | 8 | 76.9 M | 1.64 s | 0.259 s | 6× |
| 100 | 4 | 3.92 M | 32 ms | 2.6 ms | 12× |
| 200 | 3 | 1.31 M | 6.2 ms | 0.54 ms | 11× |

The double-precision sums cost the most here: GeForce cards run FP64 at 1/64 of FP32. They are kept on purpose, for bit-for-bit agreement with the oracle. A faster variant would score teams incrementally (Gray-code-style neighbour updates) or in float with a final double re-score. Neither is built.

Build: `scripts/build_native.sh` builds it whenever CMake finds `nvcc` (`-DAD_BUILD_CUDA=OFF` skips it). `CMAKE_CUDA_ARCHITECTURES` defaults to `native`. See "Building in WSL (Linux)" and "Building on Windows" in [`sa-cuda.md`](sa-cuda.md).
