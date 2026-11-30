# `exact_avx2`: AVX2 exact search

Platform `exact_avx2`, extension `module_1_avx` (`src/module_1_avx.cpp`; C++ driver `src/exact_avx2.cpp`; NASM kernel `src/asm/exact_avx2.asm`; header `include/exact_avx2.hpp`). It tries every `k`-combination, like `exact_cpu`, on one thread, and returns **the same answer bit for bit**: the same best team, the same energy (the same 64 bits) and the same tie count.

```sh
./run.sh --synthetic 512 --platforms exact_cpu exact_avx2 --k 3
```

## How it works

- In `itertools.combinations` order, teams that share their first k−1 drugs (the **prefix**) are neighbours, with the last drug j rising. The C++ driver walks the prefixes. For each one, the kernel scores every j, four per pass, one per 64-bit lane of a `ymm` register.
- Each lane adds float64 values in exactly `combo::energy()`'s order. Float addition is not associative, so another order could change the last bit of an energy, and with it which of two nearly equal teams wins.
- **Once per prefix,** the driver sums what comes before j in that order: the prefix drugs' rewards, and the penalties between the first drug and the rest of the prefix.
- **In every pass,** the kernel adds `w[j..j+3]`, then goes through the prefix drugs in order, adding `P[s][j..j+3]` from each one's row. These are four neighbouring floats, so plain loads do it, with no gathers. The penalties among the later prefix drugs fall between those row additions in `exact_cpu`'s order, so they are added in every pass, one broadcast each. That costs little at k = 3 (none) and more as k grows.
- The energy is `lam * penalty - reward`, which gives the same bits as `-reward + lam * penalty`. No fused multiply-add is used.
- One compare per pass finds the lanes with energy ≤ best. Only then are lanes handled one by one, lowest j first, with `exact_cpu`'s rule: a lower energy replaces the best, an equal one adds a tie.
- The last 1–3 drugs of a prefix are loaded with a mask (`vmaskmovps`), so nothing past the arrays is read.

The kernel's instructions are AVX (256-bit float64). The driver still asks for an AVX2 CPU, like the [AVX2 annealer](sa-avx2.md). The kernel uses only `xmm0`–`xmm5`, so it saves no vector registers on Windows.

## Testing

`tests/test_exact_avx2.py` compares it with `exact_cpu`, energies bit for bit:

- synthetic and real instances;
- every length of the last, partial pass for k = 1–4;
- 400 instances with values spread over 40 orders of magnitude, where a different addition order would round differently;
- 600 small instances built to tie often, with negative, zero and positive λ;
- NaN and ±∞ rewards, in the first team and later;
- an 11-million-team search, k = 0, and an infeasible instance.

To check that the tests can fail, the kernel was broken on purpose three ways on 2026-11-30: another addition order, ties skipped, and the missing lanes of a partial pass not masked off. Tests failed each time. Only the wide-range test noticed the changed order.

The [evaluation pipeline](evaluation.md) also compares it with `exact_cpu` (and `exact_cuda`) on its large problems.

## Speed

Measured 2026-11-30 in WSL on a Core Ultra 7 265KF and an RTX 5070 Ti, with the pipeline's full-mode exact-search timing: 2 warm-ups, then the median of 10 runs, the CPU thread pinned to one WSL virtual CPU. Both CPU searches use one thread. `exact_cuda` is copies plus kernels.

| n | k | Teams | `exact_cpu` | `exact_avx2` | `exact_cuda` | AVX2 over C++ | CUDA over AVX2 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 3 | 341,376 | 910 µs | 134 µs | 298 µs | 6.8× | 0.45× |
| 256 | 3 | 2,763,520 | 6.82 ms | 909 µs | 598 µs | 7.5× | 1.5× |
| 512 | 3 | 22,238,720 | 54.9 ms | 6.21 ms | 1.71 ms | 8.8× | 3.6× |
| 1,024 | 3 | 178,433,024 | 466 ms | 44.7 ms | 10.9 ms | 10.4× | 4.1× |
| 2,048 | 3 | 1,429,559,296 | 3.74 s | 365 ms | 84.7 ms | 10.3× | 4.3× |
| 128 | 5 | 264,566,400 | 1.34 s | 217 ms | 29 ms | 6.2× | 7.5× |

**When comparing the GPU with the CPU, use `exact_avx2`.** At n = 2,048, k = 3, `exact_cuda` is 44× `exact_cpu` but 4.3× `exact_avx2`. On the smallest search the AVX2 version is faster than the GPU. The CPU side is still one thread.

### Where the speedup comes from

**It is not all from the vector instructions.** `exact_cpu` scores every team from scratch. `exact_avx2` also reuses sums and has a tighter loop, with no bookkeeping per team. To separate the two, a one-off build (not kept in the repository) swapped the kernel for scalar C++ with the same reuse and the same order of additions, compiled with `-fno-tree-vectorize`. Same `-O3` flags, random data, one pinned CPU; all three gave the same answers.

| n | k | Restructured scalar over `exact_cpu` | Vector kernel over restructured scalar | Together |
|---:|---:|---:|---:|---:|
| 128 | 3 | 2.7× | 2.7× | 7.0× |
| 512 | 3 | 3.1× | 3.3× | 9.9× |
| 1,024 | 3 | 3.2× | 3.2× | 10.5× |
| 2,048 | 3 | 3.3× | 3.5× | 11.5× |
| 128 | 5 | 2.6× | 2.5× | 6.3× |

So the four-lane kernel is worth about 2.5–3.5×. Report that figure for SIMD alone, and 6–11× for this solver over `exact_cpu`.

## Limits

- One thread, like `exact_cpu`.
- `exact_cpu` stays the oracle. The pipeline's reference answers still come from `exact_cuda` or `exact_cpu`.

## Build

`scripts/build_native.sh` and `run.bat` build it whenever NASM is found, as for the AVX2 annealer (`-DAD_BUILD_AVX2=OFF` skips both).
