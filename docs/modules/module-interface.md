# `python/module_interface.py`

The one place Python talks to the compiled C/AVX2/CUDA/CUDA-Q modules. Everything that crosses the boundary is a dataclass (`ModuleConfig` in, `RunResultsMessage` out) so nothing downstream ever has to know whether a result came from scalar C++, AVX2, CUDA, or CUDA-Q.

## The native extension

Built as a pybind11 extension module from `include/module.hpp` + `src/module_1.cpp`, compiled by `scripts/build_native.sh` (which `./run.sh` calls; plain CMake, not folded into pip or uv -- see the note at the end of `pyproject.toml`) or by `run.bat` on Windows:

- `include/module.hpp` — the interface every backend implements (`Instance`/`Config`/`Result` structs, `energy()`, and one `solve_*()` per backend)
- `src/module_1.cpp` — built so far: `solve_exact()`, the `exact_cpu` brute-force oracle (tries every k-combination, `O(C(n,k) * k^2)`), bound as `module_1.solve(instance, config)`
- `src/module_1_avx.cpp` — the `exact_avx2` platform: `exact_cpu`'s search with each team's last drug scored four at a time (`src/exact_avx2.cpp` + the NASM kernel `src/asm/exact_avx2.asm`), bound as `module_1_avx.solve(instance, config)`. Same answer as `exact_cpu`, bit for bit — see [`exact-avx2.md`](exact-avx2.md)
- `src/module_2.cpp` — the `scalar` simulated annealing (`src/sa_scalar.c`), bound as `module_2.solve(instance, config)`
- `src/module_2_avx.cpp` — the `avx2` simulated annealing (`src/sa_avx2.c` + the NASM kernel `src/asm/sa_avx2.asm`), bound as `module_2_avx.solve(instance, config)`; `module_2_avx.supported()` says whether the CPU has AVX2. Same decisions as `module_2` for the same seed — see [`sa-avx2.md`](sa-avx2.md). Both SA modules share their unpack/pack code in `src/sa_binding.hpp`
- `src/module_3_qaoa.cpp` — the `qaoa` platform, compiled by CUDA-Q's `nvq++` in its own CMake project (`src/qaoa/CMakeLists.txt`; pipeline in `src/qaoa/`, headers in `include/qaoa/`) so its timings are taken in C++ like the SA backends. See [`qaoa-cudaq.md`](qaoa-cudaq.md) for the pipeline. It runs **in a separate worker process**: CUDA-Q's plugins only load when made global (`RTLD_GLOBAL`, listed in the `module_3_qaoa.preload` sidecar), and once CUDA-Q's libc++ runtime is global, a C++ exception from the GCC-built modules aborts Python. `_native_module("qaoa")` therefore returns a proxy (`_IsolatedModule`) whose calls run in one long-lived worker process, `python/_isolated_worker.py` (about 0.1 s to start, about 0.3 ms per call). Install: [`docs/setup/cuda-q.md`](../setup/cuda-q.md)
  CUDA-Q's runtime keeps memory from every circuit evaluation (about 60–90 MB per decomposed n = 16 solve), so a long-lived worker grows until the OOM killer takes it. Long loops call `recycle_isolated_workers(max_rss_bytes)` between runs; `python/bench_decomposition.py` does this at 2 GiB (`--worker-max-gb`).
- `src/module_4_cuda.cpp` — the `exact_cuda` platform (GPU exact search, `src/exact_cuda.cu`), the `cuda` platform (annealing v1, one thread per chain, `src/sa_cuda.cu`) and the `cuda_v2` platform (annealing v2, one warp per chain, `src/sa_cuda_v2.cu`), both bound through `src/sa_binding.hpp`; built when CMake finds `nvcc`. For the annealers, `t_kernel`/`t_h2d`/`t_d2h` are GPU times and `extra` has `t_solve_wall` (the whole call), `device`, `launches` and `blocks`; `cuda_v2` adds `chains_per_block`, `shared_bytes_per_block` and `g_in_shared`. `module_4_cuda.v2_max_n()` is the largest n `cuda_v2` accepts. `run_module()` also accepts `cuda_warp`, an earlier name for `cuda_v2`, and records the run as `cuda_v2`. See [`exact-cuda.md`](exact-cuda.md) and [`sa-cuda.md`](sa-cuda.md).

Every native solver reports its peak memory in `extra`: `mem_host_bytes` (the most heap the solver held; for `scalar` and `avx2` counted by `src/sa_mem.c`), and for the CUDA platforms `mem_device_bytes` (GPU memory requested) and `mem_device_driver_bytes` (fall in the driver's free memory). `exact_cuda` also reports `launches`. See [`evaluation.md`](evaluation.md).

`module_1.solve()` raises `RuntimeError` for any platform other than `exact_cpu` rather than returning fake data. If `module_1` isn't built at all, `_native_module()` raises a clear `NotImplementedError` pointing at `scripts/build_native.sh` instead of a bare `ImportError`.

`exact_cpu` is also the oracle `tests/test_module_1.py` cross-checks against `validation.Validator.brute_force()` (the independent Python implementation) — useful both as a build/interop smoke test and, once SA lands, as ground truth to grade it against (together with `OrchestratorConfig.brute_force_check`).

## `ModuleConfig`

- `platform` — `"scalar" | "avx2" | "cuda" | "cuda_v2" | "qaoa" | "exact_cpu" | "exact_avx2" | "exact_cuda"`
- `T0`/`T1` — `None` means a default schedule is used
- `qaoa_p`, `qaoa_penalty_mult`, `shots`, `qaoa_window`, `qaoa_rounds`, `qaoa_start` — `qaoa` only; `None` means the C++ default (see [`qaoa-cudaq.md`](qaoa-cudaq.md); `qaoa_window` turns on Sub-QUBO decomposition)
- `trace_steps` — `>0` only for the cross-platform agreement check
- `record_process` — `False` for every timed run. When `True`, the solve also records what happens inside it, for [`visualization.md`](visualization.md): `scalar` adds `extra["energy_trace"]` (chains × sweeps × [current, best so far], from `sa_scalar_solve_traced()`), and `qaoa` adds `extra["history"]` (⟨H⟩ per circuit evaluation), `extra["grid"]` and `extra["top_samples"]`. `avx2` refuses it (its `SaSettings` layout is fixed by the assembly; the scalar trace makes the same decisions), and exact search ignores it. Recording never changes the answer (checked in `tests/test_scalar_sa.py`, `tests/test_qaoa.py`, `tests/sa_scalar_test.c`).

## `RunResultsMessage`

What comes back from one solver run, whatever module produced it. `e_judge`/`valid` are left unset here — `validation.py` fills them in; a module never grades its own answer. `n`/`k` record the instance size (`run_module()` copies them from the `Instance`) so `benchmark_analysis.speedup_table()` can group runs by size.

## `_native_module()`

Becomes `import module_1` (the pybind11 extension) once built. Kept as a function (not a module-level import) so the rest of this file — and anything that imports it — can be exercised before the native module exists.

## `run_module()`

Dispatches one solver run to the right backend. Every platform, `qaoa` included, goes through `_native_module()`; a module without `solve()` yet raises `NotImplementedError`.
