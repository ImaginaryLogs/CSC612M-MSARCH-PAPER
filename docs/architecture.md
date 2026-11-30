
# File Structure

```.txt
/
├── run.sh, run.bat            # menus and entry point (WSL; native Windows)
├── CMakeLists.txt             # builds the C++, C, NASM, CUDA and CUDA-Q modules
├── pyproject.toml             # Python package configuration
├── scripts/                   # setup, native build and GPU profiling scripts
├── include/                   # C and C++ headers (qaoa/ holds the QAOA ones)
├── src/                       # one Python extension module per group of platforms
│   ├── module_1.cpp           # exact_cpu: C++ exact search
│   ├── module_1_avx.cpp       # exact_avx2: with exact_avx2.cpp and asm/exact_avx2.asm
│   ├── module_2.cpp           # scalar: SA in C (sa_scalar.c)
│   ├── module_2_avx.cpp       # avx2: with sa_avx2.c and asm/sa_avx2.asm
│   ├── module_4_cuda.cpp      # exact_cuda, cuda, cuda_v2 (exact_cuda.cu, sa_cuda*.cu)
│   └── module_3_qaoa.cpp      # qaoa: CUDA-Q (with qaoa/)
├── bench/                     # stand-alone AVX2 and CUDA SA benchmarks
├── tests/                     # C and C++ kernel tests, Python tests
├── python/
│   ├── main.py                # command line entry point
│   ├── orchestrator.py        # runs the pipeline stages in order
│   ├── data_collectors.py     # collects the data and builds the instance
│   ├── module_interface.py    # the one boundary to the compiled modules
│   ├── validation.py          # the judge and the brute-force check
│   ├── benchmark_analysis.py  # sequential-vs-parallel comparison
│   ├── evaluate.py            # the full evaluation pipeline (with eval_protocol.py)
│   └── ...                    # study, plotting and profiling scripts
├── data/                      # frozen raw data and saved study reports
└── docs/                      # module guides, setup guides, papers and slides
```

1. `main.py` is only the command line. It builds an `OrchestratorConfig` and runs the orchestrator.
2. The orchestrator runs the stages in order:
    1. The data collectors gather drugs, targets, the disease module and the interactome, and cache the raw responses under `data/raw/`.
    2. Each requested platform solves the same instance through `module_interface.py`.
    3. Validation re-scores every result and, when asked, brute-forces the exact optimum to check it.
    4. Benchmark analysis compares the timings of the runs.

The native solvers are Python extension modules; CUDA-Q runs in a separate worker process. Data passed between Python and the solvers is wrapped in data classes: `ModuleConfig` goes in and `RunResultsMessage` comes out. [`overview.md`](overview.md) describes each platform and [`modules/`](modules) each Python module.
