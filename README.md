# AD Drug-Combination Solver — CSC612M Integrating Project

[![Course](https://img.shields.io/badge/course-CSC612M-blue)](docs/paper/611M_G6_ProjectProposal.pdf)
[![Python](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![C++](https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus&logoColor=white)](include/module.hpp)
[![AVX2](https://img.shields.io/badge/AVX2%20(NASM)-built-brightgreen)](docs/modules/sa-avx2.md)
[![CUDA](https://img.shields.io/badge/CUDA-exact%20%2B%20SA%20v1%2Fv2-76B900?logo=nvidia&logoColor=white)](docs/modules/sa-cuda.md)
[![CUDA--Q](https://img.shields.io/badge/CUDA--Q-QAOA%20built-brightgreen?logo=nvidia&logoColor=white)](docs/modules/qaoa-cudaq.md)
[![Build](https://img.shields.io/badge/build-CMake%20%2B%20uv-informational)](CMakeLists.txt)
[![Status](https://img.shields.io/badge/status-active%20development-yellow)](docs/overview.md#platforms-and-where-each-one-stands)
[![Last Commit](https://img.shields.io/github/last-commit/ImaginaryLogs/CSC612M-MSARCH-PAPER)](https://github.com/ImaginaryLogs/CSC612M-MSARCH-PAPER/commits)

Selects the best *k*-drug combination against an Alzheimer's-disease gene module, using network-proximity scoring (reward `w`, pairwise overlap penalty `P`) turned into a QUBO/Ising objective. The same objective is solved and benchmarked across four platforms: sequential C/C++, AVX2 assembly, CUDA, and CUDA-Q (QAOA on a GPU simulator, not quantum hardware). An independent judge re-scores every answer. Heuristic answers are compared with a reference: the exact optimum where one was computed, otherwise the best answer found by long annealing runs. Python orchestrates; the solvers are native extensions it calls through one typed boundary (`ModuleConfig` in, `RunResultsMessage` out) so nothing downstream has to know which backend produced a result.

Built for the CSC612M Computer Architecture integrating project (1st Term, SY 2026–2027).

## Start here

- [`docs/overview.md`](docs/overview.md) — what the pipeline does, stage by stage, and where each platform stands today
- [`docs/architecture.md`](docs/architecture.md) — file layout and where each piece of logic lives
- [`docs/modules/`](docs/modules) — one doc per `python/` module, plus [`sa-avx2.md`](docs/modules/sa-avx2.md) for the AVX2 assembly backend and its speedups and [`exact-avx2.md`](docs/modules/exact-avx2.md) for the AVX2 exact search
- [`docs/setup/cuda-q.md`](docs/setup/cuda-q.md) — installing CUDA-Q / `nvq++` (Arch Linux, Windows via WSL 2) for the `qaoa` platform
- [`docs/setup/run-on-another-machine.md`](docs/setup/run-on-another-machine.md) — exact commands to build, test and run every study on another (bigger-GPU) machine and send the results back
- API reference: run `doxygen` in the repository root (config in [`Doxyfile`](Doxyfile)) and open `docs/doxygen/html/index.html`. It covers the C/C++ headers and sources and the Python modules

## Running it

The whole project runs in WSL (Linux). In a WSL terminal, in the repository folder:

```sh
./run.sh
```

or from Windows PowerShell, in the same folder:

```powershell
wsl ./run.sh
```

It needs the build tools (`sudo apt-get install -y cmake ninja-build nasm g++`), `nvcc` and an NVIDIA GPU for the CUDA platforms (for an RTX 50-series GPU, CUDA 12.8 or newer compiles for it directly; with an older `nvcc` the build falls back to portable GPU code), and [CUDA-Q](docs/setup/cuda-q.md) for `qaoa`. The first build creates a Python environment in `~/.venvs/csc612m-ad-combo`; builds go in `build-linux/`. Neither touches the Windows `.venv\` and `build\` of `run.bat` in the same folder, so don't run `uv sync` or `uv run` there from WSL (they would rebuild `.venv`).

The menu's **P runs the whole test pipeline** for C, AVX2, CUDA and the quantum solver (where CUDA-Q is built): build, tests, the real data, cross-platform agreement, reference answers, speed with the proposal's timing method, time to answer, the quantum solver, peak memory, GPU counters and one report (the same as `./run.sh --pipeline quick` or `full`; see [`docs/modules/evaluation.md`](docs/modules/evaluation.md)). The other items are: scalar vs AVX2 (and CUDA) on a random problem, the real data, the speed benchmark, the tests, rebuild, and the quantum solver against exact search. `./run.sh <options>` passes options straight to `python/main.py`, and `./run.sh --py <script>` runs any project script.

On Windows without WSL, `run.bat` offers the same menu with a native build (everything except `qaoa`, which needs CUDA-Q).

## Documentation

### Final

[Read the paper (laptop GPU results, RTX 3050 Ti)](docs/paper/02_publication_manuscript/main.pdf) · [Read the paper (desktop results, RTX 5070 Ti)](docs/paper/03_publication_manuscript_rtx5070ti/main.pdf) · [Watch the recording](https://zoom.us/rec/share/l6IP6A1VcjH2gjfuaVU_qcqUhLexy677fn9Bx8SP7HhDXwfNpRyurPwMe0qU5XOT.tXLQMQzck8EB_sNf?startTime=1796066766000) (passcode: `9U3CB?Vd`) · [View the presentation slides](docs/presentation/CSC612M_Final_Project_Slides.pdf)

### Midterm milestone

[Watch the midterm milestone video](https://drive.google.com/file/d/1Q2t4tD4Glh2Z_xHcH0ZZbYz38IUtpz8q/view?usp=sharing) · [Read the Midterm Update](docs/paper/CSC612_Midterm_Update.pdf)

### Proposal

[Watch the proposal video](https://drive.google.com/file/d/1FQ-T5fcMrj9heX-RddqpMa3wIlaA1rqf/view) · [Read the original proposal](docs/paper/611M_G6_ProjectProposal.pdf)
