#!/usr/bin/env bash
# Builds the native pybind11 extension(s) under src/ (module_1, the exact_cpu
# brute-force oracle; module_2, the scalar SA; module_2_avx, the AVX2 SA; module_4_cuda,
# the exact_cuda GPU search and the cuda / cuda_warp GPU SA, when nvcc is found) and drops the
# compiled modules next to python/main.py so `import module_1` etc. work for
# `uv run python/main.py`.
#
# module_2_avx is Windows x64 only and needs NASM (https://www.nasm.us). Elsewhere, or
# without NASM, CMake skips it and platform "avx2" reports that it is not built.
#
# Works on Linux/macOS (.so, .venv/bin) and on Windows from Git Bash (.pyd,
# .venv/Scripts; any CMake generator, including Visual Studio's multi-config one).
#
# Also checks for CUDA-Q's compiler nvq++ (needed by the "qaoa" platform) and stops if
# it is missing -- see docs/setup/cuda-q.md. Skip the check with --skip-cudaq or
# AD_SKIP_CUDAQ=1 to build only the other modules. AD_CUDAQ_TARGET=qpp-cpu builds the
# QAOA module for CPU simulation instead of the GPU (default: nvidia).
#
# Not yet wired into `uv sync` -- see pyproject.toml's top comment for the
# scikit-build-core plan that would make that automatic.
set -euo pipefail
cd "$(dirname "$0")/.."

skip_cudaq="${AD_SKIP_CUDAQ:-0}"
for arg in "$@"; do
  case "$arg" in
    --skip-cudaq) skip_cudaq=1 ;;
    -h|--help)
      echo "usage: scripts/build_native.sh [--skip-cudaq]"
      echo "  --skip-cudaq  don't require nvq++ (CUDA-Q); same as AD_SKIP_CUDAQ=1"
      exit 0 ;;
    *) echo "unknown option: $arg (try --help)" >&2; exit 2 ;;
  esac
done

if [[ "$skip_cudaq" == 1 ]]; then
  echo "note: skipping the CUDA-Q check; platform 'qaoa' will be unavailable" >&2
else
  # set_env.sh puts nvq++ on PATH; source it so builds work without a shell profile edit.
  cudaq_env="${CUDAQ_INSTALL_PATH:-/opt/nvidia/cudaq}/set_env.sh"
  if ! command -v nvq++ >/dev/null && [[ -f "$cudaq_env" ]]; then
    set +u; . "$cudaq_env"; set -u
  fi
  if ! command -v nvq++ >/dev/null; then
    echo "error: nvq++ (CUDA-Q) not found -- needed for platform 'qaoa'." >&2
    echo "  install it: docs/setup/cuda-q.md" >&2
    echo "  or build without it: scripts/build_native.sh --skip-cudaq (or AD_SKIP_CUDAQ=1)" >&2
    exit 1
  fi
  echo "found $(nvq++ --version 2>/dev/null | head -1) at $(command -v nvq++)"
fi

uv sync --group dev
python_exe="$(pwd)/.venv/bin/python3"
if [[ ! -x "$python_exe" ]]; then
  python_exe="$(pwd)/.venv/Scripts/python.exe" # Windows venv layout
fi
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE="$python_exe"
cmake --build build -j --config Release

for name in module_1 module_2 module_2_avx module_4_cuda; do
  # "${name}.*" (with the dot) so that module_2 does not also match module_2_avx.
  native_module="$(find build -maxdepth 2 \( -name "${name}.*.so" -o -name "${name}.so" \
    -o -name "${name}.*.pyd" -o -name "${name}.pyd" \) -print -quit)"
  if [[ -z "$native_module" ]]; then
    if [[ "$name" == module_2_avx ]]; then
      echo "note: module_2_avx was not built (it needs Windows x64 and NASM);" \
        "platform 'avx2' is unavailable" >&2
      continue
    fi
    if [[ "$name" == module_4_cuda ]]; then
      echo "note: module_4_cuda was not built (no CUDA compiler found);" \
        "platforms 'exact_cuda', 'cuda' and 'cuda_warp' are unavailable" >&2
      continue
    fi
    echo "build succeeded but ${name} (.so/.pyd) was not found under build/" >&2
    exit 1
  fi
  cp "$native_module" python/
  echo "done -- $(basename "$native_module") built into python/"
done

# module_3_qaoa (platform "qaoa"): a separate CMake project compiled by nvq++ (src/qaoa/CMakeLists.txt).
# Its .preload sidecar lists the CUDA-Q plugin libraries module_interface.py loads first.
if [[ "$skip_cudaq" != 1 ]]; then
  cmake -S src/qaoa -B build-cudaq -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=nvq++ \
    -DPython_EXECUTABLE="$python_exe" -DAD_CUDAQ_TARGET="${AD_CUDAQ_TARGET:-nvidia}"
  cmake --build build-cudaq -j
  qaoa_module="$(find build-cudaq -maxdepth 1 -name 'module_3_qaoa.*.so' -print -quit)"
  if [[ -z "$qaoa_module" ]]; then
    echo "build succeeded but module_3_qaoa (.so) was not found under build-cudaq/" >&2
    exit 1
  fi
  cp "$qaoa_module" build-cudaq/module_3_qaoa.preload python/
  echo "done -- $(basename "$qaoa_module") built into python/ (target ${AD_CUDAQ_TARGET:-nvidia})"
fi
