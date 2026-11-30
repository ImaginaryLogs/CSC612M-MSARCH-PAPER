#!/usr/bin/env bash
# Builds every native module on Linux, including WSL -- module_1 (exact_cpu), module_1_avx
# (AVX2 exact search, needs NASM), module_2 (scalar SA), module_2_avx (AVX2 SA, needs
# NASM), module_4_cuda (exact_cuda, cuda, cuda_v2; needs nvcc) and module_3_qaoa (qaoa,
# needs CUDA-Q) -- and copies them next to python/main.py so `import module_1` etc. work.
# ./run.sh calls this.
#
# The CMake build goes in build-linux/ and the Python environment in AD_VENV (default
# ~/.venvs/csc612m-ad-combo). Neither touches the build\ and .venv\ that run.bat makes
# on Windows, so one checkout (for example one under /mnt/c in WSL) can hold both. The
# environment gets the same packages as run.bat's first-time setup; creating it, or adding
# a missing package, downloads them from PyPI (AD_NO_INSTALL=1 stops instead).
#
# CUDA: the build uses the first nvcc that can compile for this GPU itself (CUDACXX is
# tried first). With only an older nvcc it builds portable code (PTX), which the driver
# compiles for the GPU when it runs.
#
# CUDA-Q's compiler nvq++ is needed for platform "qaoa" and this script stops if it is
# missing -- see docs/setup/cuda-q.md. Skip the check with --skip-cudaq or
# AD_SKIP_CUDAQ=1 to build only the other modules. AD_CUDAQ_TARGET=qpp-cpu builds the
# QAOA module for CPU simulation instead of the GPU (default: nvidia).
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

export PATH="$HOME/.local/bin:$PATH" # uv's usual place
[[ -d /usr/lib/wsl/lib ]] && export PATH="$PATH:/usr/lib/wsl/lib" # nvidia-smi in WSL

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

for tool in cmake ninja g++; do
  if ! command -v "$tool" >/dev/null; then
    echo "error: $tool is missing. Install the build tools: sudo apt-get install -y cmake ninja-build g++ nasm" >&2
    exit 1
  fi
done
command -v nasm >/dev/null || echo "note: nasm is missing, so platforms 'avx2' and 'exact_avx2' will not be built (sudo apt-get install nasm)" >&2

# --- the Python environment ----------------------------------------------------------
venv="${AD_VENV:-$HOME/.venvs/csc612m-ad-combo}"
python_exe="$venv/bin/python3"
# The packages run.bat installs on Windows (fonttools 4.69.0 shipped only cp311 wheels).
packages=(numpy pandas requests networkx pytest pybind11 matplotlib plotly scipy "fonttools>=4.50,<4.69")
have_packages() {
  [[ -x "$python_exe" ]] && "$python_exe" -c \
    'import numpy, pandas, requests, networkx, pytest, pybind11, matplotlib, plotly, scipy' 2>/dev/null
}
if ! have_packages; then
  if [[ "${AD_NO_INSTALL:-0}" == 1 ]]; then
    echo "error: $venv lacks some Python packages, and AD_NO_INSTALL=1 forbids downloading them" >&2
    exit 1
  fi
  echo "setting up $venv (downloads Python packages from PyPI) ..."
  if command -v uv >/dev/null; then
    [[ -x "$python_exe" ]] || uv venv --python "$(command -v python3)" "$venv"
    uv pip install --python "$python_exe" "${packages[@]}"
  else
    [[ -x "$python_exe" ]] || python3 -m venv "$venv"
    "$python_exe" -m pip install "${packages[@]}"
  fi
fi

# --- the CUDA compiler -----------------------------------------------------------------
cmake_args=(-S . -B build-linux -G "Ninja Multi-Config" -DPython_EXECUTABLE="$python_exe")
capability=""
if command -v nvidia-smi >/dev/null; then
  capability="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d '. ' || true)"
fi
if [[ "$capability" =~ ^[0-9]+$ ]]; then
  chosen=""
  # CUDACXX first, then every installed nvcc, newest version first.
  candidates=("${CUDACXX:-}")
  while IFS= read -r path; do candidates+=("$path"); done < <(
    { command -v nvcc || true
      ls -d /usr/lib/cuda*/bin/nvcc /usr/local/cuda*/bin/nvcc /opt/cuda/bin/nvcc 2>/dev/null || true
      dpkg -S '*/bin/nvcc' 2>/dev/null | sed 's/^.*: //' || true
    } | sort -u | while IFS= read -r c; do
      [[ -x "$c" ]] && echo "$("$c" --version 2>/dev/null | sed -n 's/.*release \([0-9.]*\).*/\1/p') $c"
    done | sort -rV | cut -d' ' -f2-)
  for candidate in "${candidates[@]}"; do
    [[ -n "$candidate" && -x "$candidate" ]] || continue
    if "$candidate" --list-gpu-code 2>/dev/null | grep -qx "sm_$capability"; then chosen="$candidate"; break; fi
  done
  if [[ -n "$chosen" ]]; then
    echo "CUDA: $chosen compiles for this GPU (sm_$capability)"
    cmake_args+=(-DCMAKE_CUDA_COMPILER="$chosen" -DCMAKE_CUDA_ARCHITECTURES=native)
  elif command -v nvcc >/dev/null; then
    virtual=$(( capability < 80 ? capability : 80 ))
    echo "CUDA: no installed nvcc knows sm_$capability; building PTX for compute_$virtual, compiled by the driver"
    cmake_args+=(-DCMAKE_CUDA_COMPILER="$(command -v nvcc)" -DCMAKE_CUDA_ARCHITECTURES="$virtual-virtual")
  fi
fi
# CMake refuses to switch compilers in place: clear the old configuration if it differs.
# The cache entry's type varies (FILEPATH, STRING, ...), so compare only the path.
if [[ -f build-linux/CMakeCache.txt ]]; then
  cached="$(sed -n 's/^CMAKE_CUDA_COMPILER:[A-Z]*=//p' build-linux/CMakeCache.txt)"
  for arg in "${cmake_args[@]}"; do
    if [[ "$arg" == -DCMAKE_CUDA_COMPILER=* && -n "$cached" && "$cached" != "${arg#*=}" ]]; then
      echo "reconfiguring build-linux/ for the new CUDA compiler"
      rm -rf build-linux/CMakeCache.txt build-linux/CMakeFiles
    fi
  done
fi

cmake "${cmake_args[@]}"
cmake --build build-linux --config Release

for name in module_1 module_1_avx module_2 module_2_avx module_4_cuda; do
  # "${name}.*" (with the dot) so that module_2 does not also match module_2_avx.
  native_module="$(find build-linux/Release -maxdepth 1 \( -name "${name}.*.so" -o -name "${name}.so" \) -print -quit)"
  if [[ -z "$native_module" ]]; then
    if [[ "$name" == module_2_avx || "$name" == module_1_avx ]]; then
      platform=avx2; [[ "$name" == module_1_avx ]] && platform=exact_avx2
      echo "note: $name was not built (it needs NASM); platform '$platform' is unavailable" >&2
      continue
    fi
    if [[ "$name" == module_4_cuda ]]; then
      echo "note: module_4_cuda was not built (no CUDA compiler found);" \
        "platforms 'exact_cuda', 'cuda' and 'cuda_v2' are unavailable" >&2
      continue
    fi
    echo "build succeeded but ${name} (.so) was not found under build-linux/Release/" >&2
    exit 1
  fi
  cp "$native_module" python/
  echo "done -- $(basename "$native_module") built into python/"
done

# module_3_qaoa (platform "qaoa"): a separate CMake project compiled by nvq++ (src/qaoa/CMakeLists.txt).
# Its .preload sidecar lists the CUDA-Q plugin libraries module_interface.py loads first.
if [[ "$skip_cudaq" != 1 ]]; then
  qaoa_source="$PWD/src/qaoa" qaoa_build="$PWD/build-cudaq"
  # nvq++ splits paths at spaces. For a checkout in such a folder, build through a link
  # without spaces, into a folder outside the checkout (one for each checkout).
  if [[ "$PWD" == *[[:space:]]* ]]; then
    work="${XDG_CACHE_HOME:-$HOME/.cache}/csc612m-ad-combo/$(printf '%s' "$PWD" | sha1sum | cut -c1-12)"
    if [[ "$work" == *[[:space:]]* ]]; then
      echo "error: nvq++ cannot use paths with spaces, and $work has one; set XDG_CACHE_HOME" >&2
      exit 1
    fi
    mkdir -p "$work"
    ln -sfn "$PWD" "$work/checkout"
    qaoa_source="$work/checkout/src/qaoa" qaoa_build="$work/build-cudaq"
    echo "note: nvq++ cannot use paths with spaces, so \"qaoa\" is built in $qaoa_build"
  fi
  cmake -S "$qaoa_source" -B "$qaoa_build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=nvq++ \
    -DPython_EXECUTABLE="$python_exe" -DAD_CUDAQ_TARGET="${AD_CUDAQ_TARGET:-nvidia}"
  # One job at a time: nvq++ first writes each object into the build folder, named after
  # the source, so parallel jobs take each other's objects (the module and its math test
  # compile the same sources for different targets).
  cmake --build "$qaoa_build" --parallel 1
  qaoa_module="$(find "$qaoa_build" -maxdepth 1 -name 'module_3_qaoa.*.so' -print -quit)"
  if [[ -z "$qaoa_module" ]]; then
    echo "build succeeded but module_3_qaoa (.so) was not found under $qaoa_build/" >&2
    exit 1
  fi
  cp "$qaoa_module" "$qaoa_build/module_3_qaoa.preload" python/
  echo "done -- $(basename "$qaoa_module") built into python/ (target ${AD_CUDAQ_TARGET:-nvidia})"
fi
