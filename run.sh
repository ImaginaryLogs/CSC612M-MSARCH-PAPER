#!/usr/bin/env bash
# run.sh -- the whole project in WSL (or any Linux): the twin of run.bat.
#
#   ./run.sh                      a menu: the whole test pipeline (P), compare the
#                                 solvers, real data, benchmark, tests, rebuild, and
#                                 the quantum solver against exact search
#   ./run.sh --pipeline           the whole pipeline without the menu: build, tests, real
#   ./run.sh --pipeline full      data, agreement, reference answers, speed with the
#                                 proposal's timing method, time to answer, the quantum
#                                 solver, peak memory, GPU counters and a report
#                                 (docs/modules/evaluation.md). "quick" (the default)
#                                 takes about 7 minutes, "full" about 45. Exits with 1
#                                 if a stage failed. Add --nsight to collect new GPU
#                                 counters with Nsight Compute first.
#   ./run.sh <main.py options>    passes the options straight to python/main.py, e.g.
#       ./run.sh --synthetic 1000 --platforms scalar avx2 --k 5 --t0 2.0 --t1 0.02
#   ./run.sh --py <script> ...    runs a project script with the project's Python, e.g.
#       ./run.sh --py python/bench_cuda_sa.py --quick --out data/mine
#   ./run.sh --build              only builds
#   --skip-cudaq                  leaves the quantum module ("qaoa") out of the build;
#                                 without CUDA-Q installed it is left out anyway
#
# From Windows PowerShell, in this folder:   wsl ./run.sh
#
# First-time setup needs the build tools (sudo apt-get install -y cmake ninja-build nasm
# g++) and, for the CUDA platforms, nvcc and an NVIDIA GPU; for "qaoa", CUDA-Q
# (docs/setup/cuda-q.md). scripts/build_native.sh creates the Python environment in
# ~/.venvs/csc612m-ad-combo and builds into build-linux/, so run.bat's Windows .venv\ and
# build\ in the same folder are left alone.
set -uo pipefail
cd "$(dirname "$0")"

export PATH="$HOME/.local/bin:$PATH"
[[ -d /usr/lib/wsl/lib ]] && export PATH="$PATH:/usr/lib/wsl/lib"
venv="${AD_VENV:-$HOME/.venvs/csc612m-ad-combo}"
py="$venv/bin/python3"

usage() { sed -n '2,/^set -uo/p' "$0" | sed '$d; s/^# \{0,1\}//'; }
interactive() { [[ -t 0 ]]; }

pipeline_mode="" nsight=0 build_only=0 skip_cudaq="${AD_SKIP_CUDAQ:-0}"
args=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --pipeline)
      pipeline_mode=quick
      if [[ "${2:-}" == quick || "${2:-}" == full ]]; then pipeline_mode="$2"; shift; fi ;;
    --nsight) nsight=1 ;;
    --skip-cudaq) skip_cudaq=1 ;;
    --build) build_only=1 ;;
    --py) shift; [[ -x "$py" ]] || { echo "run ./run.sh --build first" >&2; exit 1; }; exec "$py" "$@" ;;
    -h|--help) usage; exit 0 ;;
    *) args+=("$1") ;;
  esac
  shift
done

have_cudaq() { command -v nvq++ >/dev/null || [[ -x /opt/nvidia/cudaq/bin/nvq++ ]]; }
built() { compgen -G 'python/module_2.*.so' >/dev/null; }

ask() { # ask "question" -> 0 for yes (the default). Without a terminal the answer is no.
  interactive || return 1
  local answer; read -r -p "$1 [Y/n]: " answer || return 1
  [[ -z "$answer" || "$answer" == [Yy]* ]]
}

build() {
  local flags=()
  if [[ "$skip_cudaq" == 1 ]]; then
    flags+=(--skip-cudaq)
  elif ! have_cudaq; then
    echo "note: CUDA-Q (nvq++) is not installed, so platform \"qaoa\" is left out (docs/setup/cuda-q.md)"
    flags+=(--skip-cudaq)
  fi
  if [[ ! -x "$py" ]] && ! ask "Set up the Python environment in $venv now? This downloads Python packages"; then
    echo "The Python environment $venv is not set up yet; run ./run.sh in a terminal to set it up." >&2
    return 1
  fi
  bash scripts/build_native.sh ${flags[@]+"${flags[@]}"}
}

pipeline() {
  echo
  echo "Close other programs now, so the timings are clean."
  echo
  echo "=== Building (only what changed) ==="
  build || return 1
  local flags=(--mode "$1" --build-dir build-linux --ctest "$(command -v ctest)")
  [[ "$nsight" == 1 ]] && flags+=(--nsight)
  "$py" python/evaluate.py "${flags[@]}"
  local result=$?
  echo
  echo "The latest $1 report: data/evaluation/latest-$1.md"
  return $result
}

if [[ "$build_only" == 1 ]]; then build; exit $?; fi
if [[ -n "$pipeline_mode" ]]; then pipeline "$pipeline_mode"; exit $?; fi
if ! built || [[ ! -x "$py" ]]; then
  if ask "The solvers are not built yet. Build them now?"; then build || exit 1
  else echo "Build them with: ./run.sh --build" >&2; exit 1; fi
fi
if [[ ${#args[@]} -gt 0 ]]; then exec "$py" python/main.py "${args[@]}"; fi

pause() { echo; read -r -p "Press Enter to go back to the menu " _ || exit 0; }

while true; do
  clear 2>/dev/null || true
  cat <<'MENU'
AD drug-combination solver (WSL / Linux)

  P  Run the whole test pipeline, start to finish: C, AVX2, CUDA and quantum  (start here)

  1  Compare scalar vs AVX2 (and CUDA v1/v2, if built) on a random problem
  2  Run on the real Alzheimer's data (downloads it the first time)
  3  Speed benchmark tables
  4  Run all tests
  5  Rebuild (after changing C, assembly, CUDA or quantum code)
  6  Quantum solver (QAOA) against exact search on a random problem
  Q  Quit

MENU
  read -r -p "Choose P, 1-6 or Q: " choice || exit 0
  case "$choice" in
    [Pp])
      echo
      echo "The whole pipeline: build, unit tests, the real AD data, cross-platform agreement,"
      echo "reference answers, exact search, speed (2 warm-ups + 10 runs, median and spread),"
      echo "time to answer, the quantum solver (if built), peak memory, GPU hardware counters,"
      echo "and one report."
      echo
      echo "  1  Quick: 128 and 512 drugs, picking 3, 5 and 8. About 7 minutes."
      echo "  2  Full: the proposal's sizes, 128 to 2048 drugs. About 45 minutes."
      echo
      read -r -p "Choose 1 or 2 [1]: " pick || exit 0
      pipeline "$([[ "$pick" == 2 ]] && echo full || echo quick)"; pause ;;
    1)
      echo
      read -r -p "Number of drugs [512]: " n || exit 0
      read -r -p "Drugs to pick [5]: " k || exit 0
      platforms=(scalar); compgen -G 'python/module_2_avx.*.so' >/dev/null && platforms+=(avx2)
      if compgen -G 'python/module_4_cuda.*.so' >/dev/null; then
        # The GPU runs every chain at once, so give it many; each CPU runs them one by one.
        read -r -p "Chains [1024]: " chains || exit 0
        echo
        "$py" python/main.py --synthetic "${n:-512}" --platforms "${platforms[@]}" cuda cuda_v2 \
          --k "${k:-5}" --chains "${chains:-1024}" --sweeps 200 --t0 2.0 --t1 0.02
      else
        echo
        "$py" python/main.py --synthetic "${n:-512}" --platforms "${platforms[@]}" --k "${k:-5}" --t0 2.0 --t1 0.02
      fi
      pause ;;
    2)
      echo
      platforms=(exact_cpu scalar); compgen -G 'python/module_2_avx.*.so' >/dev/null && platforms+=(avx2)
      compgen -G 'python/module_3_qaoa.*.so' >/dev/null && platforms+=(qaoa)
      "$py" python/main.py --platforms "${platforms[@]}" --k 2 --t0 2.0 --t1 0.02
      pause ;;
    3)
      if [[ ! -x build-linux/Release/sa_cuda_bench && ! -x build-linux/Release/sa_bench ]]; then
        echo "Nothing to benchmark is built yet: choose 5 first."
      else
        [[ -x build-linux/Release/sa_bench ]] && { echo; build-linux/Release/sa_bench --quick; }
        [[ -x build-linux/Release/sa_cuda_bench ]] && { echo; build-linux/Release/sa_cuda_bench --quick; }
      fi
      pause ;;
    4)
      echo
      ctest --test-dir build-linux -C Release
      "$py" -m pytest tests -q -p no:cacheprovider
      pause ;;
    5)
      echo
      build && { echo; echo "Built, and the modules are copied into python/."; }
      pause ;;
    6)
      echo
      if ! compgen -G 'python/module_3_qaoa.*.so' >/dev/null; then
        echo "The quantum solver is not built: install CUDA-Q (docs/setup/cuda-q.md), then choose 5."
      else
        read -r -p "Number of drugs, 4 to 22 (one qubit each) [16]: " n || exit 0
        read -r -p "Drugs to pick [3]: " k || exit 0
        n="${n:-16}" k="${k:-3}"
        if [[ "$n" =~ ^[0-9]+$ && "$k" =~ ^[0-9]+$ ]] && (( n >= 4 && n <= 22 && k >= 1 && k < n )); then
          echo
          echo "XY circuit (every sample picks exactly $k drugs), simulated on the GPU."
          "$py" python/main.py --synthetic "$n" --platforms exact_cpu qaoa --k "$k" --qaoa-ansatz xy
        else
          echo "Choose 4 to 22 drugs, picking at least 1 and fewer than all of them."
        fi
      fi
      pause ;;
    [Qq]) exit 0 ;;
  esac
done
