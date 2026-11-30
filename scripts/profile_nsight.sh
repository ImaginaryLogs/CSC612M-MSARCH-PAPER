#!/usr/bin/env bash
# Profiles the GPU simulated annealing (src/sa_cuda.cu) with Nsight Systems (timeline:
# copies vs kernels, launch overhead) and Nsight Compute (per-kernel: SM and memory
# throughput, occupancy, cache hit rates, warp stall reasons), using the standalone
# driver build/sa_cuda_bench so no Python appears in the profile.
#
#   scripts/profile_nsight.sh                 # both tools, default sizes
#   scripts/profile_nsight.sh --nsys-only
#   scripts/profile_nsight.sh --ncu-only
#   N=2048 CHAINS=4096 scripts/profile_nsight.sh
#
# Outputs (docs/profiling/):
#   sa_cuda_nsys.nsys-rep, sa_cuda_nsys_stats.txt   Nsight Systems report + summary
#   sa_cuda_ncu.ncu-rep, sa_cuda_ncu.csv            Nsight Compute report + raw metrics
#   nsight_summary.md                               key metrics per kernel, for the paper
#
# Needs the tools (Arch: `sudo pacman -S nsight-systems nsight-compute`, or NVIDIA's
# installers; they may live in /opt/nvidia/nsight-*). Nsight Compute reads GPU performance
# counters, which Linux drivers restrict to root by default (ERR_NVGPUCTRPERM): run this
# script with sudo, or allow it once with
#   echo 'options nvidia NVreg_RestrictProfilingToAdminUsers=0' | sudo tee /etc/modprobe.d/nvidia-prof.conf
# and reboot.
set -euo pipefail
cd "$(dirname "$0")/.."

mode=both
for arg in "$@"; do
  case "$arg" in
    --nsys-only) mode=nsys ;;
    --ncu-only) mode=ncu ;;
    -h|--help) sed -n '2,24p' "$0"; exit 0 ;;
    *) echo "unknown option: $arg (try --help)" >&2; exit 2 ;;
  esac
done

N="${N:-1024}"
K="${K:-5}"
CHAINS="${CHAINS:-4096}"
SWEEPS="${SWEEPS:-10}"
# Nsight Compute replays each kernel once per metric pass, so it gets a smaller run.
NCU_CHAINS="${NCU_CHAINS:-1024}"
NCU_SWEEPS="${NCU_SWEEPS:-2}"

bench=build/sa_cuda_bench
if [[ ! -x "$bench" ]]; then
  echo "error: $bench not built -- run scripts/build_native.sh (needs nvcc)" >&2
  exit 1
fi

find_tool() {
  local name="$1"
  command -v "$name" 2>/dev/null && return 0
  local hit
  hit="$(ls -1d /opt/nvidia/nsight-*/"$name" /opt/nvidia/nsight-*/*/"$name" /opt/nvidia/nsight-*/*/*/"$name" \
         /opt/cuda/bin/"$name" /usr/local/cuda/bin/"$name" 2>/dev/null | sort -V | tail -1 || true)"
  [[ -n "$hit" ]] && echo "$hit"
}

out=docs/profiling
mkdir -p "$out"

if [[ "$mode" != ncu ]]; then
  nsys_bin="$(find_tool nsys || true)"
  if [[ -z "$nsys_bin" ]]; then
    echo "error: nsys (Nsight Systems) not found; see the top of this script" >&2
    exit 1
  fi
  echo "== Nsight Systems: n=$N k=$K chains=$CHAINS sweeps=$SWEEPS, v1 and v2"
  "$nsys_bin" profile --force-overwrite=true --trace=cuda,osrt --sample=none \
    -o "$out/sa_cuda_nsys" \
    "$bench" --version both --n "$N" --k "$K" --chains "$CHAINS" --sweeps "$SWEEPS" --repeat 2
  "$nsys_bin" stats --force-export=true --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_api_sum \
    "$out/sa_cuda_nsys.nsys-rep" | tee "$out/sa_cuda_nsys_stats.txt"
fi

if [[ "$mode" != nsys ]]; then
  ncu_bin="$(find_tool ncu || true)"
  if [[ -z "$ncu_bin" ]]; then
    echo "error: ncu (Nsight Compute) not found; see the top of this script" >&2
    exit 1
  fi
  echo "== Nsight Compute: n=$N k=$K chains=$NCU_CHAINS sweeps=$NCU_SWEEPS, one launch per kernel"
  "$ncu_bin" --force-overwrite --target-processes all \
    --kernel-name regex:'sa_v[12]_kernel' --launch-count 2 \
    --section SpeedOfLight --section MemoryWorkloadAnalysis --section Occupancy \
    --section LaunchStats --section WarpStateStats --section SchedulerStats --section ComputeWorkloadAnalysis \
    -o "$out/sa_cuda_ncu" \
    "$bench" --version both --n "$N" --k "$K" --chains "$NCU_CHAINS" --sweeps "$NCU_SWEEPS" --repeat 1
  "$ncu_bin" --import "$out/sa_cuda_ncu.ncu-rep" --csv --page raw > "$out/sa_cuda_ncu.csv"
  uv run python python/nsight_summary.py "$out/sa_cuda_ncu.csv" "$out/nsight_summary.md" \
    --config "n=$N, k=$K, chains=$NCU_CHAINS, sweeps=$NCU_SWEEPS"
fi
echo "done -- reports in $out/"
