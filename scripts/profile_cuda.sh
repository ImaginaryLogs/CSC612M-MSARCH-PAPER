#!/usr/bin/env bash
# Profiles CUDA simulated annealing v1, v2 and v2 lane-0 with NVIDIA Nsight, on Linux and
# in WSL. The Linux twin of scripts/profile_cuda.ps1: the same runs and file names.
#
#   scripts/profile_cuda.sh nsys     Nsight Systems: a timeline of one whole solve per
#                                    size and kernel, then summary.csv (kernel time, gaps
#                                    between launches, copies, kernel resources).
#   scripts/profile_cuda.sh ncu      Nsight Compute: GPU hardware counters for one launch
#                                    early in the run and one late, as .ncu-rep and .csv
#                                    (read by python/evaluate.py), plus nsight_summary.md
#                                    (one row per report, with the top warp stall reasons).
#
# Options:
#   --n N --chains C   profile one size of your own (v1 and v2) instead of the built-in
#                      list, into its own folder (chains default to 4096)
#   --summary-only     ncu: only rebuild nsight_summary.md from the reports already there
#   --bench FILE       default: build-linux/Release/sa_cuda_bench
#   --out DIR          default: build-linux/profiles/<tool>
#
# Needs a build with CUDA (./run.sh makes it) and Nsight versions that know this GPU
# (the ones in Ubuntu's nvidia-cuda-toolkit are older than the RTX 50 series). Reading
# GPU counters needs permission: on Linux run with sudo, or set
# NVreg_RestrictProfilingToAdminUsers=0; in WSL, Windows' NVIDIA Control Panel has to
# allow all users to access the GPU performance counters (Developer settings).
# Close other GPU-heavy programs first. Results and how to read them:
# docs/modules/sa-cuda.md.
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"

usage() { sed -n '2,/^set -euo/p' "$0" | sed '$d; s/^# \{0,1\}//'; }

tool="" n="" chains=4096 summary_only=0 bench="" out=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    nsys|ncu) tool="$1" ;;
    --n) n="$2"; shift ;;
    --chains) chains="$2"; shift ;;
    --summary-only) summary_only=1 ;;
    --bench) bench="$2"; shift ;;
    --out) out="$2"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1 (try --help)" >&2; exit 2 ;;
  esac
  shift
done
if [[ -z "$tool" ]]; then usage; exit 2; fi
if [[ "$summary_only" == 1 && "$tool" != ncu ]]; then echo "--summary-only goes with ncu" >&2; exit 2; fi

bench="${bench:-$repo/build-linux/Release/sa_cuda_bench}"
# A size of your own gets its own folder, so it never overwrites the standard reports.
out="${out:-$repo/build-linux/profiles/$tool${n:+/n${n}_c$chains}}"
if [[ "$summary_only" == 0 && ! -x "$bench" ]]; then
  echo "error: no benchmark at $bench; build with ./run.sh first" >&2; exit 1
fi
mkdir -p "$out"

# The newest nsys or ncu: the one on PATH, or any installed with a CUDA toolkit or under /opt.
find_tool() {
  local name="$1" best="" best_version="" candidate version
  for candidate in "$(command -v "$name" || true)" /usr/lib/cuda*/bin/"$name" /usr/local/cuda*/bin/"$name" \
                   /opt/nvidia/nsight*/"$name" /opt/nvidia/nsight*/*/"$name" /opt/nvidia/nsight*/*/*/"$name"; do
    [[ -n "$candidate" && -x "$candidate" ]] || continue
    version="$("$candidate" --version 2>/dev/null | grep -oE '[0-9]{4}\.[0-9]+(\.[0-9]+)*' | head -1)"
    if [[ -z "$best" || "$(printf '%s\n%s\n' "$best_version" "$version" | sort -V | tail -1)" == "$version" ]]; then
      best="$candidate"; best_version="$version"
    fi
  done
  if [[ -z "$best" ]]; then echo "error: $name (Nsight) is not installed" >&2; return 1; fi
  echo "$best"
}

# A report's raw page (every metric) as <report>_raw.csv, for nsight_summary.py.
# Converting a saved report needs no special rights.
export_raw() { "$1" --import "$2.ncu-rep" --csv --page raw | grep '^"' > "$2_raw.csv"; }

write_summary() {
  python3 "$repo/python/nsight_summary.py" "$@" "$out/nsight_summary.md" \
    --config "$# launches, one row per report"
}

if [[ "$summary_only" == 1 ]]; then
  # Only the raw pages are written: the .csv files evaluate.py reads keep their dates.
  ncu="$(find_tool ncu)"
  raw=()
  for report in "$out"/*.ncu-rep; do
    [[ -e "$report" ]] || { echo "error: no .ncu-rep reports in $out; run 'ncu' first" >&2; exit 1; }
    export_raw "$ncu" "${report%.ncu-rep}"; raw+=("${report%.ncu-rep}_raw.csv")
  done
  write_summary "${raw[@]}"
  exit 0
fi

if [[ "$tool" == nsys ]]; then
  nsys="$(find_tool nsys)"
  echo "using $nsys"
  # n chains kernels. n = 64 with 16,384 chains is where v1 beats v2 lane-0.
  runs=("64 16384 v1 v2 lane0" "256 4096 v1 v2 lane0" "1024 4096 v1 v2" "2048 4096 v1 v2 lane0"
        "4096 4096 v1 v2" "8192 4096 v1 v2")
  [[ -n "$n" ]] && runs=("$n $chains v1 v2")
  : > "$out/summary.csv"
  for run in "${runs[@]}"; do
    read -r size count kernels <<< "$run"
    for kernel in $kernels; do
      name="${kernel}_n${size}"; report="$out/$name"
      single=(--single "$kernel" --n "$size" --chains "$count")
      # Speed and accept rate come from a run without the profiler (tracing adds overhead).
      line="$("$bench" "${single[@]}" | grep -m1 '^single ')" || { echo "$name failed" >&2; exit 1; }
      "$nsys" profile --trace=cuda --sample=none --cpuctxsw=none --force-overwrite=true \
        -o "$report" "$bench" "${single[@]}" > "$report.log" 2>&1 || { cat "$report.log" >&2; exit 1; }
      "$nsys" stats --report cuda_gpu_trace --format csv --force-export=true --force-overwrite=true \
        --output "$report" "$report.nsys-rep" >> "$report.log" 2>&1
      python3 - "$line" "${report}_cuda_gpu_trace.csv" "$kernel" "$size" "$count" "$out/summary.csv" <<'PY'
import csv, re, sys
line, trace, kernel, n, chains, summary = sys.argv[1:7]
info = dict(pair.split("=", 1) for pair in line[len("single "):].split())
rows = list(csv.DictReader(open(trace, newline="", encoding="utf-8")))
def number(row, name):
    return float(row.get(name) or 0)
launches = sorted((r for r in rows if re.search(r"sa2?_run_kernel", r["Name"])), key=lambda r: number(r, "Start (ns)"))
busy = sum(number(r, "Duration (ns)") for r in launches)
first, last = launches[0], launches[-1]
span = number(last, "Start (ns)") + number(last, "Duration (ns)") - number(first, "Start (ns)")
setup = sum(number(r, "Duration (ns)") for r in rows if re.search(r"sa2?_init_kernel", r["Name"]))
copies = sum(number(r, "Duration (ns)") for r in rows if re.search(r"memcpy|memset", r["Name"]))
out = dict(kernel=kernel, n=n, chains=chains, msteps_per_s=info.get("msteps_per_s_kernel"),
           accept_rate=info.get("accept_rate"), update_global_gb_per_s=info.get("update_global_gb_per_s"),
           launches=len(launches), run_kernel_ms=f"{busy / 1e6:.1f}",
           longest_launch_ms=f"{max(number(r, 'Duration (ns)') for r in launches) / 1e6:.1f}",
           gaps_ms=f"{(span - busy) / 1e6:.2f}", gaps_pct=f"{100 * (span - busy) / span:.2f}",
           setup_kernel_ms=f"{setup / 1e6:.2f}", copies_ms=f"{copies / 1e6:.2f}",
           blocks=last.get("GrdX"), threads_per_block=last.get("BlkX"), registers_per_thread=last.get("Reg/Trd"),
           chains_per_block=info.get("chains_per_block"), shared_bytes_per_block=info.get("shared_bytes_per_block"))
new = open(summary, encoding="utf-8").read() == ""
with open(summary, "a", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(out))
    if new:
        writer.writeheader()
    writer.writerow(out)
print(f"{kernel}_n{n:<8} {out['msteps_per_s']:>10} Msteps/s  {len(launches):3d} launches  gaps {out['gaps_pct']:>6}%")
PY
    done
  done
  echo "Reports and summary.csv are in $out (open a .nsys-rep in the Nsight Systems app)."
  exit 0
fi

# --- Nsight Compute ------------------------------------------------------------------
ncu="$(find_tool ncu)"
echo "using $ncu"
# n chains launch_size (proposals per chain, about 5-20 ms of GPU time) kernels.
runs=("64 16384 1024 v1 v2 lane0" "256 4096 1024 v1 v2 lane0" "2048 4096 256 v1 v2" "8192 4096 64 v1 v2")
if [[ -n "$n" ]]; then
  if   (( n <= 512 ));  then steps=1024
  elif (( n <= 2048 )); then steps=256
  else steps=64; fi
  runs=("$n $chains $steps v1 v2")
fi
sections=(LaunchStats Occupancy SpeedOfLight WarpStateStats ComputeWorkloadAnalysis MemoryWorkloadAnalysis)
raw=()
for run in "${runs[@]}"; do
  read -r size count cap kernels <<< "$run"
  # As sa_cuda_bench: max(20, 25600 / n) sweeps of n proposals.
  sweeps=$(( 25600 / size > 20 ? 25600 / size : 20 ))
  total=$(( sweeps * size ))
  for phase in early late; do
    # Where in the run the profiled launch starts. With --launch-steps X the launches
    # are 16, 64, 256, ... capped at X.
    percent=$([[ $phase == early ]] && echo 10 || echo 85)
    skip=0; start=0; length=16
    while (( start * 100 < percent * total )); do
      start=$(( start + length )); length=$(( 4 * length < cap ? 4 * length : cap )); skip=$(( skip + 1 ))
    done
    for kernel in $kernels; do
      name="${kernel}_n${size}_${phase}"; report="$out/$name"
      echo "$name (launch $skip, proposals $start to $(( start + length - 1 )) of $total per chain)"
      arguments=(--kernel-name 'regex:sa2?_run_kernel' --launch-skip "$skip" --launch-count 1 --kill yes
                 --force-overwrite -o "$report")
      for section in "${sections[@]}"; do arguments+=(--section "$section"); done
      text="$("$ncu" "${arguments[@]}" "$bench" --single "$kernel" --n "$size" --chains "$count" \
              --launch-steps "$cap" 2>&1 || true)"
      if grep -q ERR_NVGPUCTRPERM <<< "$text"; then
        echo "error: no access to the GPU performance counters (see this script's header)" >&2; exit 1
      fi
      if [[ ! -f "$report.ncu-rep" ]]; then echo "$text" >&2; echo "error: $name produced no report" >&2; exit 1; fi
      "$ncu" --import "$report.ncu-rep" --csv --page details | grep '^"' > "$report.csv"
      export_raw "$ncu" "$report"; raw+=("${report}_raw.csv")
    done
  done
done
write_summary "${raw[@]}"
echo "Reports (.ncu-rep for the Nsight Compute app, .csv and nsight_summary.md) are in $out"
