"""!
@brief Condenses an Nsight Compute raw CSV export (`ncu --import r.ncu-rep --csv --page raw`)
       into the per-kernel table the paper uses: duration, SM and memory throughput, achieved
       occupancy, cache hit rates, DRAM bandwidth, and the top warp stall reasons.

    uv run python/nsight_summary.py docs/profiling/sa_cuda_ncu.csv docs/profiling/nsight_summary.md

Called by scripts/profile_nsight.sh. Metric names follow Nsight Compute 2023+; a metric the
installed version does not report is shown as "--".
@see docs/modules/cuda-sa.md
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

## (column label, ncu metric name, unit shown)
METRICS = [
    ("duration", "gpu__time_duration.sum", "ms"),
    ("SM throughput", "sm__throughput.avg.pct_of_peak_sustained_elapsed", "%"),
    ("memory throughput", "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed", "%"),
    ("DRAM bandwidth", "dram__bytes.sum.per_second", "GB/s"),
    ("achieved occupancy", "sm__warps_active.avg.pct_of_peak_sustained_active", "%"),
    ("theoretical occupancy", "sm__maximum_warps_per_active_cycle_pct", "%"),
    ("L1 hit rate", "l1tex__t_sector_hit_rate.pct", "%"),
    ("L2 hit rate", "lts__t_sector_hit_rate.pct", "%"),
    ("registers/thread", "launch__registers_per_thread", ""),
    ("shared mem/block", "launch__shared_mem_per_block_dynamic", "B"),
    ("IPC", "sm__inst_executed.avg.per_cycle_active", ""),
    ("branch efficiency", "smsp__sass_average_branch_targets_threads_uniform.pct", "%"),
]
## Warp stall reasons (cycles per issued instruction), reported as the top three.
STALL_PREFIX = "smsp__average_warp_latency_issue_stalled_"
STALL_ALT_PREFIX = "smsp__pcsamp_warps_issue_stalled_"


def _num(text: str) -> float | None:
    try:
        return float(text.replace(",", ""))
    except (TypeError, ValueError):
        return None


def _convert(value: float, unit_in: str, unit_out: str) -> float:
    scale = {("nsecond", "ms"): 1e-6, ("usecond", "ms"): 1e-3, ("msecond", "ms"): 1.0,
             ("byte/second", "GB/s"): 1e-9, ("Kbyte/second", "GB/s"): 1e-6,
             ("Mbyte/second", "GB/s"): 1e-3, ("Gbyte/second", "GB/s"): 1.0,
             ("Tbyte/second", "GB/s"): 1e3, ("Kbyte", "B"): 1e3, ("byte", "B"): 1.0}
    return value * scale.get((unit_in, unit_out), 1.0)


def summarize(csv_path: Path) -> list[dict]:
    """!@brief One dict per profiled kernel launch: name plus every metric in METRICS."""
    with csv_path.open(newline="") as f:
        rows = list(csv.reader(f))
    header, units, data = rows[0], rows[1], rows[2:]
    col = {name: i for i, name in enumerate(header)}
    out = []
    for r in data:
        if len(r) != len(header):
            continue
        entry = {"kernel": r[col.get("Kernel Name", 0)].split("(")[0]}
        for label, metric, unit in METRICS:
            i = col.get(metric)
            v = _num(r[i]) if i is not None else None
            entry[label] = None if v is None else _convert(v, units[i], unit)
        stalls = []
        for name, i in col.items():
            if name.startswith(STALL_PREFIX) or name.startswith(STALL_ALT_PREFIX):
                v = _num(r[i])
                if v:
                    reason = name.split("stalled_")[1].split(".")[0]
                    stalls.append((v, reason))
        entry["top stalls"] = ", ".join(f"{reason} {v:.1f}" for v, reason in sorted(stalls, reverse=True)[:3])
        out.append(entry)
    return out


def to_markdown(entries: list[dict], config: str) -> str:
    labels = ["kernel"] + [m[0] for m in METRICS] + ["top stalls"]
    units = {m[0]: m[2] for m in METRICS}
    lines = ["# Nsight Compute summary: GPU simulated annealing\n",
             f"Configuration: {config}. Source: `docs/profiling/sa_cuda_ncu.ncu-rep` "
             "(open in the Nsight Compute GUI for source-level detail; built with -lineinfo).\n",
             "| " + " | ".join(f"{l} ({units[l]})" if units.get(l) else l for l in labels) + " |",
             "|" + "---|" * len(labels)]
    for e in entries:
        cells = []
        for l in labels:
            v = e.get(l)
            cells.append("--" if v is None or v == "" else (f"{v:.3g}" if isinstance(v, float) else str(v)))
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("\nStall reasons are average cycles per issued instruction (higher = more time waiting). "
                  "`long_scoreboard` = waiting on global/local memory, `barrier`/`membar` = __syncwarp, "
                  "`math_pipe_throttle` = ALU busy.")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="Summarize an Nsight Compute raw CSV export.")
    ap.add_argument("csv", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--config", default="")
    args = ap.parse_args()
    entries = summarize(args.csv)
    args.out.write_text(to_markdown(entries, args.config))
    print(f"wrote {args.out} ({len(entries)} kernel launches)")


if __name__ == "__main__":
    main()
