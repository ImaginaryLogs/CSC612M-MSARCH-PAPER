"""!
@brief Condenses an Nsight Compute raw CSV export (`ncu --import r.ncu-rep --csv --page raw`)
       into the per-kernel table the paper uses: duration, SM and memory throughput, achieved
       occupancy, cache hit rates, DRAM bandwidth, and the top warp stall reasons.

    python3 python/nsight_summary.py one_raw.csv more_raw.csv summary.md

Called by scripts/profile_cuda.sh ncu. Metric names follow Nsight Compute 2023+; a metric the
installed version does not report is shown as "--".
@see docs/modules/sa-cuda.md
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
## Warp stall reasons (a value per issued instruction), reported as the top three. The
#  metric's name has changed between Nsight Compute versions.
STALL_PREFIXES = ("smsp__average_warps_issue_stalled_",  # 2026.1
                  "smsp__average_warp_latency_issue_stalled_", "smsp__pcsamp_warps_issue_stalled_")

## Units as ncu writes them, before any "/second", "/s" or "/block".
_TIME_TO_MS = {"nsecond": 1e-6, "ns": 1e-6, "usecond": 1e-3, "us": 1e-3, "msecond": 1.0, "ms": 1.0,
               "second": 1e3, "s": 1e3}
_BYTES = {"byte": 1.0, "B": 1.0, "Kbyte": 1e3, "Mbyte": 1e6, "Gbyte": 1e9, "Tbyte": 1e12}


def _num(text: str) -> float | None:
    try:
        return float(text.replace(",", ""))
    except (TypeError, ValueError):
        return None


def _convert(value: float, unit_in: str, unit_out: str) -> float:
    """!
    @brief A value in ncu's unit (e.g. "Kbyte/block", "Gbyte/s", "usecond") in unit_out,
           one of "ms", "GB/s" or "B". Other columns come back unchanged.
    @return The converted value.
    """
    base = unit_in.split("/")[0]
    if unit_out == "ms":
        return value * _TIME_TO_MS[base]
    if unit_out == "GB/s":
        return value * _BYTES[base] / 1e9
    if unit_out == "B":
        return value * _BYTES[base]
    return value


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
        entry = {"report": csv_path.stem.removesuffix("_raw"),
                 "kernel": r[col.get("Kernel Name", 0)].split("(")[0]}
        for label, metric, unit in METRICS:
            i = col.get(metric)
            v = _num(r[i]) if i is not None else None
            entry[label] = None if v is None else _convert(v, units[i], unit)
        stalls = []
        for name, i in col.items():
            if name.startswith(STALL_PREFIXES):
                v = _num(r[i])
                if v:
                    reason = name.split("stalled_")[1].split(".")[0].removesuffix("_per_issue_active")
                    stalls.append((v, reason))
        entry["top stalls"] = ", ".join(f"{reason} {v:.1f}" for v, reason in sorted(stalls, reverse=True)[:3])
        out.append(entry)
    return out


def to_markdown(entries: list[dict], config: str) -> str:
    labels = ["report", "kernel"] + [m[0] for m in METRICS] + ["top stalls"]
    units = {m[0]: m[2] for m in METRICS}
    lines = ["# Nsight Compute summary: GPU simulated annealing\n",
             f"Configuration: {config}. Open the matching .ncu-rep files in the Nsight Compute "
             "GUI for source-level detail (built with -lineinfo).\n",
             "| " + " | ".join(f"{l} ({units[l]})" if units.get(l) else l for l in labels) + " |",
             "|" + "---|" * len(labels)]
    for e in entries:
        cells = []
        for l in labels:
            v = e.get(l)
            cells.append("--" if v is None or v == "" else (f"{v:.3g}" if isinstance(v, float) else str(v)))
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("\nStall values are Nsight's averages per issued instruction (higher = more waiting). "
                  "`long_scoreboard` = waiting on global/local memory, `barrier`/`membar` = __syncwarp, "
                  "`math_pipe_throttle` = ALU busy.")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="Summarize Nsight Compute raw CSV exports.")
    ap.add_argument("csv", type=Path, nargs="+", help="one or more raw CSV exports")
    ap.add_argument("out", type=Path)
    ap.add_argument("--config", default="")
    args = ap.parse_args()
    entries = [entry for path in args.csv for entry in summarize(path)]
    args.out.write_text(to_markdown(entries, args.config), encoding="utf-8")
    print(f"wrote {args.out} ({len(entries)} kernel launches)")


if __name__ == "__main__":
    main()
