"""!
@brief Reads the Nsight Compute reports of scripts/profile_cuda.sh ncu (Windows:
scripts/profile_cuda.ps1 -Tool ncu): the GPU
memory bandwidth and occupancy the proposal asks for (evaluation.tex, "Hardware use").
@see docs/modules/evaluation.md
"""
from __future__ import annotations

import csv
import datetime
import re
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
## The CMake build folder: run.bat builds in build/ on Windows, run.sh in build-linux/, so
#  one checkout can hold both.
BUILD_DIR = REPO_ROOT / ("build" if sys.platform == "win32" else "build-linux")
## Where the profiling scripts write their Nsight Compute reports by default.
NCU_DIR = BUILD_DIR / "profiles" / "ncu"

_NAME = re.compile(r"^(v1|v2|lane0)_n(\d+)_(early|late)$")
_PLATFORM = {"v1": "cuda", "v2": "cuda_v2", "lane0": "cuda_v2 (lane 0)"}
## column -> (section, metric) in the CSV export of the report's details page
_METRICS = {
    "duration_ms": ("GPU Speed Of Light Throughput", "Duration"),
    "dram_gb_per_s": ("Memory Workload Analysis", "Memory Throughput"),
    "dram_pct_of_peak": ("GPU Speed Of Light Throughput", "DRAM Throughput"),
    "l2_pct_of_peak": ("GPU Speed Of Light Throughput", "L2 Cache Throughput"),
    "l2_hit_pct": ("Memory Workload Analysis", "L2 Hit Rate"),
    "occupancy_pct": ("Occupancy", "Achieved Occupancy"),
    "warps_per_sm": ("Occupancy", "Achieved Active Warps Per SM"),
    "warps_per_sm_max": ("Occupancy", "Theoretical Active Warps per SM"),
    "sm_busy_pct": ("Compute Workload Analysis", "SM Busy"),
    "active_threads_per_warp": ("Warp State Statistics", "Avg. Active Threads Per Warp"),
}
## Units that need converting: bandwidths to GB/s, times to ms.
_SCALE = {"byte/s": 1e-9, "Kbyte/s": 1e-6, "Mbyte/s": 1e-3, "Gbyte/s": 1.0, "Tbyte/s": 1e3,
          "s": 1e3, "ms": 1.0, "us": 1e-3, "ns": 1e-6}


def _value(text: str, unit: str) -> float:
    return float(text.replace(",", "")) * _SCALE.get(unit.strip(), 1.0)


def read_report(path: Path) -> dict:
    """!@brief The metrics of one report's CSV export; columns without a value are left out."""
    wanted = {pair: column for column, pair in _METRICS.items()}
    out = {}
    with path.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            column = wanted.get((row.get("Section Name"), row.get("Metric Name")))
            if column and row.get("Metric Value"):
                out[column] = _value(row["Metric Value"], row.get("Metric Unit", ""))
    return out


def load(directory: Path = NCU_DIR) -> pd.DataFrame:
    """!
    @brief Every report in `directory` named like profile_cuda.ps1 names them
           (<kernel>_n<N>_<early|late>.csv).
    @return One row per report: n, phase, platform, measured (the file's time) and the
            metrics, sorted by n, phase and platform. Empty if there are none.
    """
    rows = []
    for path in sorted(Path(directory).glob("*.csv")):
        match = _NAME.match(path.stem)
        if not match:
            continue
        values = read_report(path)
        if not values:
            continue
        kernel, n, phase = match.groups()
        measured = datetime.datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
        rows.append({"n": int(n), "phase": phase, "platform": _PLATFORM[kernel],
                     "measured": measured, **values})
    if not rows:
        return pd.DataFrame(columns=["n", "phase", "platform", "measured", *_METRICS])
    return pd.DataFrame(rows).sort_values(["n", "phase", "platform"]).reset_index(drop=True)
