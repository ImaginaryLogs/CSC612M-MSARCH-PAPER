"""!
@brief Small statistics helpers for the reports: Wilson score intervals for success rates,
       and a percentile interval for medians.
@see docs/modules/benchmark-analysis.md
"""
from __future__ import annotations

import math

import numpy as np

Z95 = 1.959963984540054


def wilson(successes: int, n: int, z: float = Z95) -> tuple[float, float]:
    """!
    @brief Wilson score interval for a binomial proportion (95% by default). Better than
           p +- z*sqrt(p(1-p)/n) at small n and at p = 0 or 1, which is most of our cells.
    @return (low, high); (nan, nan) when n = 0.
    """
    if n <= 0:
        return math.nan, math.nan
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def fmt_rate(successes: int, n: int) -> str:
    """!@brief "75% [67-82] (n=135)": rate with its 95% Wilson interval."""
    if n <= 0:
        return "--"
    lo, hi = wilson(successes, n)
    return f"{100 * successes / n:.0f}% [{100 * lo:.0f}-{100 * hi:.0f}] (n={n})"


def median_ci(values, level: float = 0.95, boots: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """!@brief (median, low, high): bootstrap percentile interval of the median."""
    x = np.asarray([v for v in values if v == v], dtype=float)
    if x.size == 0:
        return math.nan, math.nan, math.nan
    rng = np.random.default_rng(seed)
    meds = np.median(rng.choice(x, size=(boots, x.size), replace=True), axis=1)
    a = (1 - level) / 2
    return float(np.median(x)), float(np.quantile(meds, a)), float(np.quantile(meds, 1 - a))
