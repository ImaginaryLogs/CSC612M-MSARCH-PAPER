"""!
@brief Figure of the AVX2 SA speedups (docs/figures/43_avx2_speedup.*), read from the two
       measured tables in docs/modules/sa-avx2.md (bench/sa_bench.c on the Core Ultra 7 265KF):
       the g-update kernel alone, and the whole annealing loop vs scalar and vs auto-vectorized.

    ./run.sh --py python/plot_avx2.py
@see docs/modules/sa-avx2.md
"""
from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DOC = REPO / "docs" / "modules" / "sa-avx2.md"
FIGS = REPO / "docs" / "figures"


def _tables(text: str) -> list[list[list[str]]]:
    """!@brief Every Markdown table in `text`, as rows of cells (separator rows dropped)."""
    tables, cur = [], []
    for line in text.splitlines():
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if not all(re.fullmatch(r":?-+:?", c) for c in cells):
                cur.append(cells)
        elif cur:
            tables.append(cur)
            cur = []
    if cur:
        tables.append(cur)
    return tables


def _num(cell: str) -> float:
    return float(re.sub(r"[^0-9.]", "", cell.split("(")[0]))


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tabs = _tables(DOC.read_text())
    kernel = next(t for t in tabs if t[0][:2] == ["n", "g update, scalar"])
    loop = next(t for t in tabs if "AVX2 vs scalar" in t[0])
    kh, lh = kernel[0], loop[0]
    kn = [_num(r[0]) for r in kernel[1:]]
    ks = [_num(r[kh.index("speedup")]) for r in kernel[1:]]
    ln = [_num(r[0]) for r in loop[1:]]
    ls = [_num(r[lh.index("AVX2 vs scalar")]) for r in loop[1:]]
    la = [_num(r[lh.index("AVX2 vs auto-vec")]) for r in loop[1:]]

    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    ax.plot(kn, ks, "-o", ms=4, label="g update kernel vs scalar")
    ax.plot(ln, ls, "-s", ms=4, label="annealing loop vs scalar")
    ax.plot(ln, la, "-^", ms=4, label="annealing loop vs -O3 auto-vec")
    ax.axhline(1, color="gray", lw=0.6)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("n drugs")
    ax.set_ylabel("speedup")
    ax.legend(fontsize=6)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIGS / f"43_avx2_speedup.{ext}", dpi=200)
    print("wrote docs/figures/43_avx2_speedup.*")


if __name__ == "__main__":
    main()
