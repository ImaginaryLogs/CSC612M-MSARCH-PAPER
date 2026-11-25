"""!
@brief Load test for module_3_qaoa (platform "qaoa"), the CUDA-Q extension compiled by nvq++:
       it imports through module_interface's preload path and runs a kernel. Skipped when
       the module is not built (scripts/build_native.sh --skip-cudaq, or no nvq++).
@see docs/setup/cuda-q.md
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))

from module_interface import _native_module  # noqa: E402

try:
    qaoa = _native_module("qaoa")
except NotImplementedError as exc:
    pytest.skip(f"module_3_qaoa not available: {exc}", allow_module_level=True)


def test_ghz_measures_only_all_zeros_or_all_ones():
    n, shots = 12, 2000
    counts = qaoa.sample_ghz(n, shots, seed=3)
    assert set(counts) <= {"0" * n, "1" * n}
    assert sum(counts.values()) == shots
    assert all(c > shots // 4 for c in counts.values())  # both outcomes, roughly half each


def test_same_seed_gives_same_counts():
    assert qaoa.sample_ghz(10, 500, seed=11) == qaoa.sample_ghz(10, 500, seed=11)


def test_bad_arguments_raise_instead_of_crashing():
    with pytest.raises(ValueError):
        qaoa.sample_ghz(0)


def test_reports_a_known_target():
    assert qaoa.target() in {"nvidia", "qpp-cpu"}
