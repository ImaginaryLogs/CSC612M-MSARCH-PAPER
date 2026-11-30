"""!
@brief Cross-checks the AVX2 exact search (exact_avx2, module_1_avx) against exact_cpu:
       the same best team, the same energy bit for bit, and the same tie count.
@see docs/modules/exact-avx2.md
"""
from __future__ import annotations

import sys
from math import comb
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))

import viz_data as vd  # noqa: E402
from data_collectors import Instance, synthetic_instance  # noqa: E402
from module_interface import ModuleConfig, run_module  # noqa: E402

pytest.importorskip("module_1", reason="run scripts/build_native.sh first")
pytest.importorskip("module_1_avx", reason="needs the AVX2 build (NASM): scripts/build_native.sh")


def _both(inst: Instance):
    cpu = run_module(inst, ModuleConfig(platform="exact_cpu"))
    simd = run_module(inst, ModuleConfig(platform="exact_avx2"))
    return cpu, simd


def _same(cpu, simd, context: str = "") -> None:
    assert simd.best == cpu.best, context
    # bit for bit: tobytes() also tells -0.0 from 0.0 and compares NaN with NaN
    assert np.float64(simd.e_solver).tobytes() == np.float64(cpu.e_solver).tobytes(), context
    assert simd.ties == cpu.ties, context
    assert simd.proposals == cpu.proposals, context


def _instance(w, P, k: int, lam: float = 1.0) -> Instance:
    w = np.asarray(w, np.float32)
    return Instance(id="test", n=len(w), k=k, lam=lam, w=w, P=np.asarray(P, np.float32))


def _symmetric(values: np.ndarray) -> np.ndarray:
    P = np.triu(values, 1)
    return P + P.T


@pytest.mark.parametrize("n,k", [(6, 2), (10, 3), (16, 5), (21, 7), (30, 4), (40, 5), (5, 5),
                                 (1, 1), (2, 2), (7, 1), (9, 1), (18, 10), (64, 3), (150, 2)])
def test_matches_exact_cpu_on_synthetic(n: int, k: int) -> None:
    cpu, simd = _both(synthetic_instance(n, k, seed=3))
    _same(cpu, simd)
    assert simd.proposals == comb(n, k)


@pytest.mark.parametrize("k", [1, 2, 3, 4])
def test_every_length_of_the_last_partial_pass(k: int) -> None:
    """!@brief n = k .. k + 12: the last drug's range ends 0, 1, 2 and 3 past a multiple of 4."""
    for n in range(k, k + 13):
        _same(*_both(synthetic_instance(n, k, seed=n)), context=f"n={n} k={k}")


def test_float_additions_happen_in_exact_cpu_order() -> None:
    """!
    @brief Values spread over 40 orders of magnitude: adding them in any other order would
           round differently, so equal bits show the kernel keeps exact_cpu's order. (A
           team's energy is the lowest of many, so many instances are tried.)
    """
    rng = np.random.default_rng(7)
    for trial in range(400):
        n = int(rng.integers(3, 15))
        k = int(rng.integers(2, n + 1))
        w = rng.normal(size=n) * 10.0 ** rng.uniform(-20, 20, size=n)
        P = _symmetric(rng.normal(size=(n, n)) * 10.0 ** rng.uniform(-20, 20, size=(n, n)))
        _same(*_both(_instance(w, P, k)), context=f"trial {trial}: n={n} k={k}")


def test_many_ties_and_any_lambda() -> None:
    """!
    @brief Rewards and penalties from a few values, so teams tie often and in every lane of a
           pass; negative, zero and positive lambda.
    """
    rng = np.random.default_rng(11)
    for trial in range(600):
        n = int(rng.integers(1, 15))
        k = int(rng.integers(0, n + 1))
        w = rng.choice([0.0, 0.5, 1.0], size=n)
        P = _symmetric(rng.choice([0.0, 0.25], size=(n, n), p=[0.8, 0.2]))
        lam = float(rng.choice([-1.0, 0.0, 0.5, 1.0]))
        _same(*_both(_instance(w, P, k, lam)), context=f"trial {trial}: n={n} k={k} lam={lam}")


def test_ties_and_first_team_win() -> None:
    """!@brief All-equal weights, no penalty: every team ties, and the first one, [0..k-1], wins."""
    n, k = 22, 4
    cpu, simd = _both(_instance(np.ones(n), np.zeros((n, n)), k))
    _same(cpu, simd)
    assert simd.best == [0, 1, 2, 3] and simd.ties == comb(n, k)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("where", [0, 1, 6, 11])
def test_nan_and_infinity_behave_as_in_exact_cpu(bad: float, where: int) -> None:
    """!
    @brief One reward is NaN or infinite. where = 0 or 1 puts it in the first team: with a
           NaN first energy, exact_cpu never finds anything lower or equal.
    """
    inst = synthetic_instance(12, 3, seed=4)
    inst.w[where] = bad
    _same(*_both(inst))


@pytest.mark.parametrize("dataset,k", [("all_targets", 3), ("all_targets", 5), ("no_pk_genes", 3),
                                       ("no_pk_genes", 7)])
def test_matches_exact_cpu_on_real_instances(dataset: str, k: int) -> None:
    if dataset not in vd.datasets():
        pytest.skip(f"dataset {dataset} not cached")
    _same(*_both(vd.load_inputs(dataset, k=k).instance))


def test_matches_exact_cpu_on_a_large_search() -> None:
    """!@brief 11 million teams (n = 400, k = 3): thousands of prefixes, long last ranges."""
    _same(*_both(synthetic_instance(400, 3, seed=8)))


def test_k_zero_and_infeasible() -> None:
    simd = run_module(synthetic_instance(5, 0, seed=1), ModuleConfig(platform="exact_avx2"))
    assert simd.best == [] and simd.e_solver == 0.0 and simd.ties == 1
    inst = synthetic_instance(5, 3, seed=1)
    inst.k = 6
    with pytest.raises(ValueError):
        run_module(inst, ModuleConfig(platform="exact_avx2"))
