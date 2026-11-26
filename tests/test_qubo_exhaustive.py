"""!
@brief Milestone 2 check: on a 16-drug instance, enumerate all 2^16 bit patterns of the
       penalty-encoded QUBO and confirm its minimizer is a valid k-combination that equals
       the exact-search answer (Validator.brute_force() and exact_cpu).

The QUBO is rebuilt here in numpy, independently of src/qaoa/encoding.cpp, from the
formulation (formulation.tex): E(x) = f(x) + A (sum x - k)^2 with
A = multiplier * max(w_max, lambda * R_max), R_max = max_i sum_{j != i} P_ij.
@see docs/modules/qaoa-cudaq.md
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))

import viz_data as vd  # noqa: E402
from data_collectors import Instance, synthetic_instance  # noqa: E402
from module_interface import ModuleConfig, run_module  # noqa: E402
from validation import Validator, judge  # noqa: E402


def penalty_bound(inst: Instance) -> float:
    w = np.asarray(inst.w, dtype=np.float64)
    P = np.asarray(inst.P, dtype=np.float64)
    r_max = (P.sum(axis=1) - np.diag(P)).max()
    return max(float(w.max(initial=0.0)), 0.0, inst.lam * float(r_max))


def all_qubo_energies(inst: Instance, multiplier: float) -> tuple[np.ndarray, np.ndarray]:
    """!
    @brief E(x) for every x in {0,1}^n (n <= 20), as (patterns [2^n, n] uint8, energies [2^n]).
    """
    n, k = inst.n, inst.k
    w = np.asarray(inst.w, dtype=np.float64)
    P = np.asarray(inst.P, dtype=np.float64)
    A = multiplier * penalty_bound(inst)
    X = ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1).astype(np.float64)
    f = -X @ w + inst.lam * 0.5 * np.einsum("bi,ij,bj->b", X, P, X)  # P symmetric, zero diagonal
    E = f + A * (X.sum(axis=1) - k) ** 2
    return X.astype(np.uint8), E


def _instances_16() -> list[Instance]:
    out = [synthetic_instance(16, k, seed=11) for k in (3, 5)]
    if "all_targets" in vd.datasets():
        for k in (3, 5):
            out.append(vd.load_inputs("all_targets", k=k).instance)
    return out


@pytest.mark.parametrize("multiplier", [1.1, 2.0, 4.0])
@pytest.mark.parametrize("inst", _instances_16(), ids=lambda i: i.id)
def test_qubo_minimizer_is_valid_and_matches_exact(inst: Instance, multiplier: float) -> None:
    assert inst.n == 16
    X, E = all_qubo_energies(inst, multiplier)
    ones = X.sum(axis=1)

    # On every valid pattern the penalty vanishes, so the QUBO equals judge().
    valid = np.flatnonzero(ones == inst.k)
    rng = np.random.default_rng(0)
    for b in rng.choice(valid, size=50, replace=False):
        assert E[b] == pytest.approx(judge(inst, list(np.flatnonzero(X[b]))), abs=1e-9)

    # Every QUBO minimizer picks exactly k drugs (paper test T3) ...
    e_min = E.min()
    minimizers = np.flatnonzero(np.isclose(E, e_min, rtol=0, atol=1e-9))
    assert (ones[minimizers] == inst.k).all()
    # ... and strictly beats every invalid pattern.
    assert E[ones != inst.k].min() > e_min + 1e-12

    # The minimizer is the exact-search answer, with the same tie count.
    exact = Validator().brute_force(inst)
    assert e_min == pytest.approx(exact.e_solver, abs=1e-9)
    assert {tuple(np.flatnonzero(X[b])) for b in minimizers} >= {tuple(sorted(exact.best))}
    assert len(minimizers) == exact.ties


@pytest.mark.parametrize("inst", _instances_16(), ids=lambda i: i.id)
def test_qubo_minimizer_matches_exact_cpu(inst: Instance) -> None:
    pytest.importorskip("module_1", reason="run scripts/build_native.sh first")
    X, E = all_qubo_energies(inst, 1.1)
    r = run_module(inst, ModuleConfig(platform="exact_cpu"))
    assert E.min() == pytest.approx(r.e_solver, abs=1e-5)  # exact_cpu works in float32
    assert judge(inst, r.best) == pytest.approx(E.min(), abs=1e-5)
