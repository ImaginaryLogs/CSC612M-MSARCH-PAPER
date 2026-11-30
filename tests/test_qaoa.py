"""!
@brief Checks the QAOA backend (module_3_qaoa, platform "qaoa") through the same Python
       boundary the pipeline uses: qubit order (paper test T6), optimality against the
       brute-force oracle on small instances, the penalty bound, and error handling.
       The classical math has its own exhaustive C++ test, tests/qaoa_math_test.cpp.
@see docs/modules/qaoa-cudaq.md
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))

from data_collectors import synthetic_instance  # noqa: E402
from module_interface import ModuleConfig, _native_module, run_module  # noqa: E402
from validation import Validator  # noqa: E402

try:
    qaoa = _native_module("qaoa")
except NotImplementedError as exc:
    pytest.skip(f"module_3_qaoa not available: {exc}", allow_module_level=True)


def _config(**fields) -> ModuleConfig:
    fields.setdefault("seed", 3)
    return ModuleConfig(platform="qaoa", **fields)


@pytest.mark.parametrize("bits", [[1, 0, 0, 1, 1], [0, 0, 0, 0, 1], [1, 0, 0, 0, 0, 0, 0, 1]])
def test_qubit_order_t6(bits):
    """Bitstring character i is qubit i is drug i."""
    assert qaoa.decode_basis(bits) == [i for i, b in enumerate(bits) if b]


@pytest.mark.parametrize("n,k,p", [(6, 2, 1), (10, 3, 1), (12, 3, 2)])
def test_finds_the_brute_force_optimum(n, k, p):
    inst = synthetic_instance(n, k, seed=1)
    result = Validator(brute_force=True).grade(inst, run_module(inst, _config(qaoa_p=p)))
    assert result.valid, (result.e_solver, result.e_judge)
    assert result.extra["is_optimal"], (result.best, result.extra["optimal"])
    assert len(result.best) == k
    assert 0 < result.extra["valid_share"] <= 1
    assert result.extra["qubits"] == n
    assert len(result.extra["gammas"]) == p


def test_diagnostics_and_timing_are_reported():
    inst = synthetic_instance(8, 2, seed=4)
    r = run_module(inst, _config(shots=1000))
    assert r.proposals == 1000 and r.extra["shots"] == 1000
    assert r.t_kernel > 0 and r.extra["t_optimize"] + r.extra["t_sample"] <= r.t_kernel
    assert r.extra["two_q_gates_per_layer"] == 2 * math.comb(8, 2)  # penalty couples every pair
    assert r.extra["subproblems"] == 1  # identity decomposition
    assert r.extra["expectation"] >= r.e_solver - 1e-9  # <H> can't beat the best sample


def test_same_seed_is_reproducible():
    inst = synthetic_instance(8, 3, seed=2)
    a, b = (run_module(inst, _config(seed=9, shots=2000)) for _ in range(2))
    assert a.best == b.best and a.extra["valid_share"] == b.extra["valid_share"]


def test_penalty_bound_matches_formulation():
    inst = synthetic_instance(9, 3, lam=2.0, seed=5)
    w, P = inst.w.astype(float), inst.P.astype(float)
    expected = max(w.max(), inst.lam * max(P[i].sum() - P[i, i] for i in range(inst.n)))
    assert qaoa.penalty_bound(inst) == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("fields,message", [
    ({"qaoa_p": 0}, "depth"),
    ({"qaoa_penalty_mult": 1.0}, "multiplier"),
    ({"shots": 0}, "shots"),
])
def test_bad_settings_raise_value_error(fields, message):
    inst = synthetic_instance(4, 2, seed=0)
    with pytest.raises(ValueError, match=message):
        run_module(inst, _config(**fields))


def test_too_many_qubits_is_refused_not_attempted():
    inst = synthetic_instance(27, 3, seed=0)
    with pytest.raises(ValueError, match="max_qubits"):
        run_module(inst, _config())


def test_negative_weights_are_rejected():
    inst = synthetic_instance(4, 2, seed=0)
    inst.w = inst.w.copy()
    inst.w[0] = -1.0
    with pytest.raises(ValueError, match="w must be finite and >= 0"):
        run_module(inst, _config())


def test_wrong_platform_is_refused():
    inst = synthetic_instance(4, 2, seed=0)
    with pytest.raises(RuntimeError, match="only implements platform='qaoa'"):
        qaoa.solve(inst, ModuleConfig(platform="scalar"))


def test_record_process_returns_history_and_samples():
    """ModuleConfig.record_process: <H> per evaluation and the most frequent samples, for
    python/visualize.py. The answer is unchanged by recording."""
    inst = synthetic_instance(8, 3, seed=2)
    plain = run_module(inst, _config(shots=2000))
    rec = run_module(inst, _config(shots=2000, record_process=True))
    assert rec.best == plain.best and rec.e_solver == plain.e_solver
    assert "history" not in plain.extra and "top_samples" not in plain.extra

    history = rec.extra["history"]
    assert len(history) == rec.extra["n_evals"]
    assert min(history) <= rec.extra["expectation"] + 1e-9

    samples = rec.extra["top_samples"]
    assert 0 < len(samples) <= 32
    counts = [s["count"] for s in samples]
    assert counts == sorted(counts, reverse=True) and sum(counts) <= 2000
    for s in samples:
        assert s["valid"] == (len(s["selection"]) == 3)
        assert s["selection"] == [i for i, b in enumerate(s["bits"]) if b == "1"]
    valid = [s for s in samples if s["valid"]]
    assert all(s["energy"] >= rec.e_solver - 1e-9 for s in valid)


# ---- Sub-QUBO decomposition (ModuleConfig.qaoa_window) ----------------------------------

def _greedy_energy(inst) -> float:
    """f of the greedy team the decomposition starts from (add the best drug k times)."""
    team: list[int] = []
    for _ in range(inst.k):
        gain = [math.inf if i in team else
                -float(inst.w[i]) + inst.lam * sum(float(inst.P[i, j]) for j in team)
                for i in range(inst.n)]
        team.append(int(np.argmin(gain)))
    return -sum(float(inst.w[i]) for i in team) + inst.lam * sum(
        float(inst.P[a, b]) for x, a in enumerate(team) for b in team[x + 1:])


# (16, 4, 9) stops at a team no one or two swaps improve, while the optimum shares no drug
# with it; reaching it would need all four optimal drugs in one 9-qubit window. The method
# is exact inside a window but local between windows, so only monotonicity is required there.
@pytest.mark.parametrize("n,k,window,reaches_optimum", [(14, 3, 8, True), (16, 4, 9, False)])
def test_decomposition_improves_monotonically(n, k, window, reaches_optimum):
    inst = synthetic_instance(n, k, seed=1)
    r = Validator(brute_force=True).grade(
        inst, run_module(inst, _config(qaoa_window=window, qaoa_rounds=12, shots=2000)))
    assert r.valid and len(r.best) == k
    d = r.extra["decomposition"]
    assert d["window"] == window and d["rounds"] == r.extra["rounds"] <= 12
    assert r.extra["qubits"] == window  # no circuit larger than the window
    assert r.extra["subproblems"] == d["rounds"] == len(d["round_energies"])
    energies = [d["start_energy"]] + d["round_energies"]
    assert all(b <= a + 1e-9 for a, b in zip(energies, energies[1:])), energies  # monotone
    assert d["start_energy"] == pytest.approx(_greedy_energy(inst))
    assert r.e_solver == pytest.approx(d["round_energies"][-1])
    if reaches_optimum:
        assert r.extra["is_optimal"], (r.best, r.extra["optimal"], energies)
    assert r.e_solver >= r.extra["e_optimal"] - 1e-9
    assert r.proposals == 2000 * r.extra["subproblems"]


def test_decomposition_lifts_the_qubit_limit():
    """27 drugs exceed max_qubits (26) in one circuit; 8-qubit windows solve it."""
    inst = synthetic_instance(27, 3, seed=0)
    r = run_module(inst, _config(qaoa_window=8, qaoa_rounds=4, shots=1000))
    assert len(r.best) == 3 and r.extra["qubits"] == 8
    assert r.e_solver <= r.extra["decomposition"]["start_energy"] + 1e-9


def test_decomposition_records_every_sub_solve():
    inst = synthetic_instance(12, 3, seed=6)
    r = run_module(inst, _config(qaoa_window=7, qaoa_rounds=3, shots=1000, record_process=True))
    d = r.extra["decomposition"]
    assert len(r.extra["history"]) == sum(d["sub_evals"]) == r.extra["n_evals"]
    assert len(d["sub_valid_share"]) == len(d["sub_best_energy"]) == r.extra["subproblems"]


def test_window_that_cannot_hold_the_team_is_refused():
    inst = synthetic_instance(12, 4, seed=0)
    with pytest.raises(ValueError, match="window"):
        run_module(inst, _config(qaoa_window=4))


def test_window_at_least_n_is_one_full_circuit():
    inst = synthetic_instance(8, 2, seed=4)
    r = run_module(inst, _config(qaoa_window=20, shots=1000))
    assert "decomposition" not in r.extra and r.extra["subproblems"] == 1


def test_random_start_shows_what_qaoa_contributes():
    """From a random team every improvement comes from the QAOA sub-solves."""
    inst = synthetic_instance(12, 3, seed=2)
    r = Validator(brute_force=True).grade(
        inst, run_module(inst, _config(qaoa_window=7, qaoa_rounds=10, qaoa_start="random", shots=2000)))
    d = r.extra["decomposition"]
    assert d["start"] == "random" and r.valid
    assert d["improvements"] >= 1 and r.e_solver < d["start_energy"]


def test_bad_start_is_refused():
    with pytest.raises(ValueError, match="qaoa_start"):
        run_module(synthetic_instance(10, 3, seed=0), _config(qaoa_window=6, qaoa_start="best"))


def test_exact_inner_ablation_reaches_window_optimum() -> None:
    """!@brief qaoa_inner="exact": same decomposition, windows solved by enumeration (ablation)."""
    inst = synthetic_instance(16, 4, seed=5)
    res = run_module(inst, ModuleConfig(platform="qaoa", seed=1, qaoa_window=8, qaoa_start="random",
                                        qaoa_inner="exact"))
    assert res.extra["inner"] == "exact" and res.extra["n_evals"] == 0
    assert len(res.best) == 4
    assert res.e_solver <= res.extra["decomposition"]["start_energy"] + 1e-12  # never worse than the start
    with pytest.raises(ValueError):
        run_module(inst, ModuleConfig(platform="qaoa", qaoa_window=8, qaoa_inner="bogus"))


# ---- XY mixer from a Dicke state ------------------------------------------------------

@pytest.mark.parametrize("n,k", [(2, 1), (4, 2), (6, 3), (7, 4), (8, 1), (5, 0), (5, 5)])
def test_dicke_state_is_uniform_over_weight_k(n: int, k: int) -> None:
    """!@brief |D^n_k>: only weight-k strings, every one of them, in near-equal numbers."""
    shots = 30000
    counts = _native_module("qaoa").sample_dicke(n, k, shots, 3)
    assert all(b.count("1") == k for b in counts)
    assert len(counts) == math.comb(n, k)
    expected = shots / math.comb(n, k)
    assert all(abs(c - expected) < 6 * math.sqrt(expected) + 1 for c in counts.values())


@pytest.mark.parametrize("n,k", [(8, 2), (12, 3), (14, 5)])
def test_xy_ansatz_samples_only_valid_teams_and_finds_optimum(n: int, k: int) -> None:
    inst = synthetic_instance(n, k, lam=2.0, seed=21)
    res = run_module(inst, ModuleConfig(platform="qaoa", seed=1, qaoa_ansatz="xy"))
    assert res.extra["ansatz"] == "xy" and res.extra["penalty_A"] == 0.0
    assert res.extra["valid_share"] == 1.0
    opt = run_module(inst, ModuleConfig(platform="exact_cpu"))
    assert res.best == opt.best


def test_xy_ansatz_in_decomposition_windows() -> None:
    inst = synthetic_instance(24, 4, lam=2.0, seed=21)
    res = run_module(inst, ModuleConfig(platform="qaoa", seed=1, qaoa_ansatz="xy", qaoa_window=8,
                                        qaoa_start="random"))
    assert all(v == 1.0 for v in res.extra["decomposition"]["sub_valid_share"])
    assert len(res.best) == 4


def test_bad_ansatz_rejected() -> None:
    with pytest.raises(ValueError):
        run_module(synthetic_instance(8, 2), ModuleConfig(platform="qaoa", qaoa_ansatz="bogus"))


# ---- decomposition search: restarts, kicks, rotate, swap --------------------------------

def _decomp(inst, **kw):
    base = dict(platform="qaoa", seed=1, qaoa_window=8, qaoa_start="random", qaoa_inner="exact")
    base.update(kw)
    return run_module(inst, ModuleConfig(**base))


def test_defaults_reproduce_the_original_loop() -> None:
    """!@brief rule=random, impact=join, kicks=0, restarts=1 spelled out == left at default."""
    inst = synthetic_instance(40, 5, lam=2.0, seed=21)
    a = _decomp(inst)
    b = _decomp(inst, qaoa_window_rule="random", qaoa_impact="join", qaoa_kicks=0, qaoa_restarts=1)
    assert a.best == b.best and a.extra["decomposition"]["round_energies"] == b.extra["decomposition"]["round_energies"]


def test_kicks_and_restarts_never_worse_and_reproducible() -> None:
    inst = synthetic_instance(48, 5, lam=2.0, seed=21)
    base = _decomp(inst)
    more = _decomp(inst, qaoa_kicks=4, qaoa_restarts=3, qaoa_window_rule="rotate", qaoa_impact="swap")
    again = _decomp(inst, qaoa_kicks=4, qaoa_restarts=3, qaoa_window_rule="rotate", qaoa_impact="swap")
    assert more.best == again.best and more.e_solver == again.e_solver
    d = more.extra["decomposition"]
    assert d["restarts"] == 3 and 0 <= d["best_restart"] < 3 and d["kicks"] <= 12
    # restart 0 with kicks starts exactly like the base run, and kicks keep the best team
    first = _decomp(inst, qaoa_kicks=4)
    assert first.e_solver <= base.e_solver + 1e-12
    assert more.e_solver <= first.e_solver + 1e-12 or d["best_restart"] == 0


@pytest.mark.parametrize("bad", [dict(qaoa_window_rule="x"), dict(qaoa_impact="x"), dict(qaoa_kicks=-1),
                                 dict(qaoa_kick_size=0), dict(qaoa_restarts=0)])
def test_bad_decomposition_settings_rejected(bad) -> None:
    with pytest.raises(ValueError):
        _decomp(synthetic_instance(20, 4), **bad)
