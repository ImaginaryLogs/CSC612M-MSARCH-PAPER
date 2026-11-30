"""!
@brief Checks CUDA simulated annealing, v1 (platform "cuda", a thread per chain) and v2
       (platform "cuda_v2", a warp per chain), through the same Python boundary the
       pipeline uses, against the scalar and AVX2 backends decision for decision, and v2
       against v1 (paper test T7). The standalone C++ test tests/sa_cuda_test.cpp checks
       the kernels further (GPU Philox, launch splitting, block boundaries, chains per
       block, v2 with lane 0 deciding).
@see docs/modules/sa-cuda.md
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))

import orchestrator as orch  # noqa: E402
from data_collectors import Instance, synthetic_instance  # noqa: E402
from module_interface import ModuleConfig, run_module  # noqa: E402
from validation import Validator  # noqa: E402

module_4_cuda = pytest.importorskip("module_4_cuda", reason="needs a CUDA build")
if not module_4_cuda.device_name():
    pytest.skip("no CUDA device", allow_module_level=True)

GPU_PLATFORMS = ["cuda", "cuda_v2"]


def _config(platform: str = "cuda", **overrides) -> ModuleConfig:
    """!
    @brief An SA config with temperatures that suit the synthetic instances.
    @return The config.
    """
    fields = dict(platform=platform, seed=7, chains=8, sweeps=300, T0=2.0, T1=0.05)
    fields.update(overrides)
    return ModuleConfig(**fields)


def _cpu_platforms() -> list[str]:
    """!@brief The CPU annealers that are built: "scalar", and "avx2" when it can run."""
    platforms = ["scalar"] if importlib.util.find_spec("module_2") else []
    if importlib.util.find_spec("module_2_avx"):
        import module_2_avx
        if module_2_avx.supported():
            platforms.append("avx2")
    return platforms


def _assert_same_decisions(platform: str, inst: Instance, **cfg) -> None:
    """!
    @brief Runs `platform` and every reference with the same settings, tracing every step,
           and requires identical decisions, teams, energies and counters. The references
           are the CPU annealers and, for "cuda_v2", also "cuda" (v1).
    """
    references = _cpu_platforms() + (["cuda"] if platform == "cuda_v2" else [])
    if not _cpu_platforms():
        pytest.skip("needs the scalar backend as the reference")
    gpu = run_module(inst, _config(platform, **cfg))
    gpu_trace = np.array(gpu.extra["trace"])
    for name in references:
        other = run_module(inst, _config(name, **cfg))
        trace = np.array(other.extra["trace"])
        assert gpu_trace.shape == trace.shape
        if not np.array_equal(gpu_trace, trace):
            chain, step = np.argwhere(gpu_trace != trace)[0]
            pytest.fail(f"{name} vs {platform}: first different decision at chain {chain}, step {step}")
        assert gpu.best == other.best, name
        assert gpu.e_solver == other.e_solver, name  # bit-identical, not approximately
        assert gpu.accepts == other.accepts, name
        assert gpu.proposals == other.proposals, name


@pytest.mark.parametrize("platform", GPU_PLATFORMS)
@pytest.mark.parametrize(
    "n,k,lam,seed,t0,t1,chains",
    [
        (9, 3, 1.0, 1, 2.0, 0.05, 3),
        (37, 5, 0.5, 2, 2.0, 0.02, 70),     # more chains than a warp
        (64, 8, 1.0, 3, 8.0, 8.0, 5),       # hot: nearly every proposal accepted
        (130, 12, 2.0, 4, 0.01, 0.01, 4),   # cold: nearly every proposal rejected
        (300, 3, 1.0, 5, 1.0, 0.01, 300),   # many blocks
        (1100, 6, 1.0, 6, 2.0, 0.02, 5),    # v2's unrolled warp-wide update
    ],
)
def test_same_decisions_as_cpu_and_v1(platform, n, k, lam, seed, t0, t1, chains) -> None:
    sweeps = 40 if n < 1000 else 4
    inst = synthetic_instance(n, k, lam=lam, seed=seed)
    _assert_same_decisions(platform, inst, seed=seed, chains=chains, sweeps=sweeps, T0=t0, T1=t1,
                           trace_steps=sweeps * n)


@pytest.mark.parametrize("platform", GPU_PLATFORMS)
def test_real_valued_penalties_and_negative_lambda(platform) -> None:
    """!
    @brief Penalties that are not in [0, 1) and a negative lambda (a bonus for overlap)
           still agree: lambda*P is rounded once on the host, the same way for all.
    """
    rng = np.random.default_rng(9)
    n = 40
    p = (rng.normal(0, 3, (n, n))).astype(np.float32)
    p = np.triu(p, 1) + np.triu(p, 1).T
    w = rng.normal(0, 2, n).astype(np.float32)
    inst = Instance(id="signed", n=n, k=6, lam=-0.7, w=w, P=p)
    _assert_same_decisions(platform, inst, seed=3, chains=6, sweeps=100, T0=5.0, T1=0.1,
                           trace_steps=100 * n)


@pytest.mark.parametrize("platform", GPU_PLATFORMS)
@pytest.mark.parametrize("n,k", [(8, 2), (10, 3), (12, 4)])
def test_finds_the_exact_optimum(platform: str, n: int, k: int) -> None:
    inst = synthetic_instance(n, k, seed=n * 100 + k)
    result = run_module(inst, _config(platform, chains=32))
    oracle = Validator().brute_force(inst)
    graded = Validator().grade(inst, result)
    assert graded.valid and result.platform == platform
    assert result.e_solver == pytest.approx(oracle.e_solver, abs=1e-6)
    assert len(set(result.best)) == k


@pytest.mark.parametrize("platform", GPU_PLATFORMS)
def test_reports_device_timings_and_counters(platform) -> None:
    inst = synthetic_instance(200, 5, seed=1)
    result = run_module(inst, _config(platform, chains=512, sweeps=50))
    assert result.proposals == 512 * 50 * 200
    assert 0 < result.accepts <= result.proposals
    assert result.t_kernel > 0 and result.t_h2d > 0 and result.t_d2h >= 0
    assert result.extra["device"] == module_4_cuda.device_name()
    assert result.extra["launches"] >= 1
    if platform == "cuda":
        assert result.extra["blocks"] == 16  # one warp of 32 chains per block
    else:  # four warps (chains) per block; g (800 B) and order (400 B) per chain
        assert result.extra["chains_per_block"] == 4 and result.extra["blocks"] == 128
        assert result.extra["shared_bytes_per_block"] == 4 * (800 + 400)
    # The whole call also builds lambda*P and allocates, so it cannot be shorter.
    assert result.extra["t_solve_wall"] >= result.t_kernel


def test_v2_runs_the_proposals_sizes_with_g_in_shared_memory() -> None:
    """!
    @brief v2 keeps g in shared memory at the proposal's sizes; past what fits there it
           leaves g in global memory. tests/sa_cuda_test.cpp checks that second path
           against the C code, and that an n above v2_max_n() is refused.
    """
    assert module_4_cuda.v2_max_n() >= 2048
    result = run_module(synthetic_instance(2048, 5, seed=1), _config("cuda_v2", chains=4, sweeps=1))
    assert result.extra["g_in_shared"] is True


def test_cuda_warp_is_another_name_for_cuda_v2() -> None:
    inst = synthetic_instance(40, 5, seed=3)
    alias = run_module(inst, _config("cuda_warp", trace_steps=500))
    own = run_module(inst, _config("cuda_v2", trace_steps=500))
    assert alias.platform == "cuda_v2" and alias.extra["chains_per_block"] == 4
    assert (alias.best, alias.e_solver, alias.accepts) == (own.best, own.e_solver, own.accepts)
    assert alias.extra["trace"] == own.extra["trace"]


@pytest.mark.parametrize("platform", GPU_PLATFORMS)
def test_optimal_on_the_real_21_drug_data(platform: str) -> None:
    """!@brief The cached real instance (n = 21, k = 7) against exhaustive search."""
    vd = pytest.importorskip("viz_data")
    if "no_pk_genes" not in vd.datasets():
        pytest.skip("dataset no_pk_genes is not cached")
    inst = vd.load_inputs("no_pk_genes", k=7).instance
    result = run_module(inst, _config(platform, chains=256, sweeps=100, T0=1.0, T1=0.01))
    oracle = Validator().brute_force(inst)
    assert Validator().grade(inst, result).valid
    assert result.best == sorted(oracle.best)
    assert result.e_solver == pytest.approx(oracle.e_solver, abs=1e-9)


@pytest.mark.parametrize("platform", GPU_PLATFORMS)
@pytest.mark.parametrize("t0,t1", [(None, None), (2.0, None), (0.01, 0.5), (2.0, 0.0)])
def test_missing_or_invalid_temperatures_are_refused(platform, t0, t1) -> None:
    with pytest.raises(ValueError):
        run_module(synthetic_instance(8, 2, seed=1), _config(platform, T0=t0, T1=t1))


@pytest.mark.parametrize("platform", GPU_PLATFORMS)
def test_refuses_what_it_cannot_do(platform) -> None:
    """!@brief k > n and record_process raise ValueError; other platforms are not served."""
    with pytest.raises(ValueError):
        run_module(synthetic_instance(8, 2, seed=1), _config(platform, record_process=True))
    inst = synthetic_instance(4, 2, seed=1)
    bad = Instance(id="k>n", n=2, k=3, lam=1.0, w=inst.w[:2], P=inst.P[:2, :2])
    with pytest.raises(ValueError):
        run_module(bad, _config(platform))
    with pytest.raises(RuntimeError):
        module_4_cuda.solve(inst, _config("scalar"))


@pytest.mark.parametrize("platform", GPU_PLATFORMS)
def test_whole_set_and_empty_set_are_handled(platform) -> None:
    everyone = run_module(synthetic_instance(5, 5, seed=2), _config(platform))
    assert sorted(everyone.best) == [0, 1, 2, 3, 4] and everyone.proposals == 0
    nobody = run_module(synthetic_instance(5, 0, seed=2), _config(platform))
    assert nobody.best == [] and nobody.e_solver == 0.0


@pytest.mark.skipif(importlib.util.find_spec("module_1") is None, reason="needs module_1")
def test_pipeline_runs_both_cuda_versions_next_to_the_cpu_platforms(monkeypatch) -> None:
    """!@brief main.py's path: a synthetic instance on every SA platform, nothing recorded."""
    platforms = ["exact_cpu", *_cpu_platforms(), *GPU_PLATFORMS]
    recorded = []
    monkeypatch.setattr(orch.ba, "append_run", lambda record: recorded.append(record))
    config = orch.OrchestratorConfig(platforms=platforms, k=3, seed=11, chains=8, sweeps=300,
                                     T0=2.0, T1=0.02, synthetic_n=14)
    results = orch.Orchestrator(config).run()
    assert [r.platform for r in results] == platforms
    assert all(r.valid and r.best == results[0].best for r in results)
    assert len({r.accepts for r in results[1:]}) == 1  # every annealer decided alike
    assert len(recorded) == len(platforms)
