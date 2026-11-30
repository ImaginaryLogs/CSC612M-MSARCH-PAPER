"""!
@brief Checks the GPU SA backends (module_4_cuda, platforms "cuda" = v1 thread per chain and
       "cuda_warp" = v2 warp per chain) through the pipeline's Python boundary, against the
       scalar backend decision for decision (paper test T7) and against exact search. The
       kernels have their own standalone test, tests/sa_cuda_test.cpp.
@see docs/modules/cuda-sa.md
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))

import viz_data as vd  # noqa: E402
from data_collectors import synthetic_instance  # noqa: E402
from module_interface import ModuleConfig, run_module  # noqa: E402
from validation import Validator, judge  # noqa: E402

pytest.importorskip("module_2", reason="run scripts/build_native.sh first")
module_4_cuda = pytest.importorskip("module_4_cuda", reason="needs a CUDA build: scripts/build_native.sh with nvcc")

GPU_PLATFORMS = ("cuda", "cuda_warp")


def _cfg(platform: str, **kw) -> ModuleConfig:
    base = dict(platform=platform, seed=7, chains=16, sweeps=200, T0=2.0, T1=0.02)
    base.update(kw)
    return ModuleConfig(**base)


@pytest.mark.parametrize("platform", GPU_PLATFORMS)
@pytest.mark.parametrize("n,k", [(12, 3), (21, 7), (64, 5), (150, 8)])
def test_same_decisions_as_scalar(platform: str, n: int, k: int) -> None:
    inst = synthetic_instance(n, k, seed=n)
    ref = run_module(inst, _cfg("scalar", trace_steps=500))
    got = run_module(inst, _cfg(platform, trace_steps=500))
    assert got.best == ref.best
    assert got.e_solver == ref.e_solver
    assert (got.proposals, got.accepts) == (ref.proposals, ref.accepts)
    assert np.array_equal(np.array(got.extra["trace"]), np.array(ref.extra["trace"]))


@pytest.mark.parametrize("platform", GPU_PLATFORMS)
def test_valid_and_optimal_on_real_data(platform: str) -> None:
    if "no_pk_genes" not in vd.datasets():
        pytest.skip("dataset no_pk_genes not cached")
    inst = vd.load_inputs("no_pk_genes", k=7).instance
    res = run_module(inst, _cfg(platform, chains=256, sweeps=100, T0=1.0, T1=0.01))
    assert len(res.best) == 7
    assert judge(inst, res.best) == pytest.approx(res.e_solver, abs=1e-9)
    opt = Validator(brute_force=True).brute_force(inst)
    assert res.best == sorted(opt.best)
    assert res.e_solver == pytest.approx(opt.e_solver, abs=1e-9)


@pytest.mark.parametrize("platform", GPU_PLATFORMS)
def test_reports_device_timing(platform: str) -> None:
    res = run_module(synthetic_instance(32, 4, seed=1), _cfg(platform))
    assert res.t_kernel > 0 and res.t_h2d >= 0 and res.t_d2h >= 0
    assert res.extra["version"] == (1 if platform == "cuda" else 2)
    assert res.extra["device"]


def test_bad_temperatures_rejected() -> None:
    with pytest.raises(ValueError):
        run_module(synthetic_instance(10, 3), _cfg("cuda", T0=0.1, T1=1.0))
