"""!
@brief Cross-checks the GPU exact search (exact_cuda, module_4_cuda) against exact_cpu:
       the same best team, the same energy bit for bit, and the same tie count.
@see docs/modules/exact-cuda.md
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
from validation import judge  # noqa: E402

pytest.importorskip("module_1", reason="run scripts/build_native.sh first")
pytest.importorskip("module_4_cuda", reason="needs a CUDA build: scripts/build_native.sh with nvcc")


def _both(inst: Instance, **cfg):
    cpu = run_module(inst, ModuleConfig(platform="exact_cpu"))
    gpu = run_module(inst, ModuleConfig(platform="exact_cuda", **cfg))
    return cpu, gpu


def _same(cpu, gpu) -> None:
    assert gpu.best == cpu.best
    assert gpu.e_solver == cpu.e_solver  # bit-identical, not approximately
    assert gpu.ties == cpu.ties
    assert gpu.proposals == cpu.proposals


@pytest.mark.parametrize("n,k", [(6, 2), (10, 3), (16, 5), (21, 7), (30, 4), (40, 5), (5, 5), (7, 1)])
def test_matches_exact_cpu_on_synthetic(n: int, k: int) -> None:
    cpu, gpu = _both(synthetic_instance(n, k, seed=3))
    _same(cpu, gpu)
    assert gpu.proposals == comb(n, k)


@pytest.mark.parametrize("dataset,k", [("all_targets", 3), ("all_targets", 5), ("no_pk_genes", 3),
                                       ("no_pk_genes", 7)])
def test_matches_exact_cpu_on_real_instances(dataset: str, k: int) -> None:
    if dataset not in vd.datasets():
        pytest.skip(f"dataset {dataset} not cached")
    _same(*_both(vd.load_inputs(dataset, k=k).instance))


def test_ties_and_first_team_win() -> None:
    """!@brief All-equal weights, no penalty: every team ties, and the first one, [0..k-1], wins."""
    n, k = 12, 4
    inst = Instance(id="ties", n=n, k=k, lam=1.0, w=np.ones(n, np.float32), P=np.zeros((n, n), np.float32))
    cpu, gpu = _both(inst)
    _same(cpu, gpu)
    assert gpu.best == [0, 1, 2, 3] and gpu.ties == comb(n, k)


@pytest.mark.parametrize("blocks", [2, 3, 7, 64])
def test_answer_does_not_depend_on_the_launch_shape(blocks: int) -> None:
    inst = synthetic_instance(24, 4, seed=5)
    _same(*_both(inst, chains=blocks))


def test_split_into_many_launches() -> None:
    """!
    @brief 2 blocks make the first launch 131,072 teams, so these searches take several
           launches: the answer must not change, even when teams tie across launches.
    """
    cpu, gpu = _both(synthetic_instance(80, 4, seed=9), chains=2)  # 1.6 M teams
    _same(cpu, gpu)
    assert gpu.extra["launches"] >= 3
    n, k = 60, 4
    ties = Instance(id="ties", n=n, k=k, lam=1.0, w=np.ones(n, np.float32), P=np.zeros((n, n), np.float32))
    cpu, gpu = _both(ties, chains=2)  # all 487,635 teams tie
    _same(cpu, gpu)
    assert gpu.extra["launches"] >= 2 and gpu.best == [0, 1, 2, 3] and gpu.ties == comb(n, k)


def test_global_memory_path_for_large_n() -> None:
    """!@brief n = 150: P (90 KB) no longer fits in shared memory, so the kernel reads it from global."""
    inst = synthetic_instance(150, 2, seed=1)
    cpu, gpu = _both(inst)
    _same(cpu, gpu)
    assert judge(inst, gpu.best) == pytest.approx(gpu.e_solver, abs=1e-5)


def test_k_zero_and_infeasible() -> None:
    gpu = run_module(synthetic_instance(5, 0, seed=1), ModuleConfig(platform="exact_cuda"))
    assert gpu.best == [] and gpu.e_solver == 0.0 and gpu.ties == 1
    inst = synthetic_instance(5, 3, seed=1)
    inst.k = 6
    with pytest.raises(ValueError):
        run_module(inst, ModuleConfig(platform="exact_cuda"))
