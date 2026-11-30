"""!
@brief The evaluation pipeline: the timing method, the temperature settings, time to answer,
       peak memory, the Nsight reader, and a tiny end-to-end run.
@see docs/modules/evaluation.md
"""
from __future__ import annotations

import json
import math
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))

import benchmark_analysis as ba  # noqa: E402
import eval_protocol as ep  # noqa: E402
import evaluate  # noqa: E402
import nsight_report  # noqa: E402
from data_collectors import synthetic_instance  # noqa: E402
from module_interface import ModuleConfig, RunResultsMessage, run_module  # noqa: E402
from validation import judge  # noqa: E402

pytest.importorskip("module_1", reason="run scripts/build_native.sh first")
pytest.importorskip("module_2", reason="run scripts/build_native.sh first")


def _fake(platform="scalar", chains=1, seed=0, t=0.01, energy=-1.0, **extra) -> RunResultsMessage:
    return RunResultsMessage(instance_id="synthetic_n8_k2_seed1", platform=platform, seed=seed,
                             chains=chains, sweeps=10, best=[0, 1], e_solver=energy, n=8, k=2,
                             t_kernel=t, proposals=80 * chains, accepts=8, extra=dict(extra))


# ---- the timing method ----------------------------------------------------------------------

def test_spread_is_median_and_quartiles() -> None:
    s = ep.spread([float(x) for x in range(1, 11)])
    assert s == {"median": 5.5, "q1": 3.25, "q3": 7.75, "iqr": 4.5}


def test_measure_warms_up_then_times_each_run() -> None:
    calls = []

    def run(instance, config):
        calls.append(config.seed)
        # the two warm-ups are slow; they must not be counted
        return _fake(t=100.0 if len(calls) <= 2 else len(calls) * 1e-3, t_total=0.0)

    inst = synthetic_instance(8, 2, seed=1)
    woken = []
    summary, runs = ep.measure(inst, ModuleConfig(platform="scalar", seed=5), run=run,
                               wake=lambda: woken.append(len(calls)))
    assert woken == [0]  # once, before the warm-ups
    assert len(calls) == 12 and len(runs) == 10 and set(calls) == {5}
    assert summary["solve_median"] == pytest.approx(np.median([i * 1e-3 for i in range(3, 13)]))
    assert summary["msteps_per_s_solve"] == pytest.approx(80 / summary["solve_median"] / 1e6)
    assert summary["same_answer_every_run"]


def test_gpu_times_are_kept_apart() -> None:
    r = _fake("cuda", t=0.2, t_solve_wall=0.5, t_total=0.6)
    r.t_h2d, r.t_d2h = 0.01, 0.02
    assert ep.times_of(r) == {"kernel": 0.2, "copies": pytest.approx(0.03), "solve": 0.5, "total": 0.6}
    exact = _fake("exact_cuda", t=0.2)  # no whole-call timer: kernel + copies
    exact.t_h2d = 0.05
    assert ep.times_of(exact)["solve"] == pytest.approx(0.25)


def test_cpu_setup_and_per_chain_time_are_separated() -> None:
    setup, per_chain = ep.fit_setup(1, 0.030 + 0.002, 64, 0.030 + 64 * 0.002)
    assert setup == pytest.approx(0.030) and per_chain == pytest.approx(0.002)
    # with many chains the setup hardly counts: 1000 proposals a chain, 2 ms each
    assert ep.rate_at(setup, per_chain, 8, 1000) == pytest.approx(8000 / 0.046 / 1e6)
    assert ep.rate_at(setup, per_chain, 10**6, 1000) == pytest.approx(0.5, rel=1e-3)


# ---- temperatures ------------------------------------------------------------------------------

def test_uphill_deltas_are_real_energy_changes() -> None:
    inst = synthetic_instance(7, 3, seed=4)
    every = set()
    for team in combinations(range(inst.n), inst.k):
        for i in team:
            for j in set(range(inst.n)) - set(team):
                new = sorted(set(team) - {i} | {j})
                every.add(round(judge(inst, new) - judge(inst, list(team)), 5))
    deltas = ep.uphill_deltas(inst, samples=500)
    assert deltas.min() > 0
    assert {round(float(d), 5) for d in deltas} <= every


@pytest.mark.parametrize("n,k", [(16, 8), (128, 3), (512, 8)])
def test_calibrated_temperatures_accept_80_then_0_1_percent(n: int, k: int) -> None:
    inst = synthetic_instance(n, k, seed=2026)
    t0, t1 = ep.calibrate_temperatures(inst)
    assert t0 >= t1 > 0
    fresh = ep.uphill_deltas(inst, samples=20000, seed=1)  # swaps it was not fitted on
    assert np.exp(-fresh / t0).mean() == pytest.approx(0.8, abs=0.01)
    assert np.exp(-fresh / t1).mean() == pytest.approx(0.001, abs=0.0008)


# ---- time to answer ---------------------------------------------------------------------------

def test_repeats_needed() -> None:
    assert evaluate.repeats_needed(1.0) == 1
    assert evaluate.repeats_needed(0.5) == 7
    assert math.isinf(evaluate.repeats_needed(0.0))


def test_time_to_answer_can_use_end_to_end_time() -> None:
    runs = []
    for seed, t_end in enumerate([0.3, 0.3, 0.3], 1):
        r = _fake(seed=seed, t=0.001, energy=-1.0)
        r.extra["e_optimal"] = -1.0
        row = ep.record(r)
        row["t_end_to_end"] = t_end
        runs.append(row)
    df = pd.DataFrame(runs)
    assert ba.time_to_answer(df).iloc[0]["t_answer"] == pytest.approx(0.001)
    assert ba.time_to_answer(df, time_column="t_end_to_end").iloc[0]["t_answer"] == pytest.approx(0.3)


def test_tuning_skips_settings_that_cannot_win() -> None:
    """!@brief 1 chain: p = 1/2, so 7 runs of 10 ms; 4 chains: always right, 40 ms; 16 chains
    take 160 ms for one run, which already loses, so they and 64 are not run."""
    calls = []

    def run(instance, config):
        calls.append(config.chains)
        energy = -2.0 if config.chains >= 4 or config.seed % 2 == 0 else -1.0
        return _fake(chains=config.chains, seed=config.seed, t=0.01 * config.chains, energy=energy)

    runs, skipped = evaluate.tune_time_to_answer(
        synthetic_instance(8, 2, seed=1), "scalar", [1, 4, 16, 64], 10, (1.0, 0.1), -2.0, 4, run=run)
    assert [r.chains for r in runs] == [1] * 4 + [4] * 4
    assert [s["chains"] for s in skipped] == [16]
    assert calls.count(16) == ep.WARMUPS and 64 not in calls


def test_agreement_reports_what_differs() -> None:
    a, b = _fake(), _fake()
    assert evaluate.compare_runs(a, b) == []
    b.accepts += 1
    a.extra["trace"], b.extra["trace"] = [[1, 0]], [[1, 1]]
    assert evaluate.compare_runs(a, b) == ["proposal or accept count", "accept/reject decisions"]


# ---- the quantum solver (no CUDA-Q needed: the runs are faked) ----------------------------------

def test_qaoa_runs_warm_up_with_seed_1_then_once_per_seed() -> None:
    calls = []

    def run(instance, config):
        calls.append(config.seed)
        return _fake("qaoa", seed=config.seed, t=0.1 * config.seed, energy=-1.0)

    runs, same = evaluate.measure_qaoa(synthetic_instance(8, 2, seed=1), {}, 3, run=run)
    assert calls == [1] * ep.WARMUPS + [1, 2, 3]
    assert [r.seed for r in runs] == [1, 2, 3] and same


def test_qaoa_notices_a_seeded_run_that_does_not_repeat() -> None:
    answers = iter([-1.0, -2.0, -2.0, -2.0, -2.0])  # the first warm-up differs
    _, same = evaluate.measure_qaoa(synthetic_instance(8, 2, seed=1), {}, 2,
                                    run=lambda instance, config: _fake("qaoa", energy=next(answers)))
    assert not same


def test_qaoa_summary_counts_hits_and_misses() -> None:
    inst = synthetic_instance(8, 2, seed=1)
    runs = [_fake("qaoa", seed=s, t=t, energy=e, valid_share=0.5, qubits=8)
            for s, t, e in [(1, 0.2, -2.0), (2, 0.4, -1.0), (3, 0.6, -2.0 + 1e-6), (4, 0.8, math.nan)]]
    row = evaluate.qaoa_summary(inst, "standard", "QAOA standard, one circuit", runs, True, -2.0, "exact")
    assert (row["successes"], row["seeds"], row["runs_without_a_valid_team"]) == (2, 4, 1)
    assert row["solve_median"] == pytest.approx(0.5) and row["qubits"] == 8
    assert row["t_answer"] == pytest.approx(0.5 * evaluate.repeats_needed(0.5))
    assert row["best_energy"] == -2.0 and "start_energy" not in row


def test_qaoa_window_always_leaves_room_outside_the_team() -> None:
    assert [evaluate.qaoa_window_for(k) for k in (3, 5, 7, 8, 12)] == [10, 10, 12, 12, 16]


# ---- peak memory -------------------------------------------------------------------------------

def test_scalar_peak_memory_is_exactly_its_allocations() -> None:
    n, k, sweeps = 128, 3, 20
    r = run_module(synthetic_instance(n, k, seed=1),
                   ModuleConfig(platform="scalar", chains=5, sweeps=sweeps, T0=2.0, T1=0.02))
    # sa_scalar.c: w, lambda*P, temps; one chain's order, g and best_team (reused by all)
    expected = 4 * n + 4 * n * n + 4 * sweeps + 4 * n + 4 * n + 4 * (k + 1)
    assert r.extra["mem_host_bytes"] == expected


def test_avx2_peak_memory_is_exactly_its_allocations() -> None:
    pytest.importorskip("module_2_avx", reason="the AVX2 module is not built")
    n, k, sweeps = 130, 5, 20
    r = run_module(synthetic_instance(n, k, seed=1),
                   ModuleConfig(platform="avx2", chains=3, sweeps=sweeps, T0=2.0, T1=0.02))
    stride = (n + 7) // 8 * 8
    # sa_avx2.c: padded w and lambda*P, the L table, temps; g, order (n + 1), best_team
    expected = 4 * stride + 4 * n * stride + 4 * 4096 + 4 * sweeps + 4 * stride + 4 * (n + 1) + 4 * (k + 1)
    assert r.extra["mem_host_bytes"] == expected


def test_cuda_v1_gpu_memory_is_exactly_its_buffers() -> None:
    module = pytest.importorskip("module_4_cuda", reason="needs a CUDA build")
    if not module.device_name():
        pytest.skip("no CUDA device")
    n, k, chains, sweeps = 130, 3, 100, 20
    r = run_module(synthetic_instance(n, k, seed=1),
                   ModuleConfig(platform="cuda", chains=chains, sweeps=sweeps, T0=2.0, T1=0.02))
    row = (n + 3) // 4 * 4
    buffers = [(n * row, 4), (n, 4), (sweeps, 4), (4096, 4), (row * chains, 4), (chains, 4),
               (chains, 4), (n * chains, 4), (k * chains, 4), (chains, 4), (chains, 8), (0, 1)]
    # every buffer asks for its elements plus one spare element
    assert r.extra["mem_device_bytes"] == sum(count * item + item for count, item in buffers)
    assert r.extra["mem_host_bytes"] > 4 * n * row


def test_memory_in_a_fresh_process(tmp_path: Path) -> None:
    inst = ep.large_problem(512, 3)
    folder = ep.save_arrays(inst, tmp_path)
    row = ep.memory_in_subprocess({"n": 512, "k": 3, "platform": "scalar", "chains": 1,
                                   "sweeps": 20, "T0": 2.0, "T1": 0.02, "arrays": str(folder)})
    assert row["mem_host_bytes"] > 4 * 512 * 512
    # the operating system sees the solver's lambda*P (1 MiB) too
    assert row["process_working_set_growth"] > 512 * 1024


# ---- Nsight Compute reports -------------------------------------------------------------------

def test_nsight_reports_are_read_with_their_units(tmp_path: Path) -> None:
    header = '"ID","Section Name","Metric Name","Metric Unit","Metric Value"\n'
    rows = [("GPU Speed Of Light Throughput", "Duration", "us", "1,250"),
            ("Memory Workload Analysis", "Memory Throughput", "Mbyte/s", "2,000"),
            ("GPU Speed Of Light Throughput", "DRAM Throughput", "%", "0.2"),
            ("Occupancy", "Achieved Occupancy", "%", "14.9")]
    body = "".join(f'"0","{a}","{b}","{c}","{d}"\n' for a, b, c, d in rows)
    (tmp_path / "v2_n256_early.csv").write_text(header + body, encoding="utf-8")
    (tmp_path / "notes.csv").write_text("a,b\n1,2\n", encoding="utf-8")  # not a report
    table = nsight_report.load(tmp_path)
    assert len(table) == 1
    row = table.iloc[0]
    assert (row["n"], row["phase"], row["platform"]) == (256, "early", "cuda_v2")
    assert row["duration_ms"] == pytest.approx(1.25) and row["dram_gb_per_s"] == pytest.approx(2.0)
    assert row["occupancy_pct"] == pytest.approx(14.9)
    assert nsight_report.load(tmp_path / "missing").empty


# ---- the whole pipeline, tiny ------------------------------------------------------------------

def test_the_pipeline_runs_end_to_end(tmp_path: Path) -> None:
    tiny = {"sizes": [16], "ks": [2, 3], "cpu_chains": [1, 4], "gpu_chains": [1, 64],
            "tta_seeds": 3, "tta_cpu_chains": [1, 4], "tta_gpu_chains": [64],
            "exact_budget_gpu": 1e6, "exact_budget_cpu": 500, "best_known_chains": 64,
            "exact_cpu_timing": [(16, 3)], "exact_gpu_timing": [(16, 3)], "memory_gpu_chains": [8],
            "qaoa_circuits": [(8, 2)], "qaoa_seeds": 2, "qaoa_window_seeds": 1}
    run = evaluate.Evaluation("quick", tmp_path / "out", None, skip_tests=True, nsight=False,
                              ncu_dir=tmp_path / "no-reports", settings=tiny)
    assert run.run() == 0, json.dumps(run.stages, indent=2)
    results = {s["stage"]: s["result"] for s in run.stages}
    assert results["Speed: latency and throughput (proposal timing method)"] == "PASS"
    assert results["Time to answer"] == "PASS" and results["Peak memory"] == "PASS"
    out = tmp_path / "out"
    report = (out / "report.md").read_text(encoding="utf-8")
    for heading in ("## Speed: latency", "## Time to answer", "## Peak memory", "## Reference answers"):
        assert heading in report
    for name in ("timing.csv", "tta.csv", "memory.csv", "settings.json", "agreement.csv"):
        assert (out / name).exists(), name
    problems = json.loads((out / "settings.json").read_text())["problems"]
    assert [p["k"] for p in problems] == [2, 3] and all("reference_energy" in p for p in problems)
    # with a budget of 500 teams for exact_cpu, C(16, 3) = 560 needs a GPU to be exact
    kinds = [p["reference_kind"] for p in problems]
    assert kinds[0] == "exact"
    assert kinds[1] == ("exact" if not run.platforms.get("exact_cuda") else "best known")
    timed = (out / "timing_runs.jsonl").read_text().splitlines()
    assert len(timed) == ep.RUNS * len(pd.read_csv(out / "timing.csv"))
    # where the AVX2 exact search is built, it is timed and checked against exact_cpu
    if not run.platforms["exact_avx2"]:
        assert "exact_avx2" in set(pd.read_csv(out / "exact_timing.csv")["platform"])
        assert pd.read_csv(out / "agreement.csv")["platforms"].str.contains("exact_avx2").any()
        assert "exact, AVX2" in report
    # the quantum stage runs where qaoa is built (WSL/Linux with CUDA-Q), else it is skipped
    if run.platforms["qaoa"]:
        assert results["Quantum solver (QAOA)"] == "SKIP" and "## Quantum solver" not in report
        return
    assert results["Quantum solver (QAOA)"] == "PASS", json.dumps(run.stages, indent=2)
    quantum = pd.read_csv(out / "qaoa.csv")
    # one circuit in both forms at n = 8, and windows on both large problems
    assert sorted(quantum["variant"]) == ["standard", "window", "window", "xy"]
    assert "## Quantum solver (QAOA)" in report and "QAOA windows" in report.split("## Quantum solver")[0]
    assert len(pd.read_csv(out / "qaoa_memory.csv")) == 2
    assert len((out / "qaoa_runs.jsonl").read_text().splitlines()) == 2 * 2 + 2 * 1
