/**
 * @file module_3_qaoa.cpp
 * @brief module_3_qaoa: the "qaoa" platform, compiled by CUDA-Q's nvq++ and exposed to
 *        Python as a pybind11 extension.
 *
 * A thin adapter, doing the job src/sa_binding.hpp does for the SA modules: unpack
 * data_collectors.Instance and module_interface.ModuleConfig, run the C++ pipeline
 * (include/qaoa/, sources in src/qaoa/), and pack the dict module_interface.run_module()
 * expects. The whole solve (encoding, every circuit evaluation, the COBYLA loop, sampling,
 * decoding, and any Sub-QUBO decomposition rounds) runs in C++, and t_kernel times exactly
 * that, so it compares fairly with the SA backends.
 *
 * It runs in its own worker process (see module_interface._IsolatedModule).
 * @see docs/modules/qaoa-cudaq.md
 */
#include "qaoa/ansatz.hpp"
#include "qaoa/decomposition.hpp"
#include "qaoa/encoding.hpp"
#include "qaoa/solver.hpp"

#include <cudaq.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <map>
#include <string>

namespace py = pybind11;

#ifndef AD_CUDAQ_TARGET
#define AD_CUDAQ_TARGET "unknown"
#endif

namespace {

/// A contiguous float64 view of a numpy array (converted if needed).
using DoubleArray = py::array_t<double, py::array::c_style | py::array::forcecast>;

/**
 * @brief obj.name, or `fallback` when obj has no such attribute or it is None.
 * Lets older ModuleConfig objects without the newer qaoa_* fields still work.
 */
template <typename T>
T attr_or(const py::object& obj, const char* name, T fallback) {
    if (!py::hasattr(obj, name)) return fallback;
    py::object v = obj.attr(name);
    return v.is_none() ? fallback : v.cast<T>();
}

/**
 * @brief data_collectors.Instance -> CombinationProblem (identity var_map).
 * @throws std::invalid_argument on wrong shapes, or on w or P negative or not finite.
 */
qaoa::CombinationProblem unpack_instance(const py::object& instance) {
    qaoa::CombinationProblem p;
    p.n = instance.attr("n").cast<int>();
    p.k = instance.attr("k").cast<int>();
    p.lambda = instance.attr("lam").cast<double>();
    DoubleArray w(instance.attr("w")), P(instance.attr("P"));
    if (w.ndim() != 1 || w.shape(0) != p.n) throw std::invalid_argument("instance.w must have shape (n,)");
    if (P.ndim() != 2 || P.shape(0) != p.n || P.shape(1) != p.n)
        throw std::invalid_argument("instance.P must have shape (n, n)");
    p.w.assign(w.data(), w.data() + p.n);
    p.P.assign(P.data(), P.data() + static_cast<std::size_t>(p.n) * p.n);
    for (double v : p.w)
        if (!std::isfinite(v) || v < 0) throw std::invalid_argument("instance.w must be finite and >= 0");
    for (double v : p.P)
        if (!std::isfinite(v) || v < 0) throw std::invalid_argument("instance.P must be finite and >= 0");
    p.var_map.resize(p.n);
    for (int i = 0; i < p.n; ++i) p.var_map[i] = i;
    return p;
}

/**
 * @brief module_interface.ModuleConfig -> QaoaConfig. None (or a missing field) keeps
 *        the C++ default.
 * @throws std::invalid_argument on qaoa_window < 0 or an unknown qaoa_start.
 */
qaoa::QaoaConfig unpack_config(const py::object& config) {
    qaoa::QaoaConfig c;
    c.p = attr_or<int>(config, "qaoa_p", c.p);
    c.penalty_mult = attr_or<double>(config, "qaoa_penalty_mult", c.penalty_mult);
    c.shots = attr_or<std::size_t>(config, "shots", c.shots);
    c.seed = attr_or<uint64_t>(config, "seed", c.seed);
    c.optimizer.grid = attr_or<int>(config, "qaoa_grid", c.optimizer.grid);
    c.optimizer.max_evals = attr_or<int>(config, "qaoa_max_evals", c.optimizer.max_evals);
    c.optimizer.random_starts = attr_or<int>(config, "qaoa_random_starts", c.optimizer.random_starts);
    c.record_history = attr_or<bool>(config, "record_process", c.record_history);
    c.decomposition.window = attr_or<int>(config, "qaoa_window", c.decomposition.window);
    c.decomposition.max_rounds = attr_or<int>(config, "qaoa_rounds", c.decomposition.max_rounds);
    c.decomposition.patience = attr_or<int>(config, "qaoa_patience", c.decomposition.patience);
    c.decomposition.start = attr_or<std::string>(config, "qaoa_start", c.decomposition.start);
    c.inner = attr_or<std::string>(config, "qaoa_inner", c.inner);
    c.ansatz = attr_or<std::string>(config, "qaoa_ansatz", c.ansatz);
    c.max_qubits = attr_or<int>(config, "qaoa_max_qubits", c.max_qubits);
    if (c.max_qubits < 1 || c.max_qubits > 40) throw std::invalid_argument("qaoa_max_qubits must be in [1, 40]");
    if (c.ansatz != "standard" && c.ansatz != "xy")
        throw std::invalid_argument("qaoa_ansatz must be 'standard' or 'xy'");
    c.decomposition.restarts = attr_or<int>(config, "qaoa_restarts", c.decomposition.restarts);
    c.decomposition.kicks = attr_or<int>(config, "qaoa_kicks", c.decomposition.kicks);
    c.decomposition.kick_size = attr_or<int>(config, "qaoa_kick_size", c.decomposition.kick_size);
    c.decomposition.rule = attr_or<std::string>(config, "qaoa_window_rule", c.decomposition.rule);
    c.decomposition.impact = attr_or<std::string>(config, "qaoa_impact", c.decomposition.impact);
    if (c.decomposition.restarts < 1) throw std::invalid_argument("qaoa_restarts must be >= 1");
    if (c.decomposition.kicks < 0) throw std::invalid_argument("qaoa_kicks must be >= 0");
    if (c.decomposition.kick_size < 1) throw std::invalid_argument("qaoa_kick_size must be >= 1");
    if (c.inner != "qaoa" && c.inner != "exact")
        throw std::invalid_argument("qaoa_inner must be 'qaoa' or 'exact'");
    if (c.decomposition.window < 0) throw std::invalid_argument("qaoa_window must be >= 0");
    if (c.decomposition.start != "greedy" && c.decomposition.start != "random")
        throw std::invalid_argument("qaoa_start must be 'greedy' or 'random'");
    return c;
}

/**
 * @brief Python entry point: solves one Instance with QAOA.
 *
 * Without config.qaoa_window (or with qaoa_window >= n) the whole instance is one circuit.
 * With a smaller window it runs Sub-QUBO decomposition (TeamWindowDecomposer), starting
 * from the greedy or a random team, and extra["decomposition"] reports the rounds.
 * @param instance A data_collectors.Instance.
 * @param config A module_interface.ModuleConfig with platform "qaoa".
 * @return The dict module_interface.run_module() expects; see docs/modules/qaoa-cudaq.md
 *         for the extra fields.
 * @throws std::runtime_error for another platform; std::invalid_argument (ValueError) for
 *         bad settings or a circuit wider than max_qubits.
 */
py::dict solve(py::object instance, py::object config) {
    const std::string requested = config.attr("platform").cast<std::string>();
    if (requested != "qaoa")
        throw std::runtime_error("module_3_qaoa only implements platform='qaoa', not '" + requested + "'");
    const qaoa::CombinationProblem problem = unpack_instance(instance);
    const qaoa::QaoaConfig cfg = unpack_config(config);

    qaoa::DecomposedReport report;
    bool decomposed = false;
    double A = 0.0;
    int best_restart = 0;
    const auto start = std::chrono::steady_clock::now();
    {
        py::gil_scoped_release unlocked;
        // The XY circuit keeps the count itself, so its QUBO is f with no penalty (sparse
        // couplings); the standard circuit needs the proven penalty.
        qaoa::Qubo qubo;
        if (cfg.ansatz == "xy") {
            qubo = qaoa::UnpenalizedEncoding().encode(problem);
        } else {
            const qaoa::PenaltyEncoding encoding(cfg.penalty_mult);
            A = encoding.penalty(problem);
            qubo = encoding.encode(problem);
        }
        const auto solver = qaoa::make_solver(cfg);
        // Every solve goes through the decomposition layer. Without qaoa_window: Identity,
        // one full-size circuit. With it: team windows of that many qubits, until `patience`
        // rounds bring no improvement (then a kick, if any remain), for each restart.
        const auto& dc = cfg.decomposition;
        if (dc.window > 0 && dc.window < qubo.n) {
            for (int r = 0; r < dc.restarts; ++r) {
                qaoa::TeamWindowSettings tw;
                tw.window = dc.window;
                tw.greedy_share = dc.greedy_share;
                tw.seed = cfg.seed + static_cast<uint64_t>(r);  // r = 0: the original seed
                tw.rule = dc.rule;
                tw.impact = dc.impact;
                const qaoa::DecomposedSolver pipeline(std::make_unique<qaoa::TeamWindowDecomposer>(tw),
                                                      std::make_unique<qaoa::GreedyMerger>(), *solver,
                                                      dc.max_rounds, dc.patience, dc.kicks, dc.kick_size,
                                                      cfg.seed + static_cast<uint64_t>(r));
                // Restart 0 starts as configured; later restarts from fresh random teams.
                qaoa::GlobalState s0 =
                    r > 0 ? qaoa::random_start(qubo, cfg.seed + 1000003ULL * static_cast<uint64_t>(r))
                          : (dc.start == "random" ? qaoa::random_start(qubo, cfg.seed) : qaoa::greedy_start(qubo));
                qaoa::DecomposedReport one = pipeline.solve(qubo, std::move(s0));
                if (r == 0) {
                    report = std::move(one);
                    continue;
                }
                const int rounds = report.rounds + one.rounds;
                const int improvements = report.improvements + one.improvements;
                const int kicks = report.kicks + one.kicks;
                std::vector<qaoa::SolveReport> all = std::move(report.reports);
                all.insert(all.end(), one.reports.begin(), one.reports.end());
                std::vector<std::vector<int>> wins = std::move(report.windows);
                wins.insert(wins.end(), one.windows.begin(), one.windows.end());
                if (one.found && (!report.found || one.state.energy < report.state.energy - 1e-12)) {
                    report = std::move(one);
                    best_restart = r;
                }
                report.rounds = rounds, report.improvements = improvements, report.kicks = kicks;
                report.reports = std::move(all);
                report.windows = std::move(wins);
            }
            decomposed = true;
        } else {
            const qaoa::DecomposedSolver pipeline(std::make_unique<qaoa::IdentityDecomposer>(),
                                                  std::make_unique<qaoa::GreedyMerger>(), *solver);
            report = pipeline.solve(qubo, {});
        }
    }
    const double t_kernel =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();

    std::vector<int> best;
    if (report.found)
        for (int i = 0; i < problem.n; ++i)
            if (report.state.x[i]) best.push_back(problem.var_map[i]);

    // Per-solve diagnostics come from the last sub-solve (the only one without
    // decomposition); counts and times are summed over every sub-solve.
    const qaoa::SolveReport& sub = report.reports.back();
    const qaoa::SampleStats& st = sub.decoded.stats;
    int n_evals = 0, qubits = 0;
    double t_optimize = 0.0, t_sample = 0.0;
    long long valid_shots = 0;
    std::vector<double> history;
    for (const auto& r : report.reports) {
        n_evals += r.evaluations;
        qubits = std::max(qubits, r.qubits);
        t_optimize += r.t_optimize;
        t_sample += r.t_sample;
        valid_shots += static_cast<long long>(r.decoded.stats.valid_shots);
        history.insert(history.end(), r.history.begin(), r.history.end());
    }
    py::dict extra;
    extra["target"] = AD_CUDAQ_TARGET;
    extra["p"] = cfg.p;
    extra["inner"] = cfg.inner;
    extra["ansatz"] = cfg.ansatz;
    extra["penalty_mult"] = cfg.penalty_mult;
    extra["penalty_A"] = A;
    extra["shots"] = cfg.shots;
    extra["qubits"] = qubits;  // the largest circuit
    extra["two_q_gates_per_layer"] = sub.two_qubit_gates_per_layer;
    extra["n_evals"] = n_evals;
    extra["expectation"] = sub.expectation;
    extra["valid_share"] = st.valid_share();
    extra["best_share"] = st.best_share();
    extra["mean_valid_energy"] = st.mean_valid_energy;
    extra["distinct_samples"] = st.distinct;
    extra["gammas"] = sub.params.gammas;
    extra["betas"] = sub.params.betas;
    extra["t_optimize"] = t_optimize;
    extra["t_sample"] = t_sample;
    extra["subproblems"] = report.reports.size();
    extra["rounds"] = report.rounds;
    if (decomposed) {
        py::dict d;
        d["method"] = "team-window";
        d["window"] = cfg.decomposition.window;
        d["start"] = cfg.decomposition.start;
        d["rounds"] = report.rounds;
        d["improvements"] = report.improvements;
        d["start_energy"] = report.start_energy;     // the starting team's f
        d["round_energies"] = report.round_energies;  // f of the team after each round (best restart)
        d["restarts"] = cfg.decomposition.restarts;
        d["best_restart"] = best_restart;
        d["kicks"] = report.kicks;  // summed over restarts
        // every window's drugs (instance indices), all restarts, in order: for coverage diagnostics
        std::vector<std::vector<int>> windows;
        for (const auto& w : report.windows) {
            std::vector<int> drugs;
            for (int v : w) drugs.push_back(problem.var_map[v]);
            windows.push_back(drugs);
        }
        d["windows"] = windows;
        d["rule"] = cfg.decomposition.rule;
        d["impact"] = cfg.decomposition.impact;
        std::vector<double> sub_valid_share, sub_best_energy;
        std::vector<int> sub_evals;
        for (const auto& r : report.reports) {
            sub_valid_share.push_back(r.decoded.stats.valid_share());
            sub_best_energy.push_back(r.decoded.found ? r.decoded.energy : std::nan(""));
            sub_evals.push_back(r.evaluations);
        }
        d["sub_valid_share"] = sub_valid_share;
        d["sub_best_energy"] = sub_best_energy;  // QUBO energy of each window's best valid sample
        d["sub_evals"] = sub_evals;               // splits extra["history"] per sub-solve
        extra["decomposition"] = d;
    }
    if (cfg.record_history) {  // ModuleConfig.record_process: for python/visualize.py
        extra["history"] = history;  // every sub-solve's evaluations, in order
        // the first grid*grid evaluations are the p = 1 grid: gamma = pi (a + 0.5) / grid
        // (row a), beta = (pi / 2) (b + 0.5) / grid (column b); see src/qaoa/optimizer.cpp
        extra["grid"] = cfg.optimizer.grid;
        py::list samples;
        for (const auto& s : sub.top_samples) {
            py::dict d;
            d["bits"] = s.bits;
            d["count"] = s.count;
            d["selection"] = s.selection;
            d["valid"] = s.valid;
            d["energy"] = s.energy;
            samples.append(d);
        }
        extra["top_samples"] = samples;
    }

    py::dict out;
    out["best"] = best;  // empty when no sample was valid; validation marks it invalid
    out["e_solver"] = report.found ? problem.objective(best) : std::nan("");
    out["ties"] = report.found && !decomposed ? sub.decoded.ties : 0;
    out["t_kernel"] = t_kernel;
    out["t_h2d"] = 0.0;  // state lives on the GPU throughout; no explicit transfers to time
    out["t_d2h"] = 0.0;
    // candidate combinations drawn / of them valid, over every sub-solve
    out["proposals"] = static_cast<long long>(cfg.shots) * static_cast<long long>(report.reports.size());
    out["accepts"] = valid_shots;
    out["extra"] = extra;
    return out;
}

// ---- small kernels used only by tests ------------------------------------------------

/// CUDA-Q kernel: an n-qubit GHZ state, measured (load test).
__qpu__ void ghz(int n) {
    cudaq::qvector q(n);
    h(q[0]);
    for (int i = 0; i < n - 1; i++) x<cudaq::ctrl>(q[i], q[i + 1]);
    mz(q);
}

/// CUDA-Q kernel: the basis state |bits>, measured (paper test T6).
__qpu__ void basis_state(std::vector<int> bits) {
    cudaq::qvector q(bits.size());
    for (std::size_t i = 0; i < bits.size(); i++)
        if (bits[i]) x(q[i]);
}

/// @brief cudaq::sample_result -> bitstring counts.
std::map<std::string, std::size_t> to_map(cudaq::sample_result& r) {
    std::map<std::string, std::size_t> out;
    for (auto& [bits, count] : r) out[bits] = count;
    return out;
}

/// @brief Samples an n-qubit GHZ circuit: the CUDA-Q load test (tests/test_cudaq_load.py).
std::map<std::string, std::size_t> sample_ghz(int n, int shots, int seed) {
    if (n < 1 || shots < 1) throw std::invalid_argument("n and shots must be >= 1");
    cudaq::set_random_seed(seed);
    auto r = cudaq::sample(shots, ghz, n);
    return to_map(r);
}

/**
 * @brief Paper test T6: prepares |bits>, samples it and returns what the decoder reads
 *        back (the indices of the 1s). Checks that character i of a bitstring is qubit i.
 */
std::vector<int> decode_basis(std::vector<int> bits) {
    if (bits.empty()) throw std::invalid_argument("bits must be non-empty");
    auto r = cudaq::sample(16, basis_state, bits);
    auto counts = to_map(r);
    if (counts.size() != 1) throw std::runtime_error("basis state did not sample deterministically");
    std::vector<int> sel;
    const auto decoded = qaoa::Decoder::bits_of(counts.begin()->first);
    for (std::size_t i = 0; i < decoded.size(); ++i)
        if (decoded[i]) sel.push_back(static_cast<int>(i));
    return sel;
}

}  // namespace

PYBIND11_MODULE(module_3_qaoa, m) {
    m.doc() = "QAOA via CUDA-Q (nvq++): solve(instance, config) for platform 'qaoa'.";
    m.def("solve", &solve, py::arg("instance"), py::arg("config"),
          "Solves one Instance with QAOA; returns the dict module_interface.run_module() expects.");
    m.def("penalty_bound", [](py::object instance) {
        return qaoa::PenaltyEncoding::bound(unpack_instance(instance)); },
          "max(w_max, lambda * R_max): the smallest safe penalty A (formulation.tex).");
    m.def("sample_ghz", &sample_ghz, py::arg("n"), py::arg("shots") = 1000, py::arg("seed") = 0,
          py::call_guard<py::gil_scoped_release>(), "Samples an n-qubit GHZ circuit (load test).");
    m.def("decode_basis", &decode_basis, py::arg("bits"),
          "Prepares |bits>, samples, decodes: must return the indices of the 1s (test T6).");
    m.def("sample_dicke", [](int n, int k, int shots, int seed) {
              cudaq::set_random_seed(seed);
              return qaoa::XYMixerQaoa::sample_dicke(n, k, static_cast<std::size_t>(shots)); },
          py::arg("n"), py::arg("k"), py::arg("shots") = 20000, py::arg("seed") = 0,
          py::call_guard<py::gil_scoped_release>(),
          "Samples the bare Dicke state |D^n_k> used by the XY ansatz (tests).");
    m.def("target", [] { return std::string(AD_CUDAQ_TARGET); },
          "Name of the CUDA-Q simulation target this module was built for.");
}
