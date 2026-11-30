/**
 * @file solver.cpp
 * @brief QaoaSolver::solve (the fixed stage order) and the make_solver() factory.
 *        See solver.hpp.
 */
#include "qaoa/solver.hpp"

#include <cudaq.h>

#include <algorithm>
#include <cmath>
#include <chrono>
#include <stdexcept>

namespace qaoa {

namespace {
/// Seconds elapsed since t0.
double seconds_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}
}  // namespace

QaoaSolver::QaoaSolver(std::unique_ptr<Ansatz> ansatz, std::unique_ptr<AngleOptimizer> optimizer,
                       Decoder decoder, QaoaConfig config)
    : ansatz_(std::move(ansatz)), optimizer_(std::move(optimizer)), decoder_(decoder),
      config_(config) {
    if (!ansatz_ || !optimizer_) throw std::invalid_argument("QaoaSolver needs an ansatz and an optimizer");
    if (config_.shots < 1) throw std::invalid_argument("shots must be >= 1");
}

/// The "exact" inner solver (QaoaConfig::inner): every pattern with exactly target_ones
/// ones, in lexicographic order of the chosen positions; the first lowest energy wins.
/// C(m, k) patterns, so meant for decomposition windows (m <= 26).
static SolveReport solve_exact(const Qubo& qubo, SolveReport r) {
    const auto t0 = std::chrono::steady_clock::now();
    const int n = qubo.n;
    const int k = qubo.target_ones;
    Decoded& d = r.decoded;
    if (k < 0 || k > n) return r;  // nothing valid: found stays false
    std::vector<int> pos(k);
    for (int i = 0; i < k; ++i) pos[i] = i;
    std::vector<uint8_t> x(n);
    std::size_t valid = 0;
    while (true) {
        std::fill(x.begin(), x.end(), 0);
        for (int i : pos) x[i] = 1;
        const double e = qubo.energy(x);
        ++valid;
        if (!d.found || e < d.energy - 1e-12) {
            d.found = true;
            d.energy = e;
            d.bits = x;
            d.ties = 0;
        } else if (std::abs(e - d.energy) <= 1e-12) {
            ++d.ties;
        }
        int i = k - 1;  // next combination
        while (i >= 0 && pos[i] == n - k + i) --i;
        if (i < 0) break;
        ++pos[i];
        for (int j = i + 1; j < k; ++j) pos[j] = pos[j - 1] + 1;
    }
    for (int i = 0; i < n; ++i)
        if (d.bits[i]) d.selection.push_back(qubo.var_map[i]);
    std::sort(d.selection.begin(), d.selection.end());
    d.stats.distinct = valid;  // patterns examined; no shots were drawn
    d.stats.mean_valid_energy = d.energy;
    r.expectation = d.energy;
    r.t_sample = seconds_since(t0);
    return r;
}

SolveReport QaoaSolver::solve(const Qubo& qubo) const {
    if (qubo.n < 1) throw std::invalid_argument("QAOA needs at least one free variable");
    if (qubo.n > config_.max_qubits)
        throw std::invalid_argument("QAOA on " + std::to_string(qubo.n) + " qubits exceeds max_qubits=" +
                                    std::to_string(config_.max_qubits) +
                                    " (state vector would not fit); set ModuleConfig.qaoa_window to solve it by "
                                    "Sub-QUBO decomposition");
    SolveReport r;
    r.qubits = qubo.n;
    if (config_.inner == "exact") return solve_exact(qubo, std::move(r));

    // 1. encode the circuit's problem
    const IsingModel model = IsingModel::from_qubo(qubo);
    ansatz_->set_weight(qubo.target_ones);  // used by constraint-preserving circuits (XY mixer)
    ansatz_->bind(model);
    r.two_qubit_gates_per_layer = ansatz_->two_qubit_gates_per_layer();

    // 2. tune the angles on <H>
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<double> history;
    const CostFn cost = [this, &history, &model](const QaoaParams& a) {
        const double c = ansatz_->expectation(a);
        if (config_.record_history) history.push_back(model.scale * c + model.offset);
        return c;
    };
    const OptimizeResult opt = optimizer_->optimize(cost, config_.p, config_.seed);
    r.history = std::move(history);
    r.t_optimize = seconds_since(t0);
    r.params = opt.params;
    r.evaluations = opt.evaluations;
    r.expectation = model.scale * opt.cost + model.offset;

    // 3. sample at the tuned angles and decode
    const auto t1 = std::chrono::steady_clock::now();
    cudaq::set_random_seed(config_.seed);
    const Counts counts = ansatz_->sample(opt.params, config_.shots);
    r.decoded = decoder_.decode(counts, qubo);
    r.t_sample = seconds_since(t1);

    if (config_.record_history) {
        std::vector<std::pair<std::string, std::size_t>> ranked(counts.begin(), counts.end());
        std::sort(ranked.begin(), ranked.end(), [](const auto& x, const auto& y) {
            return x.second != y.second ? x.second > y.second : x.first < y.first;
        });
        if (ranked.size() > config_.top_samples) ranked.resize(config_.top_samples);
        for (const auto& [bits_str, count] : ranked) {
            SolveReport::Sample s;
            s.bits = bits_str;
            s.count = count;
            const std::vector<uint8_t> bits = Decoder::bits_of(bits_str);
            for (int i = 0; i < qubo.n; ++i)
                if (bits[i]) s.selection.push_back(qubo.var_map[i]);
            s.valid = qubo.satisfies_count(bits);
            s.energy = qubo.energy(bits);
            r.top_samples.push_back(std::move(s));
        }
    }
    return r;
}

std::unique_ptr<QaoaSolver> make_solver(const QaoaConfig& config) {
    std::unique_ptr<Ansatz> ansatz;
    if (config.ansatz == "standard") ansatz = std::make_unique<StandardQaoa>();
    else if (config.ansatz == "xy") ansatz = std::make_unique<XYMixerQaoa>();
    else throw std::invalid_argument("unknown ansatz '" + config.ansatz + "' (have: standard, xy)");
    InterpCobylaSettings opt = config.optimizer;
    opt.beta_max = ansatz->beta_max();
    return std::make_unique<QaoaSolver>(std::move(ansatz), std::make_unique<InterpCobyla>(opt), Decoder{},
                                        config);
}

}  // namespace qaoa
