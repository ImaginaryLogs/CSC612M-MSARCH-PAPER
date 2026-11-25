/**
 * @file solver.cpp
 * @brief QaoaSolver::solve (the fixed stage order) and the make_solver() factory.
 *        See solver.hpp.
 */
#include "qaoa/solver.hpp"

#include <cudaq.h>

#include <algorithm>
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

SolveReport QaoaSolver::solve(const Qubo& qubo) const {
    if (qubo.n < 1) throw std::invalid_argument("QAOA needs at least one free variable");
    if (qubo.n > config_.max_qubits)
        throw std::invalid_argument("QAOA on " + std::to_string(qubo.n) + " qubits exceeds max_qubits=" +
                                    std::to_string(config_.max_qubits) +
                                    " (state vector would not fit); set ModuleConfig.qaoa_window to solve it by "
                                    "Sub-QUBO decomposition");
    SolveReport r;
    r.qubits = qubo.n;

    // 1. encode the circuit's problem
    const IsingModel model = IsingModel::from_qubo(qubo);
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
    else throw std::invalid_argument("unknown ansatz '" + config.ansatz + "' (have: standard)");
    return std::make_unique<QaoaSolver>(std::move(ansatz),
                                        std::make_unique<InterpCobyla>(config.optimizer),
                                        Decoder{}, config);
}

}  // namespace qaoa
