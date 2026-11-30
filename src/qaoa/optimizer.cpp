/**
 * @file optimizer.cpp
 * @brief InterpCobyla: the p = 1 grid, INTERP and CUDA-Q's COBYLA. See optimizer.hpp.
 */
#include "qaoa/optimizer.hpp"

#include <cudaq.h>
#include <cudaq/optimizers.h>

#include <cmath>
#include <random>
#include <stdexcept>

namespace qaoa {

namespace {

constexpr double kPi = 3.14159265358979323846;

QaoaParams unpack(const std::vector<double>& x) {
    const std::size_t p = x.size() / 2;
    return {{x.begin(), x.begin() + p}, {x.begin() + p, x.end()}};
}

std::vector<double> pack(const QaoaParams& a) {
    std::vector<double> x = a.gammas;
    x.insert(x.end(), a.betas.begin(), a.betas.end());
    return x;
}

// One COBYLA run from `start`; counts evaluations into `evals`.
OptimizeResult cobyla(const CostFn& cost, const QaoaParams& start, int max_evals, int& evals) {
    cudaq::optimizers::cobyla opt;
    opt.max_eval = max_evals;
    opt.initial_parameters = pack(start);
    auto [value, x] = opt.optimize(
        static_cast<int>(2 * start.gammas.size()),
        [&](const std::vector<double>& v, std::vector<double>&) {
            ++evals;
            return cost(unpack(v));
        });
    return {unpack(x), value, 0};
}

}  // namespace

std::vector<double> InterpCobyla::interpolate(const std::vector<double>& prev) {
    const int q = static_cast<int>(prev.size());  // old depth; new depth is q + 1
    std::vector<double> out(q + 1);
    for (int i = 1; i <= q + 1; ++i) {  // 1-based, as in Zhou et al.
        const double left = (i - 1 >= 1) ? prev[i - 2] : 0.0;
        const double right = (i <= q) ? prev[i - 1] : 0.0;
        out[i - 1] = (q == 0) ? 0.0 : (double(i - 1) / q) * left + (double(q - i + 1) / q) * right;
    }
    return out;
}

OptimizeResult InterpCobyla::optimize(const CostFn& cost, int p, uint64_t seed) const {
    if (p < 1) throw std::invalid_argument("QAOA depth p must be >= 1");
    if (s_.grid < 1 || s_.max_evals < 1 || s_.random_starts < 0)
        throw std::invalid_argument("bad optimizer settings");
    int evals = 0;

    // p = 1: grid, then COBYLA from the best point.
    QaoaParams best_grid{{0.0}, {0.0}};
    double best_val = INFINITY;
    for (int a = 0; a < s_.grid; ++a) {
        for (int b = 0; b < s_.grid; ++b) {
            QaoaParams t{{kPi * (a + 0.5) / s_.grid}, {s_.beta_max * (b + 0.5) / s_.grid}};
            const double v = cost(t);
            ++evals;
            if (v < best_val) best_val = v, best_grid = t;
        }
    }
    OptimizeResult best = cobyla(cost, best_grid, s_.max_evals, evals);
    if (best_val < best.cost) best = {best_grid, best_val, 0};  // COBYLA never makes it worse

    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> gamma_dist(0.0, kPi), beta_dist(0.0, s_.beta_max);
    for (int depth = 2; depth <= p; ++depth) {
        QaoaParams interp{interpolate(best.params.gammas), interpolate(best.params.betas)};
        OptimizeResult layer_best = cobyla(cost, interp, s_.max_evals, evals);
        for (int r = 0; r < s_.random_starts; ++r) {
            QaoaParams start;
            for (int l = 0; l < depth; ++l) {
                start.gammas.push_back(gamma_dist(rng));
                start.betas.push_back(beta_dist(rng));
            }
            OptimizeResult cand = cobyla(cost, start, s_.max_evals, evals);
            if (cand.cost < layer_best.cost) layer_best = cand;
        }
        best = layer_best;
    }
    best.evaluations = evals;
    return best;
}

}  // namespace qaoa
