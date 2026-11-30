/**
 * @file encoding.cpp
 * @brief PenaltyEncoding: the proven penalty bound and the penalized QUBO. See encoding.hpp.
 */
#include "qaoa/encoding.hpp"

#include <algorithm>
#include <stdexcept>

namespace qaoa {

PenaltyEncoding::PenaltyEncoding(double multiplier) : multiplier_(multiplier) {
    if (!(multiplier > 1.0))
        throw std::invalid_argument("penalty multiplier must be > 1 (the bound itself is not safe)");
}

double PenaltyEncoding::bound(const CombinationProblem& p) {
    double w_max = 0.0, r_max = 0.0;
    for (int i = 0; i < p.n; ++i) {
        w_max = std::max(w_max, p.w[i]);
        double row = 0.0;
        for (int j = 0; j < p.n; ++j)
            if (j != i) row += p.P[i * p.n + j];
        r_max = std::max(r_max, row);
    }
    return std::max(w_max, p.lambda * r_max);
}

// E(x) = f(x) + A (sum x - k)^2, expanded with x_i^2 = x_i:
//   a_i  = -w_i + A (1 - 2k),  b_ij = lambda P_ij + 2A,  c = A k^2.
Qubo PenaltyEncoding::encode(const CombinationProblem& p) const {
    if (p.k < 0 || p.k > p.n) throw std::invalid_argument("need 0 <= k <= n");
    const double A = penalty(p);
    Qubo q;
    q.n = p.n;
    q.target_ones = p.k;
    q.var_map = p.var_map;
    q.offset = A * p.k * p.k;
    q.a.resize(p.n);
    q.b.assign(static_cast<std::size_t>(p.n) * p.n, 0.0);
    for (int i = 0; i < p.n; ++i) {
        q.a[i] = -p.w[i] + A * (1.0 - 2.0 * p.k);
        for (int j = i + 1; j < p.n; ++j) q.b[i * p.n + j] = p.lambda * p.P[i * p.n + j] + 2.0 * A;
    }
    return q;
}

Qubo UnpenalizedEncoding::encode(const CombinationProblem& p) const {
    if (p.k < 0 || p.k > p.n) throw std::invalid_argument("need 0 <= k <= n");
    Qubo q;
    q.n = p.n;
    q.target_ones = p.k;
    q.var_map = p.var_map;
    q.a.resize(p.n);
    q.b.assign(static_cast<std::size_t>(p.n) * p.n, 0.0);
    for (int i = 0; i < p.n; ++i) {
        q.a[i] = -p.w[i];
        for (int j = i + 1; j < p.n; ++j) q.b[i * p.n + j] = p.lambda * p.P[i * p.n + j];
    }
    return q;
}

}  // namespace qaoa
