/**
 * @file problem.cpp
 * @brief CombinationProblem::objective, Qubo energy / count / restrict, and the QUBO to
 *        Ising conversion. See problem.hpp.
 */
#include "qaoa/problem.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace qaoa {

double CombinationProblem::objective(const std::vector<int>& selection) const {
    double reward = 0.0, penalty = 0.0;
    for (std::size_t s = 0; s < selection.size(); ++s) {
        const int i = selection[s];
        reward += w[i];
        for (std::size_t t = s + 1; t < selection.size(); ++t) penalty += P[i * n + selection[t]];
    }
    return -reward + lambda * penalty;
}

double Qubo::energy(const std::vector<uint8_t>& x) const {
    double e = offset;
    for (int i = 0; i < n; ++i) {
        if (!x[i]) continue;
        e += a[i];
        for (int j = i + 1; j < n; ++j)
            if (x[j]) e += b[i * n + j];
    }
    return e;
}

bool Qubo::satisfies_count(const std::vector<uint8_t>& x) const {
    return std::count(x.begin(), x.end(), uint8_t{1}) == target_ones;
}

Qubo Qubo::restrict(const std::map<int, int>& fixed) const {
    for (const auto& [i, v] : fixed) {
        if (i < 0 || i >= n || (v != 0 && v != 1))
            throw std::invalid_argument("restrict: fixed must map local indices in [0, n) to 0/1");
    }
    std::vector<int> free_vars;
    for (int i = 0; i < n; ++i)
        if (!fixed.count(i)) free_vars.push_back(i);

    Qubo out;
    out.n = static_cast<int>(free_vars.size());
    out.a.assign(out.n, 0.0);
    out.b.assign(static_cast<std::size_t>(out.n) * out.n, 0.0);
    out.offset = offset;
    out.target_ones = target_ones;

    std::vector<int> ones;  // fixed to 1
    for (const auto& [i, v] : fixed)
        if (v == 1) ones.push_back(i);
    out.target_ones -= static_cast<int>(ones.size());
    for (std::size_t s = 0; s < ones.size(); ++s) {
        out.offset += a[ones[s]];
        for (std::size_t t = s + 1; t < ones.size(); ++t) out.offset += pair(ones[s], ones[t]);
    }
    for (int li = 0; li < out.n; ++li) {
        const int i = free_vars[li];
        out.a[li] = a[i];
        for (int one : ones) out.a[li] += pair(i, one);
        for (int lj = li + 1; lj < out.n; ++lj) out.b[li * out.n + lj] = pair(i, free_vars[lj]);
        out.var_map.push_back(var_map.empty() ? i : var_map[i]);
    }
    return out;
}

IsingModel IsingModel::from_qubo(const Qubo& q) {
    IsingModel m;
    m.n = q.n;
    m.var_map = q.var_map;
    m.h.assign(q.n, 0.0);
    double c = q.offset;
    for (int i = 0; i < q.n; ++i) {
        m.h[i] -= q.a[i] / 2.0;
        c += q.a[i] / 2.0;
        for (int j = i + 1; j < q.n; ++j) {
            const double bij = q.b[i * q.n + j];
            if (bij == 0.0) continue;
            m.h[i] -= bij / 4.0;
            m.h[j] -= bij / 4.0;
            c += bij / 4.0;
            m.couplings.push_back({i, j, bij / 4.0});
        }
    }
    double scale = 0.0;
    for (double v : m.h) scale = std::max(scale, std::abs(v));
    for (const auto& cp : m.couplings) scale = std::max(scale, std::abs(cp.J));
    if (scale == 0.0) scale = 1.0;  // constant problem: nothing to normalise
    for (double& v : m.h) v /= scale;
    for (auto& cp : m.couplings) cp.J /= scale;
    m.scale = scale;
    m.offset = c;
    return m;
}

double IsingModel::energy(const std::vector<uint8_t>& x) const {
    double e = 0.0;
    for (int i = 0; i < n; ++i) e += h[i] * (x[i] ? -1.0 : 1.0);
    for (const auto& cp : couplings) e += cp.J * (x[cp.i] == x[cp.j] ? 1.0 : -1.0);
    return scale * e + offset;
}

}  // namespace qaoa
