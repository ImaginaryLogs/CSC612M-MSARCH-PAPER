/**
 * @file exact_avx2.cpp
 * @brief The C++ half of the AVX2 exact search: it walks the prefixes of k - 1 drugs, in
 *        itertools.combinations order, and hands each to exact_avx2_scan()
 *        (src/asm/exact_avx2.asm), which scores every last drug four at a time.
 *
 * All teams sharing a prefix are neighbours in that order, with the last drug rising, so
 * the teams are visited in exactly exact_cpu's order and its first-team-wins rule for ties
 * carries over.
 * @see include/exact_avx2.hpp, docs/modules/exact-avx2.md
 */
#include "exact_avx2.hpp"
#include "sa_avx2.h"  // sa_avx2_supported()

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

static_assert(offsetof(ExactAvx2Scan, w) == 0, "S_W");
static_assert(offsetof(ExactAvx2Scan, rows) == 8, "S_ROWS");
static_assert(offsetof(ExactAvx2Scan, terms) == 16, "S_TERMS");
static_assert(offsetof(ExactAvx2Scan, n_rows) == 24, "S_NROWS");
static_assert(offsetof(ExactAvx2Scan, first) == 32, "S_FIRST");
static_assert(offsetof(ExactAvx2Scan, n) == 40, "S_N");
static_assert(offsetof(ExactAvx2Scan, reward) == 48, "S_REWARD");
static_assert(offsetof(ExactAvx2Scan, penalty) == 56, "S_PENALTY");
static_assert(offsetof(ExactAvx2Scan, lam) == 64, "S_LAM");
static_assert(offsetof(ExactAvx2Scan, best) == 72, "S_BEST");
static_assert(offsetof(ExactAvx2Scan, best_last) == 80, "S_BEST_LAST");
static_assert(offsetof(ExactAvx2Scan, ties) == 88, "S_TIES");

namespace combo {

namespace {

/// combo::energy() (src/module_1.cpp) for one team, summed in the same order. Only the
/// first team is scored here; it starts the best, as in solve_exact().
double first_team_energy(const Instance& inst, const std::vector<int>& team) {
    double reward = 0.0;
    for (int i : team) reward += inst.w[static_cast<size_t>(i)];
    double penalty = 0.0;
    for (size_t a = 0; a < team.size(); ++a)
        for (size_t b = a + 1; b < team.size(); ++b)
            penalty += inst.P[static_cast<size_t>(team[a]) * inst.n + team[b]];
    return -reward + inst.lam * penalty;
}

}  // namespace

Result solve_exact_avx2(const Instance& inst) {
    const int n = inst.n, k = inst.k;
    if (n < k || k < 0)
        throw std::invalid_argument("infeasible instance: n=" + std::to_string(n) + " < k=" +
                                    std::to_string(k) + ", no k-combination exists");
    if (inst.w.size() != static_cast<size_t>(n) || inst.P.size() != static_cast<size_t>(n) * n)
        throw std::invalid_argument("exact_avx2: w must have n entries and P n*n");
    if (!sa_avx2_supported())
        throw std::runtime_error("exact_avx2: this CPU or operating system cannot run AVX2 code");

    Result res;
    if (k == 0) {  // one team, the empty one
        res.e_solver = first_team_energy(inst, {});  // -0.0 when lambda < 0, as in exact_cpu
        res.ties = 1;
        res.proposals = 1;
        res.mem_host_bytes = (inst.w.capacity() + inst.P.capacity()) * sizeof(float);
        return res;
    }

    const int m = k - 1;  // the prefix's size
    std::vector<int> prefix(static_cast<size_t>(m));
    for (int a = 0; a < m; ++a) prefix[static_cast<size_t>(a)] = a;
    std::vector<const float*> rows(static_cast<size_t>(m));
    std::vector<double> terms(m > 2 ? static_cast<size_t>(m - 1) * (m - 2) / 2 : 0);

    std::vector<int> best_team(static_cast<size_t>(k));
    for (int i = 0; i < k; ++i) best_team[static_cast<size_t>(i)] = i;

    ExactAvx2Scan scan{};
    scan.w = inst.w.data();
    scan.rows = rows.data();
    scan.terms = terms.data();
    scan.n_rows = m;
    scan.n = n;
    scan.lam = inst.lam;
    scan.best = first_team_energy(inst, best_team);
    scan.ties = 1;
    long long teams = 1;

    for (bool first_prefix = true;; first_prefix = false) {
        // The sums of this prefix that can be done once (see exact_avx2.asm).
        const auto pair = [&](int a, int b) {
            return inst.P[static_cast<size_t>(prefix[static_cast<size_t>(a)]) * n +
                          prefix[static_cast<size_t>(b)]];
        };
        double reward = 0.0;
        for (int a = 0; a < m; ++a) {
            reward += inst.w[static_cast<size_t>(prefix[static_cast<size_t>(a)])];
            rows[static_cast<size_t>(a)] =
                inst.P.data() + static_cast<size_t>(prefix[static_cast<size_t>(a)]) * n;
        }
        double penalty = 0.0;
        for (int b = 1; b < m; ++b) penalty += pair(0, b);
        size_t t = 0;
        for (int a = 1; a < m; ++a)
            for (int b = a + 1; b < m; ++b) terms[t++] = pair(a, b);

        // The very first team (last drug k - 1 of the first prefix) is already scored.
        scan.first = first_prefix ? k : prefix.empty() ? 0 : prefix.back() + 1;
        scan.reward = reward;
        scan.penalty = penalty;
        exact_avx2_scan(&scan);
        if (scan.first < n) teams += n - scan.first;
        if (scan.best_last >= 0) {
            for (int a = 0; a < m; ++a) best_team[static_cast<size_t>(a)] = prefix[static_cast<size_t>(a)];
            best_team.back() = static_cast<int>(scan.best_last);
        }

        // The next prefix: the (k-1)-combinations of [0, n - 1), which leaves room for a
        // last drug, advanced as solve_exact() advances its teams.
        int i = m - 1;
        while (i >= 0 && prefix[static_cast<size_t>(i)] == n - k + i) --i;
        if (i < 0) break;
        ++prefix[static_cast<size_t>(i)];
        for (int j = i + 1; j < m; ++j)
            prefix[static_cast<size_t>(j)] = prefix[static_cast<size_t>(j - 1)] + 1;
    }

    res.best = best_team;
    res.e_solver = scan.best;
    res.ties = scan.ties > static_cast<uint64_t>(std::numeric_limits<int>::max())
                   ? std::numeric_limits<int>::max()
                   : static_cast<int>(scan.ties);
    res.proposals = teams;
    // The copy of the instance (w and P), the prefix and best team, and the prefix's tables.
    res.mem_host_bytes = (inst.w.capacity() + inst.P.capacity()) * sizeof(float) +
                         (prefix.capacity() + best_team.capacity()) * sizeof(int) +
                         rows.capacity() * sizeof(const float*) + terms.capacity() * sizeof(double);
    return res;
}

}  // namespace combo
