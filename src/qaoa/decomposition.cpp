/**
 * @file decomposition.cpp
 * @brief Sub-QUBO decomposition: IdentityDecomposer, TeamWindowDecomposer, GreedyMerger,
 *        greedy_start() and the DecomposedSolver loop. See decomposition.hpp.
 */
#include "qaoa/decomposition.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>

namespace qaoa {

namespace {

/// Wraps Qubo::restrict(): fixes `fixed` and records the parent local indices in var_map.
SubProblem make_sub(const Qubo& qubo, std::map<int, int> fixed) {
    SubProblem sub;
    sub.qubo = qubo.restrict(fixed);
    sub.qubo.var_map.clear();
    for (int i = 0; i < qubo.n; ++i)
        if (!fixed.count(i)) sub.qubo.var_map.push_back(i);  // restrict keeps this order
    sub.fixed = std::move(fixed);
    return sub;
}

/// Indices set to 1 in x.
std::vector<int> ones_of(const std::vector<uint8_t>& x) {
    std::vector<int> out;
    for (int i = 0; i < static_cast<int>(x.size()); ++i)
        if (x[i]) out.push_back(i);
    return out;
}

}  // namespace

// ---- IdentityDecomposer --------------------------------------------------------------

std::vector<SubProblem> IdentityDecomposer::split(const Qubo& qubo, const GlobalState&, int) const {
    return {make_sub(qubo, {})};
}

// ---- greedy_start --------------------------------------------------------------------

GlobalState greedy_start(const Qubo& qubo) {
    if (qubo.target_ones < 0 || qubo.target_ones > qubo.n)
        throw std::invalid_argument("greedy_start: target_ones must be in [0, n]");
    GlobalState s;
    s.x.assign(qubo.n, 0);
    std::vector<double> gain(qubo.a.begin(), qubo.a.end());  // energy change if i is set
    for (int step = 0; step < qubo.target_ones; ++step) {
        int pick = -1;
        for (int i = 0; i < qubo.n; ++i)
            if (!s.x[i] && (pick < 0 || gain[i] < gain[pick])) pick = i;
        s.x[pick] = 1;
        for (int i = 0; i < qubo.n; ++i)
            if (i != pick) gain[i] += qubo.pair(i, pick);
    }
    s.energy = qubo.energy(s.x);
    return s;
}

GlobalState random_start(const Qubo& qubo, uint64_t seed) {
    if (qubo.target_ones < 0 || qubo.target_ones > qubo.n)
        throw std::invalid_argument("random_start: target_ones must be in [0, n]");
    std::vector<int> order(qubo.n);
    std::iota(order.begin(), order.end(), 0);
    std::mt19937_64 rng(seed);
    std::shuffle(order.begin(), order.end(), rng);
    GlobalState s;
    s.x.assign(qubo.n, 0);
    for (int t = 0; t < qubo.target_ones; ++t) s.x[order[t]] = 1;
    s.energy = qubo.energy(s.x);
    return s;
}

// ---- TeamWindowDecomposer ------------------------------------------------------------

TeamWindowDecomposer::TeamWindowDecomposer(TeamWindowSettings settings) : s_(settings) {
    if (s_.window < 2) throw std::invalid_argument("team window must be >= 2 variables");
    if (!(s_.greedy_share >= 0.0 && s_.greedy_share <= 1.0))
        throw std::invalid_argument("greedy_share must be in [0, 1]");
}

std::vector<int> TeamWindowDecomposer::window(const Qubo& qubo, const GlobalState& state,
                                              int round) const {
    if (s_.window >= qubo.n) {  // everything fits in one circuit
        std::vector<int> all(qubo.n);
        std::iota(all.begin(), all.end(), 0);
        return all;
    }
    const bool valid = static_cast<int>(state.x.size()) == qubo.n && qubo.satisfies_count(state.x);
    const std::vector<int> team = ones_of(valid ? state.x : greedy_start(qubo).x);
    const int slots = s_.window - static_cast<int>(team.size());
    if (slots < 1)
        throw std::invalid_argument("team window of " + std::to_string(s_.window) +
                                    " variables cannot hold the team of " +
                                    std::to_string(team.size()) + " plus one other; use window > k");

    // Outsiders by impact: g_j = a_j + sum_{i in team} b_ij, lowest first (ties: index).
    std::vector<uint8_t> in_team(qubo.n, 0);
    for (int i : team) in_team[i] = 1;
    std::vector<std::pair<double, int>> ranked;
    for (int j = 0; j < qubo.n; ++j) {
        if (in_team[j]) continue;
        double g = qubo.a[j];
        for (int i : team) g += qubo.pair(i, j);
        ranked.emplace_back(g, j);
    }
    std::sort(ranked.begin(), ranked.end());

    const int n_greedy = std::min<int>(slots, static_cast<int>(std::lround(slots * s_.greedy_share)));
    std::vector<int> chosen = team;
    for (int r = 0; r < n_greedy; ++r) chosen.push_back(ranked[r].second);

    // The rest at random from the remaining outsiders, different every round.
    std::vector<int> pool;
    for (std::size_t r = n_greedy; r < ranked.size(); ++r) pool.push_back(ranked[r].second);
    std::mt19937_64 rng(s_.seed ^ (0x9E3779B97F4A7C15ULL * static_cast<uint64_t>(round + 1)));
    std::shuffle(pool.begin(), pool.end(), rng);
    pool.resize(std::min<std::size_t>(pool.size(), static_cast<std::size_t>(slots - n_greedy)));
    chosen.insert(chosen.end(), pool.begin(), pool.end());

    std::sort(chosen.begin(), chosen.end());
    return chosen;
}

std::vector<SubProblem> TeamWindowDecomposer::split(const Qubo& qubo, const GlobalState& state,
                                                    int round) const {
    const std::vector<int> free_vars = window(qubo, state, round);
    std::vector<uint8_t> is_free(qubo.n, 0);
    for (int i : free_vars) is_free[i] = 1;
    std::map<int, int> fixed;
    for (int i = 0; i < qubo.n; ++i)
        if (!is_free[i]) fixed[i] = 0;  // the team is inside the window, so outsiders stay out
    return {make_sub(qubo, std::move(fixed))};
}

// ---- GreedyMerger --------------------------------------------------------------------

bool GreedyMerger::merge(const Qubo& qubo, const std::vector<SubProblem>& subs,
                         const std::vector<SolveReport>& reports, GlobalState& state) const {
    bool changed = false;
    for (std::size_t s = 0; s < subs.size(); ++s) {
        const Decoded& d = reports[s].decoded;
        if (!d.found) continue;
        GlobalState cand = state;
        for (int li = 0; li < subs[s].qubo.n; ++li) cand.x[subs[s].qubo.var_map[li]] = d.bits[li];
        for (const auto& [i, v] : subs[s].fixed) cand.x[i] = static_cast<uint8_t>(v);
        if (!qubo.satisfies_count(cand.x)) continue;
        cand.energy = qubo.energy(cand.x);
        const bool state_valid = qubo.satisfies_count(state.x);
        if (!state_valid || cand.energy < state.energy - 1e-12) {
            state = std::move(cand);
            changed = true;
        }
    }
    return changed;
}

// ---- DecomposedSolver ----------------------------------------------------------------

DecomposedSolver::DecomposedSolver(std::unique_ptr<Decomposer> d, std::unique_ptr<Merger> m,
                                   const QaoaSolver& inner, int max_rounds, int patience)
    : decomposer_(std::move(d)), merger_(std::move(m)), inner_(inner), max_rounds_(max_rounds),
      patience_(patience) {
    if (!decomposer_ || !merger_) throw std::invalid_argument("DecomposedSolver needs a decomposer and a merger");
    if (max_rounds_ < 1) throw std::invalid_argument("max_rounds must be >= 1");
    if (patience_ < 1) throw std::invalid_argument("patience must be >= 1");
}

DecomposedReport DecomposedSolver::solve(const Qubo& qubo, GlobalState start) const {
    if (static_cast<int>(start.x.size()) != qubo.n) start.x.assign(qubo.n, 0);
    start.energy = qubo.energy(start.x);
    DecomposedReport out;
    out.start_energy = start.energy;
    out.state = std::move(start);
    int idle = 0;
    for (int round = 0; round < max_rounds_; ++round) {
        ++out.rounds;
        const auto subs = decomposer_->split(qubo, out.state, round);
        std::vector<SolveReport> reports;
        reports.reserve(subs.size());
        for (const auto& sub : subs) reports.push_back(inner_.solve(sub.qubo));
        const bool changed = merger_->merge(qubo, subs, reports, out.state);
        out.round_energies.push_back(out.state.energy);
        out.reports.insert(out.reports.end(), reports.begin(), reports.end());
        if (changed) {
            ++out.improvements;
            idle = 0;
        } else if (++idle >= patience_) {
            break;
        }
    }
    out.found = qubo.satisfies_count(out.state.x);
    return out;
}

}  // namespace qaoa
