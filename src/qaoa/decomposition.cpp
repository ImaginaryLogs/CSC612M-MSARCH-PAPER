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
    if (s_.rule != "random" && s_.rule != "rotate")
        throw std::invalid_argument("window rule must be 'random' or 'rotate'");
    if (s_.impact != "join" && s_.impact != "swap")
        throw std::invalid_argument("window impact must be 'join' or 'swap'");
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

    // Outsiders by impact, lowest first (ties: index).
    //   join: g_j = a_j + sum_{i in team} b_ij, the energy change if j joined the team;
    //   swap: min_i (g_j - b_ij - h_i), h_i = a_i + sum_{t in team, t != i} b_ti, the energy
    //         change of the best single swap (i out, j in). The penalty terms cancel in both.
    std::vector<uint8_t> in_team(qubo.n, 0);
    for (int i : team) in_team[i] = 1;
    std::vector<double> h_team;
    if (s_.impact == "swap") {
        for (int i : team) {
            double h = qubo.a[i];
            for (int t : team)
                if (t != i) h += qubo.pair(t, i);
            h_team.push_back(h);
        }
    }
    std::vector<std::pair<double, int>> ranked;
    for (int j = 0; j < qubo.n; ++j) {
        if (in_team[j]) continue;
        double g = qubo.a[j];
        for (int i : team) g += qubo.pair(i, j);
        if (s_.impact == "swap") {
            double best = 0.0;
            for (std::size_t t = 0; t < team.size(); ++t) {
                const double d = g - qubo.pair(team[t], j) - h_team[t];
                if (t == 0 || d < best) best = d;
            }
            g = team.empty() ? g : best;
        }
        ranked.emplace_back(g, j);
    }
    std::sort(ranked.begin(), ranked.end());

    const int n_greedy = std::min<int>(slots, static_cast<int>(std::lround(slots * s_.greedy_share)));
    std::vector<int> chosen = team;
    for (int r = 0; r < n_greedy; ++r) chosen.push_back(ranked[r].second);

    std::vector<int> pool;
    const std::size_t want = static_cast<std::size_t>(slots - n_greedy);
    if (s_.rule == "random") {
        // The rest at random from the remaining outsiders, different every round.
        for (std::size_t r = n_greedy; r < ranked.size(); ++r) pool.push_back(ranked[r].second);
        std::mt19937_64 rng(s_.seed ^ (0x9E3779B97F4A7C15ULL * static_cast<uint64_t>(round + 1)));
        std::shuffle(pool.begin(), pool.end(), rng);
        pool.resize(std::min(pool.size(), want));
    } else {
        // rotate: one fixed seeded order of all drugs; round r takes the next `want`
        // eligible ones, wrapping around, so every outsider gets its turn.
        std::vector<int> perm(qubo.n);
        std::iota(perm.begin(), perm.end(), 0);
        std::mt19937_64 rng(s_.seed ^ 0xA0761D6478BD642FULL);
        std::shuffle(perm.begin(), perm.end(), rng);
        std::vector<uint8_t> taken(qubo.n, 0);
        for (int v : chosen) taken[v] = 1;
        std::vector<int> eligible;
        for (int v : perm)
            if (!taken[v]) eligible.push_back(v);
        if (!eligible.empty()) {
            const std::size_t take = std::min(want, eligible.size());
            const std::size_t start = (static_cast<std::size_t>(round) * want) % eligible.size();
            for (std::size_t t = 0; t < take; ++t) pool.push_back(eligible[(start + t) % eligible.size()]);
        }
    }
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
                                   const QaoaSolver& inner, int max_rounds, int patience, int kicks,
                                   int kick_size, uint64_t seed)
    : decomposer_(std::move(d)), merger_(std::move(m)), inner_(inner), max_rounds_(max_rounds),
      patience_(patience), kicks_(kicks), kick_size_(kick_size), seed_(seed) {
    if (!decomposer_ || !merger_) throw std::invalid_argument("DecomposedSolver needs a decomposer and a merger");
    if (max_rounds_ < 1) throw std::invalid_argument("max_rounds must be >= 1");
    if (patience_ < 1) throw std::invalid_argument("patience must be >= 1");
    if (kicks_ < 0) throw std::invalid_argument("kicks must be >= 0");
    if (kick_size_ < 1) throw std::invalid_argument("kick_size must be >= 1");
}

GlobalState kick_state(const Qubo& qubo, const GlobalState& state, int count, std::mt19937_64& rng) {
    std::vector<int> team, out;
    for (int i = 0; i < qubo.n; ++i) (state.x[i] ? team : out).push_back(i);
    std::shuffle(team.begin(), team.end(), rng);
    std::shuffle(out.begin(), out.end(), rng);
    const int c = std::min({count, static_cast<int>(team.size()), static_cast<int>(out.size())});
    GlobalState s = state;
    for (int t = 0; t < c; ++t) {
        s.x[team[t]] = 0;
        s.x[out[t]] = 1;
    }
    s.energy = qubo.energy(s.x);
    return s;
}

DecomposedReport DecomposedSolver::solve(const Qubo& qubo, GlobalState start) const {
    if (static_cast<int>(start.x.size()) != qubo.n) start.x.assign(qubo.n, 0);
    start.energy = qubo.energy(start.x);
    DecomposedReport out;
    out.start_energy = start.energy;
    out.state = std::move(start);
    // Best valid state seen; with kicks the current state can be worse than it.
    GlobalState best = out.state;
    bool best_valid = qubo.satisfies_count(best.x);
    std::mt19937_64 rng(seed_ ^ 0xD1B54A32D192ED03ULL);
    int idle = 0;
    int segment_rounds = 0;
    // When stuck: kick from the best team if kicks remain, else stop.
    auto kick = [&]() {
        if (out.kicks >= kicks_ || !best_valid) return false;
        out.state = kick_state(qubo, best, kick_size_, rng);
        ++out.kicks;
        idle = 0;
        segment_rounds = 0;
        return true;
    };
    while (true) {
        if (segment_rounds >= max_rounds_) {
            if (kick()) continue;
            break;
        }
        const int round = out.rounds;  // global round number: the window rules vary by it
        ++out.rounds;
        ++segment_rounds;
        const auto subs = decomposer_->split(qubo, out.state, round);
        std::vector<SolveReport> reports;
        reports.reserve(subs.size());
        for (const auto& sub : subs) {
            reports.push_back(inner_.solve(sub.qubo));
            out.windows.push_back(sub.qubo.var_map);  // parent indices of the window's free variables
        }
        const bool changed = merger_->merge(qubo, subs, reports, out.state);
        out.round_energies.push_back(out.state.energy);
        out.reports.insert(out.reports.end(), reports.begin(), reports.end());
        if (qubo.satisfies_count(out.state.x) && (!best_valid || out.state.energy < best.energy - 1e-12)) {
            best = out.state;
            best_valid = true;
        }
        if (changed) {
            ++out.improvements;
            idle = 0;
        } else if (++idle >= patience_) {
            if (kick()) continue;
            break;
        }
    }
    if (kicks_ > 0 && best_valid) out.state = best;  // without kicks the final state is the best
    out.found = qubo.satisfies_count(out.state.x);
    return out;
}

}  // namespace qaoa
