/**
 * @file qaoa_math_test.cpp
 * @brief Exhaustive checks of the QAOA pipeline's classical math (no circuit is run):
 *
 *   1. Ising round-trip: IsingModel::energy == Qubo::energy on all 2^n patterns
 *   2. on valid patterns, the penalised QUBO equals the objective f (validation.judge())
 *   3. penalty bound (paper test T3): every global minimiser picks exactly k
 *   4. Qubo::restrict matches the parent QUBO with the clamped values substituted
 *   5. INTERP angle stretching, and the decoder (validity, best, ties, var_map)
 *   6. Sub-QUBO decomposition: greedy_start, TeamWindowDecomposer windows and their
 *      sub-QUBOs (exhaustively against the parent), GreedyMerger never accepting worse
 *   7. Decomposition search: "rotate" covers every drug, "swap" windows hold the team,
 *      kick_state keeps the count, UnpenalizedEncoding == penalized QUBO on valid patterns
 * Exit code 0 = all passed; ctest runs it.
 */
#include "qaoa/decoder.hpp"
#include "qaoa/decomposition.hpp"
#include "qaoa/encoding.hpp"
#include "qaoa/optimizer.hpp"
#include "qaoa/problem.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>

using namespace qaoa;

static int failures = 0;
#define CHECK(cond, ...)                                              \
    do {                                                              \
        if (!(cond)) {                                                \
            ++failures;                                               \
            std::printf("FAIL %s:%d: %s -- ", __FILE__, __LINE__, #cond); \
            std::printf(__VA_ARGS__);                                 \
            std::printf("\n");                                        \
        }                                                             \
    } while (0)

static bool close(double a, double b, double tol = 1e-9) {
    return std::abs(a - b) <= tol * std::max(1.0, std::max(std::abs(a), std::abs(b)));
}

// Same distribution as data_collectors.synthetic_instance(): w in [0.1, 1), P in [0, 1).
static CombinationProblem random_problem(int n, int k, double lambda, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> wd(0.1, 1.0), pd(0.0, 1.0);
    CombinationProblem p;
    p.n = n, p.k = k, p.lambda = lambda;
    p.w.resize(n);
    p.P.assign(n * n, 0.0);
    for (auto& v : p.w) v = wd(rng);
    for (int i = 0; i < n; ++i)
        for (int j = i + 1; j < n; ++j) p.P[i * n + j] = p.P[j * n + i] = pd(rng);
    for (int i = 0; i < n; ++i) p.var_map.push_back(i);
    return p;
}

static std::vector<uint8_t> bits_of(unsigned mask, int n) {
    std::vector<uint8_t> x(n);
    for (int i = 0; i < n; ++i) x[i] = (mask >> i) & 1u;
    return x;
}

static void check_problem(int n, int k, double lambda, double mult, uint64_t seed) {
    const CombinationProblem p = random_problem(n, k, lambda, seed);
    const Qubo q = PenaltyEncoding(mult).encode(p);
    const IsingModel m = IsingModel::from_qubo(q);

    double e_min = INFINITY;
    std::vector<unsigned> minimisers;
    for (unsigned mask = 0; mask < (1u << n); ++mask) {
        const auto x = bits_of(mask, n);
        const double eq = q.energy(x);
        CHECK(close(m.energy(x), eq), "ising %g vs qubo %g (n=%d mask=%u)", m.energy(x), eq, n, mask);
        if (q.satisfies_count(x)) {
            std::vector<int> sel;
            for (int i = 0; i < n; ++i)
                if (x[i]) sel.push_back(i);
            CHECK(close(eq, p.objective(sel)), "qubo %g vs f %g on a valid pattern", eq, p.objective(sel));
        }
        if (eq < e_min - 1e-12) e_min = eq, minimisers = {mask};
        else if (close(eq, e_min)) minimisers.push_back(mask);
    }
    for (unsigned mask : minimisers)
        CHECK(q.satisfies_count(bits_of(mask, n)), "minimiser %u breaks the count (n=%d k=%d mult=%g)",
              mask, n, k, mult);

    double max_coeff = 0.0;
    for (double v : m.h) max_coeff = std::max(max_coeff, std::abs(v));
    for (const auto& c : m.couplings) max_coeff = std::max(max_coeff, std::abs(c.J));
    CHECK(close(max_coeff, 1.0), "scaled Ising max |coeff| = %g, want 1", max_coeff);

    // restrict: clamp var 0 -> 1 and var 2 -> 0, compare against the parent on all patterns.
    const std::map<int, int> fixed{{0, 1}, {2, 0}};
    const Qubo r = q.restrict(fixed);
    CHECK(r.n == n - 2 && r.target_ones == k - 1, "restrict sizes n=%d target=%d", r.n, r.target_ones);
    CHECK(r.var_map.size() == 2u + (n - 4) && r.var_map[0] == 1 && r.var_map[1] == 3, "restrict var_map");
    for (unsigned mask = 0; mask < (1u << r.n); ++mask) {
        const auto xr = bits_of(mask, r.n);
        std::vector<uint8_t> full(n);
        full[0] = 1, full[2] = 0;
        for (int li = 0; li < r.n; ++li) full[r.var_map[li]] = xr[li];
        CHECK(close(r.energy(xr), q.energy(full)), "restrict energy %g vs parent %g", r.energy(xr), q.energy(full));
        CHECK(r.satisfies_count(xr) == q.satisfies_count(full), "restrict count rule");
    }
}

// Sub-QUBO decomposition on an n-drug problem with windows of m variables.
static void check_decomposition(int n, int k, int m, uint64_t seed) {
    const CombinationProblem prob = random_problem(n, k, 1.0, seed);
    const Qubo qubo = PenaltyEncoding(1.1).encode(prob);

    const GlobalState start = greedy_start(qubo);
    CHECK(qubo.satisfies_count(start.x), "greedy_start n=%d k=%d is not valid", n, k);
    CHECK(close(start.energy, qubo.energy(start.x)), "greedy_start energy");
    const GlobalState rnd = random_start(qubo, seed);
    CHECK(qubo.satisfies_count(rnd.x) && close(rnd.energy, qubo.energy(rnd.x)), "random_start");
    CHECK(random_start(qubo, seed).x == rnd.x, "random_start is not reproducible");

    const TeamWindowDecomposer dec({m, 0.5, seed});
    std::vector<int> team;
    for (int i = 0; i < n; ++i)
        if (start.x[i]) team.push_back(i);
    std::vector<std::vector<int>> seen;
    for (int round = 0; round < 6; ++round) {
        const std::vector<int> win = dec.window(qubo, start, round);
        CHECK(static_cast<int>(win.size()) == std::min(m, n), "window size %zu, want %d", win.size(), std::min(m, n));
        CHECK(std::is_sorted(win.begin(), win.end()), "window not sorted");
        for (int t : team)
            CHECK(std::binary_search(win.begin(), win.end(), t), "team member %d left out of the window", t);
        seen.push_back(win);

        const auto subs = dec.split(qubo, start, round);
        CHECK(subs.size() == 1, "one window per round");
        const SubProblem& sub = subs[0];
        CHECK(sub.qubo.var_map == win, "var_map must list the window's parent indices");
        CHECK(sub.qubo.target_ones == k, "outsiders are fixed to 0, so the window still picks k");
        CHECK(static_cast<int>(sub.fixed.size()) == n - sub.qubo.n, "every other variable fixed");

        // Exhaustive: every sub pattern, lifted into the parent, has the same energy.
        for (unsigned mask = 0; mask < (1u << sub.qubo.n); ++mask) {
            const auto local = bits_of(mask, sub.qubo.n);
            std::vector<uint8_t> lifted(n, 0);
            for (int li = 0; li < sub.qubo.n; ++li) lifted[sub.qubo.var_map[li]] = local[li];
            CHECK(close(sub.qubo.energy(local), qubo.energy(lifted), 1e-8), "restricted energy, mask %u", mask);
            CHECK(sub.qubo.satisfies_count(local) == qubo.satisfies_count(lifted), "count, mask %u", mask);
        }

        // GreedyMerger: the window's exact best is accepted only if it is no worse.
        double best_e = INFINITY;
        std::vector<uint8_t> best_bits;
        for (unsigned mask = 0; mask < (1u << sub.qubo.n); ++mask) {
            const auto local = bits_of(mask, sub.qubo.n);
            if (sub.qubo.satisfies_count(local) && sub.qubo.energy(local) < best_e)
                best_e = sub.qubo.energy(local), best_bits = local;
        }
        SolveReport good;
        good.decoded.found = true;
        good.decoded.bits = best_bits;
        GlobalState state = start;
        GreedyMerger{}.merge(qubo, subs, {good}, state);
        CHECK(qubo.satisfies_count(state.x) && state.energy <= start.energy + 1e-12,
              "merge made the team worse: %g > %g", state.energy, start.energy);
        CHECK(close(state.energy, std::min(best_e, start.energy), 1e-8), "merge did not take the window's best");

        // a worse valid answer (the window's worst) is refused
        double worst_e = -INFINITY;
        std::vector<uint8_t> worst_bits;
        for (unsigned mask = 0; mask < (1u << sub.qubo.n); ++mask) {
            const auto local = bits_of(mask, sub.qubo.n);
            if (sub.qubo.satisfies_count(local) && sub.qubo.energy(local) > worst_e)
                worst_e = sub.qubo.energy(local), worst_bits = local;
        }
        SolveReport bad = good;
        bad.decoded.bits = worst_bits;
        GlobalState kept = start;
        const bool changed = GreedyMerger{}.merge(qubo, subs, {bad}, kept);
        CHECK(!changed || worst_e < start.energy, "merge accepted a worse team");
    }
    if (n - m >= 4) {  // the random half must move between rounds
        bool varied = false;
        for (std::size_t r = 1; r < seen.size(); ++r) varied |= seen[r] != seen[0];
        CHECK(varied, "n=%d m=%d: every round gave the same window", n, m);
    }
}

// Decomposition search options: rotate visits every outsider, swap-impact windows still hold
// the team, kick_state keeps the count, and the unpenalized encoding equals f on valid patterns.
static void check_search(int n, int k, int m, uint64_t seed) {
    const CombinationProblem p = random_problem(n, k, 2.0, seed);
    const Qubo q = PenaltyEncoding(1.1).encode(p);
    const GlobalState team = random_start(q, seed);
    TeamWindowSettings tw;
    tw.window = m, tw.seed = seed, tw.rule = "rotate", tw.impact = "swap";
    const TeamWindowDecomposer dec(tw);
    std::vector<int> seen(n, 0);
    // impact picks take round(slots * 0.5) places; rotate cycles the rest through the others
    const int slots = m - k;
    const int n_greedy = static_cast<int>(std::lround(slots * tw.greedy_share));
    const int want = slots - n_greedy;
    const int rounds = (n - k - n_greedy + want - 1) / want + 1;
    for (int r = 0; r < rounds; ++r) {
        const auto w = dec.window(q, team, r);
        CHECK(static_cast<int>(w.size()) == m, "rotate window size %zu != %d", w.size(), m);
        for (int i = 0; i < n; ++i)
            if (team.x[i]) CHECK(std::count(w.begin(), w.end(), i) == 1, "team member %d missing from window", i);
        for (int v : w) seen[v] = 1;
    }
    CHECK(std::count(seen.begin(), seen.end(), 1) == n, "rotate missed %d drugs in %d rounds",
          n - static_cast<int>(std::count(seen.begin(), seen.end(), 1)), rounds);

    std::mt19937_64 rng(seed);
    for (int c : {1, 2, k, n}) {
        const GlobalState kicked = kick_state(q, team, c, rng);
        CHECK(q.satisfies_count(kicked.x), "kick of %d broke the count", c);
        CHECK(close(kicked.energy, q.energy(kicked.x)), "kick energy stale");
    }

    const Qubo u = UnpenalizedEncoding().encode(p);
    for (unsigned mask = 0; mask < (1u << std::min(n, 12)); ++mask) {
        if (n > 12) break;
        const auto x = bits_of(mask, n);
        if (!u.satisfies_count(x)) continue;
        CHECK(close(u.energy(x), q.energy(x)), "unpenalized != penalized on a valid pattern");
    }
}

int main() {
    for (int n : {4, 6, 8, 10})
        for (int k : {1, 2, 3})
            for (double mult : {1.1, 2.0, 4.0})
                for (double lambda : {0.5, 1.0, 3.0}) check_problem(n, k, lambda, mult, 1000u * n + 10u * k);

    // INTERP: p=1 -> 2 gives [g, g]; p=2 -> 3 matches Zhou et al.'s formula.
    auto i1 = InterpCobyla::interpolate({0.4});
    CHECK(i1.size() == 2 && close(i1[0], 0.4) && close(i1[1], 0.4), "interp 1->2 = [%g %g]", i1[0], i1[1]);
    auto i2 = InterpCobyla::interpolate({0.2, 0.6});
    CHECK(i2.size() == 3 && close(i2[0], 0.2) && close(i2[1], 0.4) && close(i2[2], 0.6),
          "interp 2->3 = [%g %g %g]", i2[0], i2[1], i2[2]);

    // Decoder on a tiny hand-made QUBO: choose 1 of 3, energies -1, -3, -3 -> tie at -3.
    Qubo q;
    q.n = 3, q.target_ones = 1, q.a = {-1, -3, -3}, q.b.assign(9, 0.0), q.var_map = {10, 20, 30};
    Counts counts{{"100", 5}, {"010", 7}, {"001", 1}, {"110", 4}, {"000", 3}};
    Decoded d = Decoder{}.decode(counts, q);
    CHECK(d.found && d.selection == std::vector<int>{30}, "decoder picks the tie-broken best via var_map");
    CHECK(d.ties == 1 && d.stats.best_shots == 8, "ties=%d best_shots=%zu", d.ties, d.stats.best_shots);
    CHECK(d.stats.shots == 20 && d.stats.valid_shots == 13, "shots=%zu valid=%zu", d.stats.shots, d.stats.valid_shots);
    CHECK(close(d.stats.mean_valid_energy, (-5.0 - 21.0 - 3.0) / 13.0), "mean valid energy %g", d.stats.mean_valid_energy);
    Decoded none = Decoder{}.decode({{"110", 2}}, q);
    CHECK(!none.found && std::isnan(none.stats.mean_valid_energy), "no valid sample -> not found");

    // Sub-QUBO decomposition: windows smaller than, equal to and larger than n.
    check_decomposition(14, 3, 8, 1);
    check_decomposition(16, 4, 10, 2);
    check_decomposition(12, 2, 5, 3);
    check_decomposition(7, 3, 9, 4);  // window >= n: the whole QUBO
    check_search(30, 5, 10, 7);
    check_search(12, 3, 6, 8);
    check_search(64, 5, 12, 9);
    try {
        TeamWindowDecomposer({3, 0.5, 0}).window(PenaltyEncoding(1.1).encode(random_problem(10, 3, 1.0, 5)),
                                                 {}, 0);
        CHECK(false, "a window that cannot hold k + 1 variables must throw");
    } catch (const std::invalid_argument&) {
    }

    if (failures) {
        std::printf("%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("qaoa_math_test: all checks passed\n");
    return 0;
}
