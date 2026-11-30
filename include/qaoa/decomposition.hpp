#pragma once
/**
 * @file decomposition.hpp
 * @brief Sub-QUBO decomposition: solves a QUBO too big for one circuit as a sequence of
 *        small QUBOs, each solved by the unchanged QaoaSolver.
 *
 * The loop (DecomposedSolver::solve):
 *
 *     state = start (or greedy_start())
 *     repeat for up to max_rounds rounds:
 *         subs    = Decomposer::split(qubo, state, round)   // pick free variables, fix the rest
 *         reports = QaoaSolver::solve(sub.qubo) for each sub
 *         Merger::merge(qubo, subs, reports, state)         // accept sub-answers that improve
 *         stop after `patience` rounds in a row without an improvement
 *
 * Qubo::restrict() folds the fixed variables into the linear terms and the offset, and
 * lowers target_ones by the number fixed to 1, so the "exactly k" constraint carries over
 * to every sub-problem with no extra work.
 *
 * Two decomposers:
 * - IdentityDecomposer: one sub-problem, the whole QUBO (no decomposition).
 * - TeamWindowDecomposer: the method of the proposal (limitations.tex, "Splitting large
 *   problems for QAOA"): keep the current team, add m - k other drugs, solve that m-drug
 *   window, repeat. The team is always a feasible answer of its own window and the
 *   GreedyMerger only accepts improvements, so the score never gets worse. Related to
 *   qbsolv-style decomposition (Booth et al. 2017).
 *
 * @see docs/modules/qaoa-cudaq.md
 */

#include "qaoa/problem.hpp"
#include "qaoa/solver.hpp"

#include <cstdint>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace qaoa {

/// @brief A full assignment of the original QUBO's variables, plus its energy.
struct GlobalState {
    std::vector<uint8_t> x;  ///< x[i] in {0, 1}, one entry per variable of the full QUBO
    double energy = 0.0;     ///< Qubo::energy(x)
};

/// @brief One sub-problem handed to the inner QaoaSolver.
struct SubProblem {
    /// The restricted QUBO. Unlike a plain Qubo::restrict() result, its var_map holds the
    /// *local indices of the parent* QUBO, which is what Merger::merge() writes back to.
    Qubo qubo;
    std::map<int, int> fixed;  ///< parent local index -> 0/1: every variable not in the window
};

/**
 * @brief Strategy: chooses the sub-problems of one round.
 */
class Decomposer {
public:
    virtual ~Decomposer() = default;

    /**
     * @brief Picks this round's sub-problems.
     * @param qubo  The full QUBO.
     * @param state The current global assignment (valid or not).
     * @param round 0-based round number, so a decomposer can vary its choice per round.
     * @return One or more sub-problems, each at most the solver's qubit limit.
     */
    virtual std::vector<SubProblem> split(const Qubo& qubo, const GlobalState& state,
                                          int round) const = 0;

    /// @brief Short name for reports ("identity", "team-window").
    virtual std::string name() const = 0;
};

/**
 * @brief Strategy: writes sub-answers back into the global assignment.
 */
class Merger {
public:
    virtual ~Merger() = default;

    /**
     * @brief Updates `state` from the sub-reports.
     * @param qubo    The full QUBO.
     * @param subs    The sub-problems of this round, as returned by Decomposer::split().
     * @param reports One SolveReport per sub-problem, same order.
     * @param state   The global assignment; updated in place.
     * @return true if `state` changed.
     */
    virtual bool merge(const Qubo& qubo, const std::vector<SubProblem>& subs,
                       const std::vector<SolveReport>& reports, GlobalState& state) const = 0;
};

/**
 * @brief No decomposition: one sub-problem, the whole QUBO, nothing fixed.
 */
class IdentityDecomposer final : public Decomposer {
public:
    std::vector<SubProblem> split(const Qubo& qubo, const GlobalState& state,
                                  int round) const override;
    std::string name() const override { return "identity"; }
};

/// @brief Settings of TeamWindowDecomposer.
struct TeamWindowSettings {
    int window = 12;            ///< m: variables per sub-problem (qubits per circuit), > target_ones
    double greedy_share = 0.5;  ///< share of the m - k outsiders picked by impact; the rest at random
    uint64_t seed = 0;          ///< seed of the random picks (combined with the round number)
    /// How the non-impact outsiders are picked: "random" (a fresh random draw every round)
    /// or "rotate" (walk one seeded permutation of all drugs, so every outsider is visited
    /// once every ~(n - k) / (non-impact slots) rounds while the team stays the same).
    std::string rule = "random";
    /// How outsiders are ranked by impact: "join" (g_j, the energy change if j joined) or
    /// "swap" (min over team members i of the energy change of swapping i out and j in).
    std::string impact = "join";
};

/**
 * @brief The proposal's decomposition: the current team plus m - k outsiders.
 *
 * Each round, the free variables are the team (the variables set to 1 in `state`) plus
 * m - k outsiders; every other variable is fixed to 0, so the sub-problem still has to
 * choose exactly k. Outsiders are picked two ways:
 * - by impact: the lowest g_j = a_j + sum_{i in team} b_ij, i.e. the energy change if j
 *   joined the current team (the same quantity simulated annealing keeps as g);
 * - at random among the rest (seeded by settings.seed and the round), so later rounds
 *   look at other drugs instead of repeating one window.
 *
 * If `state` does not satisfy the count, the team is taken from greedy_start().
 * When m >= n the single window is the whole QUBO.
 */
class TeamWindowDecomposer final : public Decomposer {
public:
    /// @throws std::invalid_argument if settings.window < 2 or greedy_share is outside [0, 1].
    explicit TeamWindowDecomposer(TeamWindowSettings settings);

    std::vector<SubProblem> split(const Qubo& qubo, const GlobalState& state,
                                  int round) const override;
    std::string name() const override { return "team-window"; }

    /// @brief The settings this decomposer was built with.
    const TeamWindowSettings& settings() const { return s_; }

    /**
     * @brief Which variables round `round` would leave free, sorted.
     * Exposed for tests; split() uses exactly this set.
     * @throws std::invalid_argument if the window cannot hold the team plus one outsider.
     */
    std::vector<int> window(const Qubo& qubo, const GlobalState& state, int round) const;

private:
    TeamWindowSettings s_;
};

/**
 * @brief Accepts a sub-answer only if the result satisfies the global count and lowers
 *        the global energy (or the current state is not valid yet). Sub-answers are
 *        applied in order, each checked against the state the previous ones left.
 */
class GreedyMerger final : public Merger {
public:
    bool merge(const Qubo& qubo, const std::vector<SubProblem>& subs,
               const std::vector<SolveReport>& reports, GlobalState& state) const override;
};

/**
 * @brief A valid starting assignment: adds one variable at a time, always the one that
 *        lowers the energy most, until target_ones are set (ties: lowest index).
 *
 * All candidates at one step add exactly one 1, so the penalty term changes by the same
 * amount for each of them and the choice is the same as on the unpenalized objective.
 * O(target_ones * n) after an O(n) setup.
 * @param qubo A QUBO with 0 <= target_ones <= n.
 * @return An assignment with exactly target_ones ones, and its energy.
 */
GlobalState greedy_start(const Qubo& qubo);

/**
 * @brief A valid starting assignment with target_ones variables chosen uniformly at random.
 *
 * Use it instead of greedy_start() to measure what the sub-solver itself contributes: on
 * small instances the greedy team is often already optimal, leaving QAOA nothing to do.
 * @param qubo A QUBO with 0 <= target_ones <= n.
 * @param seed Seed of the draw.
 * @return An assignment with exactly target_ones ones, and its energy.
 */
GlobalState random_start(const Qubo& qubo, uint64_t seed);

/// @brief What DecomposedSolver::solve() returns.
struct DecomposedReport {
    GlobalState state;                  ///< the final assignment
    bool found = false;                 ///< state satisfies the global count
    int rounds = 0;                     ///< rounds run
    int improvements = 0;               ///< rounds in which the state improved
    std::vector<double> round_energies; ///< state energy after each round (non-increasing once valid)
    double start_energy = 0.0;          ///< energy of the starting state
    int kicks = 0;                      ///< perturbations applied (iterated local search)
    std::vector<std::vector<int>> windows;  ///< free variables of every sub-problem, in order (diagnostics)
    std::vector<SolveReport> reports;   ///< every sub-solve, in order
};

/**
 * @brief Runs split -> solve -> merge rounds (see the file comment).
 */
class DecomposedSolver {
public:
    /**
     * @param d          How each round is split.
     * @param m          How sub-answers are merged.
     * @param inner      The solver every sub-problem goes to; must outlive this object.
     * @param max_rounds Upper bound on rounds between kicks (in total without kicks), >= 1.
     * @param patience   Rounds in a row without an improvement before a kick (or the stop), >= 1.
     * @param kicks      Iterated local search: when stuck, restart from the best team with
     *                   `kick_size` members swapped for random outsiders, at most this many
     *                   times; 0 = stop when stuck (the original loop, unchanged).
     * @param kick_size  Team members swapped out per kick, >= 1.
     * @param seed       Seed of the kicks.
     * @throws std::invalid_argument on a null strategy, a bound < 1, kicks < 0 or kick_size < 1.
     */
    DecomposedSolver(std::unique_ptr<Decomposer> d, std::unique_ptr<Merger> m,
                     const QaoaSolver& inner, int max_rounds = 1, int patience = 1, int kicks = 0,
                     int kick_size = 2, uint64_t seed = 0);

    /**
     * @brief Solves `qubo` starting from `start`.
     * @param qubo  The full QUBO.
     * @param start Starting assignment; an empty or wrongly sized x means all zeros.
     * @return The best state found (with kicks; otherwise the final state, which is the best)
     *         and every sub-solve's report.
     */
    DecomposedReport solve(const Qubo& qubo, GlobalState start) const;

    /// @brief The decomposer in use.
    const Decomposer& decomposer() const { return *decomposer_; }

private:
    std::unique_ptr<Decomposer> decomposer_;
    std::unique_ptr<Merger> merger_;
    const QaoaSolver& inner_;
    int max_rounds_;
    int patience_;
    int kicks_;
    int kick_size_;
    uint64_t seed_;
};

/**
 * @brief A kick: `count` random members of a valid team swapped for random outsiders.
 * @param qubo  The QUBO (for the energy).
 * @param state A valid state.
 * @param count Members to swap (clamped to the team and outsider counts).
 * @param rng   Random source.
 * @return The perturbed state, still with exactly target_ones ones, and its energy.
 */
GlobalState kick_state(const Qubo& qubo, const GlobalState& state, int count, std::mt19937_64& rng);

}  // namespace qaoa
