#pragma once
/**
 * @file encoding.hpp
 * @brief Constraint encoding (Strategy): how "choose exactly k" becomes part of the QUBO.
 *
 * - PenaltyEncoding adds A * (sum x - k)^2, with A above the proven bound. Used now.
 * - UnpenalizedEncoding leaves the QUBO equal to f and lets the circuit enforce the
 *   constraint: XYMixerQaoa starts in the Dicke state (every k-drug team, equal weight)
 *   and its XY mixer never changes the number of chosen drugs. Its couplings are only the
 *   nonzero lambda * P_ij, so the cost layer is sparse instead of all-pairs.
 *
 * @see docs/modules/qaoa-cudaq.md
 */

#include "qaoa/problem.hpp"

#include <string>

namespace qaoa {

/**
 * @brief Strategy: turns a CombinationProblem into a Qubo.
 */
class ConstraintEncoding {
public:
    virtual ~ConstraintEncoding() = default;

    /**
     * @brief Encodes the problem.
     * @param problem The problem to encode.
     * @return A QUBO whose target_ones is problem.k and whose var_map is problem.var_map.
     */
    virtual Qubo encode(const CombinationProblem& problem) const = 0;

    /// @brief Short name for reports ("penalty").
    virtual std::string name() const = 0;
};

/**
 * @brief The count constraint as a penalty: E(x) = f(x) + A (sum x - k)^2.
 *
 * On valid patterns the penalty is zero, so the QUBO equals f. With A above bound(),
 * every minimizer of the QUBO picks exactly k (formulation.tex, Proposition; paper test T3).
 */
class PenaltyEncoding final : public ConstraintEncoding {
public:
    /**
     * @param multiplier A as a multiple of bound(); must be > 1 (the proposal uses 1.1, 2 and 4).
     * @throws std::invalid_argument if multiplier <= 1.
     */
    explicit PenaltyEncoding(double multiplier = 1.1);

    /**
     * @brief The smallest safe penalty: max(w_max, lambda * R_max), with
     *        R_max = max_i sum_{j != i} P_ij.
     * @param problem The problem.
     * @return The bound.
     */
    static double bound(const CombinationProblem& problem);

    /// @brief The penalty A this encoding uses: multiplier * bound(problem).
    double penalty(const CombinationProblem& problem) const { return multiplier_ * bound(problem); }

    Qubo encode(const CombinationProblem& problem) const override;
    std::string name() const override { return "penalty"; }

private:
    double multiplier_;
};

/**
 * @brief No penalty: the QUBO is f itself (a_i = -w_i, b_ij = lambda P_ij), with
 *        target_ones = k. Only correct with a circuit that stays on weight-k patterns
 *        (XYMixerQaoa) or a classical solver that only proposes valid teams.
 */
class UnpenalizedEncoding final : public ConstraintEncoding {
public:
    Qubo encode(const CombinationProblem& problem) const override;
    std::string name() const override { return "none"; }
};

}  // namespace qaoa
