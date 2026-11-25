#pragma once
/**
 * @file encoding.hpp
 * @brief Constraint encoding (Strategy): how "choose exactly k" becomes part of the QUBO.
 *
 * - PenaltyEncoding adds A * (sum x - k)^2, with A above the proven bound. Used now.
 * - An XY-mixer encoding (stretch goal) would leave the QUBO unpenalized and enforce the
 *   constraint in the circuit instead. It would implement this interface plus its own
 *   Ansatz, and nothing else in the pipeline would change.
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

}  // namespace qaoa
