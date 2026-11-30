#pragma once
/**
 * @file optimizer.hpp
 * @brief Angle optimizer (Strategy): finds (gamma, beta) minimizing a cost such as <H>.
 *
 * InterpCobyla follows the proposal's schedule (quantum.tex, "Tuning the angles"):
 * - p = 1: a grid x grid scan of gamma in (0, pi) and beta in (0, pi/2), then COBYLA from
 *   the best grid point;
 * - p > 1: start from the tuned p-1 angles stretched to p layers ("INTERP", Zhou et al.
 *   2020) plus `random_starts` random starts, run COBYLA from each, keep the best.
 *
 * Layers are tuned 1, 2, ..., p in turn, since INTERP needs the p-1 answer. COBYLA runs
 * unbounded: with bounds, CUDA-Q's (NLopt) COBYLA stalled at the boundary in testing,
 * while from a grid start it converged.
 *
 * @see docs/modules/qaoa-cudaq.md
 */

#include "qaoa/ansatz.hpp"

#include <cstdint>
#include <functional>
#include <string>

namespace qaoa {

/// @brief The function an AngleOptimizer minimizes, e.g. <H> at the given angles.
using CostFn = std::function<double(const QaoaParams&)>;

/// @brief What an AngleOptimizer returns.
struct OptimizeResult {
    QaoaParams params;     ///< the best angles found
    double cost = 0.0;     ///< cost at params
    int evaluations = 0;   ///< cost() calls, all layers and starts included
};

/**
 * @brief Strategy: minimizes a cost over the 2p angles.
 */
class AngleOptimizer {
public:
    virtual ~AngleOptimizer() = default;

    /**
     * @brief Tunes the angles.
     * @param cost Function to minimize.
     * @param p Circuit depth, >= 1.
     * @param seed Seed for any random starts.
     * @return The best angles, their cost and the number of evaluations.
     * @throws std::invalid_argument if p < 1 or the settings are invalid.
     */
    virtual OptimizeResult optimize(const CostFn& cost, int p, uint64_t seed) const = 0;

    /// @brief Short name for reports.
    virtual std::string name() const = 0;
};

/// @brief Settings of InterpCobyla.
struct InterpCobylaSettings {
    int grid = 20;          ///< the p = 1 grid is grid x grid
    int max_evals = 300;    ///< evaluation budget per COBYLA run
    int random_starts = 2;  ///< extra random starts for each p > 1
    double beta_max = 1.5707963267948966;  ///< mixer angles searched in [0, beta_max] (pi/2 X mixer, pi XY)
};

/**
 * @brief Grid search (p = 1), then INTERP + COBYLA layer by layer.
 */
class InterpCobyla final : public AngleOptimizer {
public:
    /// @param s Optimizer settings.
    explicit InterpCobyla(InterpCobylaSettings s = {}) : s_(s) {}
    OptimizeResult optimize(const CostFn& cost, int p, uint64_t seed) const override;
    std::string name() const override { return "grid+interp+cobyla"; }

    /**
     * @brief INTERP: stretches p-1 angles to p by linear interpolation, with zero padding
     *        at both ends.
     * @param prev The p-1 tuned angles of one kind (gammas or betas).
     * @return p angles.
     */
    static std::vector<double> interpolate(const std::vector<double>& prev);

private:
    InterpCobylaSettings s_;
};

}  // namespace qaoa
