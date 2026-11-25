#pragma once
/**
 * @file ansatz.hpp
 * @brief Ansatz (Strategy): the parameterized circuit, and the only layer that calls CUDA-Q.
 *
 * - StandardQaoa: |+>^n, then p layers of RZ(2 gamma h_i), ZZ(2 gamma J_ij) as CX-RZ-CX,
 *   and RX(2 beta) (quantum.tex, "The circuit"). Used now.
 * - An XY-mixer ansatz starting from a Dicke state (stretch goal) would be another subclass.
 *
 * Qubit i is variable i. In a sampled bitstring, character i is qubit i (checked by
 * tests/test_qaoa.py, paper test T6).
 *
 * @see docs/modules/qaoa-cudaq.md
 */

#include "qaoa/problem.hpp"

#include <cstddef>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace qaoa {

/// @brief Angles for p layers.
struct QaoaParams {
    std::vector<double> gammas;  ///< cost-layer angles, one per layer
    std::vector<double> betas;   ///< mixer-layer angles, one per layer
    /// @brief Circuit depth (number of layers).
    int p() const { return static_cast<int>(gammas.size()); }
};

/// @brief Measured bitstring -> number of shots.
using Counts = std::map<std::string, std::size_t>;

/**
 * @brief Strategy: a parameterized circuit for one bound Ising model.
 */
class Ansatz {
public:
    virtual ~Ansatz() = default;

    /**
     * @brief Binds the Ising model that later calls run on (builds the observable once).
     * @param model The scaled Ising model.
     */
    virtual void bind(const IsingModel& model) = 0;

    /**
     * @brief <H> at the given angles, in the scaled Ising units of the bound model.
     * Exact, since the simulator holds the full state.
     */
    virtual double expectation(const QaoaParams& params) const = 0;

    /**
     * @brief Samples the circuit.
     * @param params Angles.
     * @param shots Number of measurements.
     * @return Shot counts per bitstring (character i = qubit i).
     */
    virtual Counts sample(const QaoaParams& params, std::size_t shots) const = 0;

    /// @brief Two-qubit gates per layer (a cost measure of the circuit).
    virtual int two_qubit_gates_per_layer() const = 0;

    /// @brief Short name for reports ("standard").
    virtual std::string name() const = 0;
};

/**
 * @brief The standard QAOA circuit with the X mixer.
 */
class StandardQaoa final : public Ansatz {
public:
    void bind(const IsingModel& model) override;
    double expectation(const QaoaParams& params) const override;
    Counts sample(const QaoaParams& params, std::size_t shots) const override;
    /// Each ZZ coupling is a CX-RZ-CX, so two CX gates per nonzero coupling.
    int two_qubit_gates_per_layer() const override { return 2 * static_cast<int>(J_.size()); }
    std::string name() const override { return "standard"; }

private:
    int n_ = 0;
    std::vector<double> h_;
    std::vector<int> pi_, pj_;
    std::vector<double> J_;
    struct Observable;  ///< wraps cudaq::spin_op; keeps <cudaq.h> out of this header
    std::shared_ptr<Observable> H_;
};

}  // namespace qaoa
