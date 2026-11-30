#pragma once
/**
 * @file ansatz.hpp
 * @brief Ansatz (Strategy): the parameterized circuit, and the only layer that calls CUDA-Q.
 *
 * - StandardQaoa: |+>^n, then p layers of RZ(2 gamma h_i), ZZ(2 gamma J_ij) as CX-RZ-CX,
 *   and RX(2 beta) (quantum.tex, "The circuit"). Used now.
 * - XYMixerQaoa: the Dicke state |D^n_k> (Baertschi & Eidenbenz 2019), then p layers of the
 *   same cost layer and a ring XY mixer exp(-i beta (XX + YY) / 2) on neighbouring qubits
 *   (Hadfield et al. 2019; Wang et al. 2020). Every gate keeps the Hamming weight, so every
 *   shot picks exactly k drugs. Use it with UnpenalizedEncoding.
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

    /// @brief Hamming weight of the patterns the circuit should stay on (the QUBO's
    ///        target_ones). Called before bind(); only constraint-preserving circuits use it.
    virtual void set_weight(int /*k*/) {}

    /// @brief Largest mixer angle worth searching (the optimizer's beta grid is [0, this]).
    virtual double beta_max() const { return 1.5707963267948966; }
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

/**
 * @brief Constraint-preserving QAOA: Dicke-state start and ring XY mixer.
 *
 * Dicke preparation follows Baertschi & Eidenbenz (2019): start from |0^{n-k} 1^k> and
 * apply the split-and-cyclic-shift blocks SCS_{l,k} for l = n .. k+1 and SCS_{l,l-1} for
 * l = k .. 2, O(k n) CX and (doubly) controlled RY gates. The XY gate on (i, j) is
 * RXX(beta) RYY(beta) = exp(-i beta (XX + YY) / 2) (the two commute), which swaps a 1 and a
 * 0 and leaves 00 and 11 alone. The ring is (0,1), (1,2), ..., (n-1,0).
 */
class XYMixerQaoa final : public Ansatz {
public:
    void set_weight(int k) override { k_ = k; }
    void bind(const IsingModel& model) override;
    double expectation(const QaoaParams& params) const override;
    Counts sample(const QaoaParams& params, std::size_t shots) const override;
    /// 2 CX per coupling + 4 CX per ring pair (2 for XX, 2 for YY).
    int two_qubit_gates_per_layer() const override {
        return 2 * static_cast<int>(J_.size()) + 4 * static_cast<int>(ra_.size());
    }
    std::string name() const override { return "xy"; }
    /// exp(-i beta (XX+YY)/2) is pi-periodic on the swap subspace, so search [0, pi].
    double beta_max() const override { return 3.141592653589793; }

    /// @brief Two-qubit gates of the one-off Dicke preparation.
    int dicke_two_qubit_gates() const;

    /**
     * @brief Samples the bare Dicke state |D^n_k> (no QAOA layers), for tests.
     * @return Shot counts; each of the C(n, k) weight-k strings should appear ~equally.
     */
    static Counts sample_dicke(int n, int k, std::size_t shots);

private:
    int n_ = 0;
    int k_ = -1;
    std::vector<double> h_;
    std::vector<int> pi_, pj_;
    std::vector<double> J_;
    std::vector<int> ra_, rb_;                 ///< ring pairs
    std::vector<int> dt_, da_, db_, dc_;       ///< Dicke gate list: type, qubits
    std::vector<double> dth_;                  ///< Dicke rotation angles
    struct Observable;
    std::shared_ptr<Observable> H_;
};

}  // namespace qaoa
