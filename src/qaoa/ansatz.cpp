/**
 * @file ansatz.cpp
 * @brief StandardQaoa: the CUDA-Q kernel, <H> via cudaq::observe and sampling via
 *        cudaq::sample. The only source file that runs circuits. See ansatz.hpp.
 */
#include "qaoa/ansatz.hpp"

#include <cudaq.h>

#include <stdexcept>

namespace qaoa {

/**
 * @brief CUDA-Q kernel of StandardQaoa: |+>^n, then exp(-i gamma H_C) and
 *        exp(-i beta sum X), p times.
 *
 * With RZ(t) = exp(-i t Z / 2): exp(-i gamma h Z) = RZ(2 gamma h) and
 * exp(-i gamma J ZZ) = CX . RZ_target(2 gamma J) . CX. No measurement: observe() needs the
 * bare state, and sample() measures every qubit.
 */
__qpu__ void standard_qaoa(int n, std::vector<double> gammas, std::vector<double> betas,
                           std::vector<double> hc, std::vector<int> pi, std::vector<int> pj,
                           std::vector<double> jc) {
    cudaq::qvector q(n);
    h(q);
    for (std::size_t layer = 0; layer < gammas.size(); layer++) {
        double g = gammas[layer];
        for (int i = 0; i < n; i++) rz(2.0 * g * hc[i], q[i]);
        for (std::size_t e = 0; e < jc.size(); e++) {
            x<cudaq::ctrl>(q[pi[e]], q[pj[e]]);
            rz(2.0 * g * jc[e], q[pj[e]]);
            x<cudaq::ctrl>(q[pi[e]], q[pj[e]]);
        }
        for (int i = 0; i < n; i++) rx(2.0 * betas[layer], q[i]);
    }
}

struct StandardQaoa::Observable {
    cudaq::spin_op op;
};

void StandardQaoa::bind(const IsingModel& m) {
    if (m.n < 1) throw std::invalid_argument("QAOA needs at least one qubit");
    n_ = m.n;
    h_ = m.h;
    pi_.clear();
    pj_.clear();
    J_.clear();
    // Start from a zero-weight identity so H always has n qubits' worth of terms.
    cudaq::spin_op op = 0.0 * cudaq::spin_op::i(n_ - 1);
    for (int i = 0; i < n_; ++i)
        if (h_[i] != 0.0) op += h_[i] * cudaq::spin_op::z(i);
    for (const auto& c : m.couplings) {
        pi_.push_back(c.i);
        pj_.push_back(c.j);
        J_.push_back(c.J);
        op += c.J * cudaq::spin_op::z(c.i) * cudaq::spin_op::z(c.j);
    }
    H_ = std::make_shared<Observable>(Observable{op});
}

double StandardQaoa::expectation(const QaoaParams& params) const {
    if (!H_) throw std::logic_error("StandardQaoa: bind() a model first");
    return cudaq::observe(standard_qaoa, H_->op, n_, params.gammas, params.betas, h_, pi_, pj_, J_)
        .expectation();
}

Counts StandardQaoa::sample(const QaoaParams& params, std::size_t shots) const {
    if (!H_) throw std::logic_error("StandardQaoa: bind() a model first");
    auto result = cudaq::sample(shots, standard_qaoa, n_, params.gammas, params.betas, h_, pi_,
                                pj_, J_);
    Counts out;
    for (auto& [bits, count] : result) out[bits] = count;
    return out;
}

}  // namespace qaoa
