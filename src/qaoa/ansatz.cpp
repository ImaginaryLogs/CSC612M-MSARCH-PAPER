/**
 * @file ansatz.cpp
 * @brief StandardQaoa and XYMixerQaoa: the CUDA-Q kernels, <H> via cudaq::observe and
 *        sampling via cudaq::sample. The only source file that runs circuits. See ansatz.hpp.
 */
#include "qaoa/ansatz.hpp"

#include <cudaq.h>

#include <cmath>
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

// ---- XYMixerQaoa ----------------------------------------------------------------------

namespace {

/// Gate list of the Dicke preparation, built on the host so the kernel only replays it.
/// type 0 = X(a); 1 = CX(a -> b); 2 = RY(theta) on b controlled by a;
/// 3 = RY(theta) on c controlled by a and b.
struct DickeOps {
    std::vector<int> t, a, b, c;
    std::vector<double> th;
    void push(int type, int qa, int qb = 0, int qc = 0, double theta = 0.0) {
        t.push_back(type), a.push_back(qa), b.push_back(qb), c.push_back(qc), th.push_back(theta);
    }
};

/**
 * Baertschi & Eidenbenz (2019), "Deterministic preparation of Dicke states", with their
 * 1-based qubit numbers mapped to q[i - 1]. SCS_{l,kk} acts on qubits l-kk .. l:
 *   2-qubit block on (l-1, l):   CX(l-1 -> l); CRY(2 acos sqrt(1/l)) ctrl l, target l-1; CX(l-1 -> l)
 *   3-qubit block on (l-m, l-m+1, l), m = 2..kk:
 *                                CX(l-m -> l); CCRY(2 acos sqrt(m/l)) ctrls l, l-m+1, target l-m; CX(l-m -> l)
 * U = prod_{l=n}^{k+1} SCS_{l,k} * prod_{l=k}^{2} SCS_{l,l-1}, applied to |0^{n-k} 1^k>.
 */
DickeOps dicke_ops(int n, int k) {
    if (n < 1 || k < 0 || k > n) throw std::invalid_argument("Dicke state needs 0 <= k <= n");
    DickeOps ops;
    for (int i = n - k; i < n; ++i) ops.push(0, i);
    if (k == 0 || k == n) return ops;  // |0^n> and |1^n> are already the Dicke states
    auto scs = [&](int l, int kk) {
        ops.push(1, l - 2, l - 1);
        ops.push(2, l - 1, l - 2, 0, 2.0 * std::acos(std::sqrt(1.0 / l)));
        ops.push(1, l - 2, l - 1);
        for (int m = 2; m <= kk; ++m) {
            ops.push(1, l - m - 1, l - 1);
            ops.push(3, l - 1, l - m, l - m - 1, 2.0 * std::acos(std::sqrt(static_cast<double>(m) / l)));
            ops.push(1, l - m - 1, l - 1);
        }
    };
    for (int l = n; l >= k + 1; --l) scs(l, k);
    for (int l = k; l >= 2; --l) scs(l, l - 1);
    return ops;
}

}  // namespace

/// CUDA-Q kernel: the bare Dicke state (tests only).
__qpu__ void dicke_only(int n, std::vector<int> dt, std::vector<int> da, std::vector<int> db,
                        std::vector<int> dc, std::vector<double> dth) {
    cudaq::qvector q(n);
    // Dicke preparation: replay the host-built gate list (see dicke_ops()). Inlined in
    // each kernel: nvq++ cannot pass a qvector to a helper kernel taking a qview.
    for (std::size_t o = 0; o < dt.size(); o++) {
        if (dt[o] == 0) {
            x(q[da[o]]);
        } else if (dt[o] == 1) {
            x<cudaq::ctrl>(q[da[o]], q[db[o]]);
        } else if (dt[o] == 2) {
            ry<cudaq::ctrl>(dth[o], q[da[o]], q[db[o]]);
        } else {
            ry<cudaq::ctrl>(dth[o], q[da[o]], q[db[o]], q[dc[o]]);
        }
    }
}

/**
 * @brief CUDA-Q kernel of XYMixerQaoa: |D^n_k>, then p times the cost layer (as in
 *        standard_qaoa) and the ring XY mixer.
 *
 * XY(beta) on (i, j) = RXX(beta) RYY(beta): RXX = (H x H) RZZ (H x H) and
 * RYY = (RX(-pi/2) x RX(-pi/2)) RZZ (RX(pi/2) x RX(pi/2)), with RZZ(t) = CX . RZ_j(t) . CX.
 */
__qpu__ void xy_qaoa(int n, std::vector<int> dt, std::vector<int> da, std::vector<int> db,
                     std::vector<int> dc, std::vector<double> dth, std::vector<double> gammas,
                     std::vector<double> betas, std::vector<double> hc, std::vector<int> pi,
                     std::vector<int> pj, std::vector<double> jc, std::vector<int> ra, std::vector<int> rb) {
    cudaq::qvector q(n);
    // Dicke preparation: replay the host-built gate list (see dicke_ops()). Inlined in
    // each kernel: nvq++ cannot pass a qvector to a helper kernel taking a qview.
    for (std::size_t o = 0; o < dt.size(); o++) {
        if (dt[o] == 0) {
            x(q[da[o]]);
        } else if (dt[o] == 1) {
            x<cudaq::ctrl>(q[da[o]], q[db[o]]);
        } else if (dt[o] == 2) {
            ry<cudaq::ctrl>(dth[o], q[da[o]], q[db[o]]);
        } else {
            ry<cudaq::ctrl>(dth[o], q[da[o]], q[db[o]], q[dc[o]]);
        }
    }
    for (std::size_t layer = 0; layer < gammas.size(); layer++) {
        double g = gammas[layer];
        for (int i = 0; i < n; i++) rz(2.0 * g * hc[i], q[i]);
        for (std::size_t e = 0; e < jc.size(); e++) {
            x<cudaq::ctrl>(q[pi[e]], q[pj[e]]);
            rz(2.0 * g * jc[e], q[pj[e]]);
            x<cudaq::ctrl>(q[pi[e]], q[pj[e]]);
        }
        double b = betas[layer];
        for (std::size_t e = 0; e < ra.size(); e++) {
            int i = ra[e];
            int j = rb[e];
            h(q[i]);
            h(q[j]);
            x<cudaq::ctrl>(q[i], q[j]);
            rz(b, q[j]);
            x<cudaq::ctrl>(q[i], q[j]);
            h(q[i]);
            h(q[j]);
            rx(1.5707963267948966, q[i]);
            rx(1.5707963267948966, q[j]);
            x<cudaq::ctrl>(q[i], q[j]);
            rz(b, q[j]);
            x<cudaq::ctrl>(q[i], q[j]);
            rx(-1.5707963267948966, q[i]);
            rx(-1.5707963267948966, q[j]);
        }
    }
}

struct XYMixerQaoa::Observable {
    cudaq::spin_op op;
};

void XYMixerQaoa::bind(const IsingModel& m) {
    if (m.n < 1) throw std::invalid_argument("QAOA needs at least one qubit");
    if (k_ < 0 || k_ > m.n) throw std::logic_error("XYMixerQaoa: set_weight(k) with 0 <= k <= n before bind()");
    n_ = m.n;
    h_ = m.h;
    pi_.clear(), pj_.clear(), J_.clear(), ra_.clear(), rb_.clear();
    cudaq::spin_op op = 0.0 * cudaq::spin_op::i(n_ - 1);
    for (int i = 0; i < n_; ++i)
        if (h_[i] != 0.0) op += h_[i] * cudaq::spin_op::z(i);
    for (const auto& c : m.couplings) {
        pi_.push_back(c.i), pj_.push_back(c.j), J_.push_back(c.J);
        op += c.J * cudaq::spin_op::z(c.i) * cudaq::spin_op::z(c.j);
    }
    for (int i = 0; i + 1 < n_; ++i) ra_.push_back(i), rb_.push_back(i + 1);
    if (n_ > 2) ra_.push_back(n_ - 1), rb_.push_back(0);
    const DickeOps d = dicke_ops(n_, k_);
    dt_ = d.t, da_ = d.a, db_ = d.b, dc_ = d.c, dth_ = d.th;
    H_ = std::make_shared<Observable>(Observable{op});
}

int XYMixerQaoa::dicke_two_qubit_gates() const {
    int g = 0;
    for (int t : dt_) g += (t == 1 || t == 2) ? 1 : (t == 3 ? 2 : 0);  // CCRY counted as 2
    return g;
}

double XYMixerQaoa::expectation(const QaoaParams& params) const {
    if (!H_) throw std::logic_error("XYMixerQaoa: bind() a model first");
    return cudaq::observe(xy_qaoa, H_->op, n_, dt_, da_, db_, dc_, dth_, params.gammas, params.betas, h_, pi_,
                          pj_, J_, ra_, rb_)
        .expectation();
}

Counts XYMixerQaoa::sample(const QaoaParams& params, std::size_t shots) const {
    if (!H_) throw std::logic_error("XYMixerQaoa: bind() a model first");
    auto result = cudaq::sample(shots, xy_qaoa, n_, dt_, da_, db_, dc_, dth_, params.gammas, params.betas, h_,
                                pi_, pj_, J_, ra_, rb_);
    Counts out;
    for (auto& [bits, count] : result) out[bits] = count;
    return out;
}

Counts XYMixerQaoa::sample_dicke(int n, int k, std::size_t shots) {
    const DickeOps d = dicke_ops(n, k);
    auto result = cudaq::sample(shots, dicke_only, n, d.t, d.a, d.b, d.c, d.th);
    Counts out;
    for (auto& [bits, count] : result) out[bits] = count;
    return out;
}

}  // namespace qaoa
