#pragma once
/**
 * @file problem.hpp
 * @brief Problem layer of the QAOA pipeline: the drug-combination problem, its QUBO, and
 *        the Ising model the circuit encodes.
 *
 * Everything here is plain data plus arithmetic, with no CUDA-Q, so
 * tests/qaoa_math_test.cpp can check it without a GPU. The math is
 * docs/paper/01_drug_candidacy_proposal/appendices/formulation.tex:
 *
 *     f(S)  = -sum_{i in S} w_i + lambda * sum_{i<j in S} P_ij        (validation.judge())
 *     QUBO  E(x) = sum_i a_i x_i + sum_{i<j} b_ij x_i x_j + c
 *     Ising x_i = (1 - z_i) / 2, so a measured 1 means "selected"
 *           H = sum_i h_i Z_i + sum_{i<j} J_ij Z_i Z_j + C
 *
 * @see docs/modules/qaoa-cudaq.md
 */

#include <cstdint>
#include <map>
#include <vector>

/// @brief The QAOA pipeline (platform "qaoa"): problem, encoding, ansatz, optimizer,
///        decoder, solver and Sub-QUBO decomposition.
namespace qaoa {

/**
 * @brief The problem the solvers see (mirrors data_collectors.Instance): choose exactly k
 *        of n drugs.
 */
struct CombinationProblem {
    int n = 0;              ///< number of drugs (local variables)
    int k = 0;              ///< drugs to choose
    double lambda = 0.0;    ///< weight of the overlap penalty
    std::vector<double> w;  ///< rewards, size n
    std::vector<double> P;  ///< overlap penalties, size n*n, row-major, symmetric, zero diagonal
    /// var_map[i] is the global drug index of local variable i: the identity for a whole
    /// instance, a subset for a Sub-QUBO.
    std::vector<int> var_map;

    /**
     * @brief f(S) = -sum w_i + lambda * sum_{i<j} P_ij for a selection of local indices.
     * Equals validation.judge() on the same drugs.
     * @param selection Local indices of the chosen drugs.
     * @return The objective (lower is better).
     */
    double objective(const std::vector<int>& selection) const;
};

/**
 * @brief A QUBO over n binary variables, stored dense.
 *
 * E(x) = sum_i a[i] x_i + sum_{i<j} b[i*n+j] x_i x_j + offset.
 */
struct Qubo {
    int n = 0;                 ///< number of variables
    std::vector<double> a;     ///< linear terms, size n
    std::vector<double> b;     ///< pairwise terms, size n*n; only i < j is used
    double offset = 0.0;       ///< constant term
    /// How many variables a valid answer sets to 1: k for the whole problem, fewer after
    /// restrict() clamps some to 1.
    int target_ones = 0;
    std::vector<int> var_map;  ///< as in CombinationProblem::var_map

    /// @brief b_ij for either order of i and j (i != j).
    double pair(int i, int j) const { return i < j ? b[i * n + j] : b[j * n + i]; }

    /**
     * @brief E(x).
     * @param x One entry per variable, each 0 or 1.
     */
    double energy(const std::vector<uint8_t>& x) const;

    /// @brief Whether x sets exactly target_ones variables to 1.
    bool satisfies_count(const std::vector<uint8_t>& x) const;

    /**
     * @brief Sub-QUBO hook: fixes some variables and returns the QUBO over the rest.
     *
     * The fixed values are folded into the remaining linear terms and the offset, so for
     * every assignment of the free variables the energy equals the parent's energy with
     * the fixed values substituted. target_ones drops by the number fixed to 1, so the
     * "exactly k" constraint carries over. The free variables keep their order, and the
     * result's var_map holds their global indices, so its answers still name the right drugs.
     * @param fixed Local index -> 0 or 1.
     * @return The restricted QUBO.
     * @throws std::invalid_argument on an index outside [0, n) or a value other than 0/1.
     */
    Qubo restrict(const std::map<int, int>& fixed) const;
};

/// @brief One coupling J_ij Z_i Z_j, with i < j.
struct Coupling {
    int i;     ///< first qubit
    int j;     ///< second qubit, > i
    double J;  ///< coupling strength (scaled)
};

/**
 * @brief The Ising form of a QUBO, divided by `scale` so the largest |h| or |J| is 1.
 *
 * The scaling gives the angle gamma a comparable range across instances. The energy of a
 * spin pattern in QUBO units is E = scale * (sum h_i z_i + sum J_ij z_i z_j) + offset.
 */
struct IsingModel {
    int n = 0;                        ///< number of spins (qubits)
    std::vector<double> h;            ///< scaled fields, size n
    std::vector<Coupling> couplings;  ///< scaled couplings; zero couplings are dropped
    double offset = 0.0;              ///< constant, in QUBO units
    double scale = 1.0;               ///< factor back to QUBO units
    std::vector<int> var_map;         ///< as in Qubo::var_map

    /**
     * @brief Converts a QUBO with x_i = (1 - z_i) / 2.
     * @param q The QUBO.
     * @return The scaled Ising model; IsingModel::energy() reproduces Qubo::energy().
     */
    static IsingModel from_qubo(const Qubo& q);

    /**
     * @brief Energy in QUBO units of a bit pattern (maps z = 1 - 2x).
     * @param x One entry per variable, each 0 or 1.
     */
    double energy(const std::vector<uint8_t>& x) const;
};

}  // namespace qaoa
