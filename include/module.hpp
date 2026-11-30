#pragma once
/**
 * @file module.hpp
 * @brief The interface the native backends implement (exact_cpu so far).
 *
 * Mirrors python/module_interface.py's ModuleConfig and RunResultsMessage, so the pybind11
 * binding in each src/module_*.cpp has a thin, mechanical job: unpack the Python objects
 * into these structs, call a solve_*() below, and pack the Result back into a dict.
 *
 * @see docs/modules/module-interface.md
 */

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

/// @brief Types and solvers shared by the native backends.
namespace combo {

/**
 * @brief One problem instance: n drugs, choose k, reward w, pairwise overlap penalty P.
 * Mirrors data_collectors.Instance.
 */
struct Instance {
    std::string id;        ///< instance id, e.g. "ad_combo_n21_k3_seed1234"
    int n = 0;             ///< number of drugs
    int k = 0;             ///< drugs to choose
    double lam = 0.0;      ///< weight of the overlap penalty
    std::vector<float> w;  ///< rewards, size n
    std::vector<float> P;  ///< penalties, size n*n, row-major, symmetric, zero diagonal
};

/**
 * @brief Mirrors module_interface.ModuleConfig.
 *
 * T0/T1 < 0 means "use the default schedule" (ModuleConfig's None), since every backend
 * here only ever needs non-negative temperatures.
 */
struct Config {
    std::string platform;  ///< "exact_cpu", "scalar", "avx2", ...
    uint64_t seed = 0;     ///< random seed
    int chains = 1;        ///< independent SA chains
    int sweeps = 1000;     ///< SA sweeps per chain
    double T0 = -1.0;      ///< start temperature, < 0 = default
    double T1 = -1.0;      ///< end temperature, < 0 = default
    int trace_steps = 0;   ///< decisions to record per chain (agreement check only)
};

/**
 * @brief Mirrors the solver-facing fields of RunResultsMessage.
 * instance_id, platform, seed, chains and sweeps are added back by the Python side,
 * which already has them.
 */
struct Result {
    std::vector<int> best;    ///< the best team found, drug indices
    double e_solver = 0.0;    ///< its energy
    int ties = 0;             ///< other teams with the same energy (exact search only)
    double t_kernel = 0.0;    ///< seconds in the solver
    double t_h2d = 0.0;       ///< seconds copying to a device (0 on the CPU)
    double t_d2h = 0.0;       ///< seconds copying back (0 on the CPU)
    long long proposals = 0;  ///< teams scored (exact) or swaps proposed (SA)
    long long accepts = 0;    ///< swaps accepted (SA only)
    int launches = 0;         ///< exact_cuda: kernel launches the search was split into
    // Peak memory of the exact solvers (bytes).
    size_t mem_host_bytes = 0;          ///< the solver's host arrays
    size_t mem_device_bytes = 0;        ///< exact_cuda: GPU memory asked for
    size_t mem_device_driver_bytes = 0; ///< exact_cuda: fall in the driver's free GPU memory
};

/**
 * @brief E(selection) = -sum(w_i) + lambda * sum_{i<j in selection} P_ij.
 * Must stay numerically identical to validation.judge(): it is what every backend here
 * is scored against.
 * @param inst The instance.
 * @param selection Drug indices of the team.
 * @return The team's energy (lower is better).
 */
double energy(const Instance& inst, const std::vector<int>& selection);

/**
 * @brief The exact_cpu backend: tries every k-combination of [0, n) and keeps the best.
 * O(C(n,k) * k^2). Combinations are visited in itertools.combinations order, and the
 * first of several equal-energy teams wins.
 * @param inst The instance.
 * @return The best team, its energy, the tie count and the timing.
 * @throws std::invalid_argument if n < k (no k-combination exists).
 */
Result solve_exact(const Instance& inst);

}  // namespace combo
