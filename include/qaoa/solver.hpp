#pragma once
/**
 * @file solver.hpp
 * @brief QaoaSolver (Facade + Template Method): one QAOA solve of one QUBO.
 *
 * The fixed sequence is
 *
 *     Qubo -> IsingModel -> Ansatz::bind -> AngleOptimizer (cost = <H>) -> sample -> Decoder
 *
 * with each step a strategy injected at construction. It takes a Qubo, not an Instance,
 * so a Sub-QUBO from decomposition.hpp is solved by exactly the same code. make_solver()
 * is the factory that turns a QaoaConfig into a wired-up solver.
 *
 * @see docs/modules/qaoa-cudaq.md
 */

#include "qaoa/ansatz.hpp"
#include "qaoa/decoder.hpp"
#include "qaoa/optimizer.hpp"
#include "qaoa/problem.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace qaoa {

/**
 * @brief Sub-QUBO decomposition settings (decomposition.hpp). window = 0 solves the whole
 *        QUBO in one circuit.
 */
struct DecompositionConfig {
    int window = 0;                ///< qubits per sub-circuit (m); 0 = no decomposition
    int max_rounds = 20;           ///< upper bound on split -> solve -> merge rounds
    int patience = 3;              ///< stop after this many rounds without an improvement
    double greedy_share = 0.5;     ///< share of each window's outsiders picked by impact
    std::string start = "greedy";  ///< first team: "greedy" (greedy_start) or "random" (random_start)
    int restarts = 1;              ///< independent runs (the first from `start`, the rest random); best kept
    int kicks = 0;                 ///< iterated local search: perturb the best team this many times when stuck
    int kick_size = 2;             ///< team members swapped out at random per kick
    std::string rule = "random";   ///< non-impact outsiders: "random" each round or "rotate" through all
    std::string impact = "join";   ///< impact ranking: "join" (g_j) or "swap" (best single swap with the team)
};

/**
 * @brief Everything a QAOA run can be configured with (mirrors the qaoa_* fields of
 *        module_interface.ModuleConfig).
 */
struct QaoaConfig {
    int p = 1;                         ///< circuit depth
    double penalty_mult = 1.1;         ///< penalty A as a multiple of the proven bound, > 1
    std::size_t shots = 8192;          ///< final samples
    uint64_t seed = 0;                 ///< seed of the sampler and of any random starts
    InterpCobylaSettings optimizer{};  ///< angle-tuning settings
    int max_qubits = 26;               ///< 2^26 fp32 amplitudes = 512 MiB, fits the 4 GB RTX 3050 Ti;
                                       ///< raise with ModuleConfig.qaoa_max_qubits on a bigger GPU (8 B x 2^n)
    std::string ansatz = "standard";   ///< circuit family: "standard" (X mixer, penalty QUBO) or
                                       ///< "xy" (Dicke start + XY mixer, unpenalized QUBO)
    /// Ablation: "qaoa" (default) runs the circuit; "exact" solves every QUBO handed to
    /// solve() by enumerating its valid patterns, with no circuit. Used inside the
    /// decomposition to separate what the windows contribute from what QAOA contributes.
    std::string inner = "qaoa";
    /// Visualization only (python/visualize.py): keep <H> of every circuit evaluation and
    /// the most frequent samples in the SolveReport. Off for timed runs.
    bool record_history = false;
    std::size_t top_samples = 32;      ///< how many samples record_history keeps
    DecompositionConfig decomposition{};  ///< Sub-QUBO decomposition settings
};

/// @brief The result of one QaoaSolver::solve().
struct SolveReport {
    Decoded decoded;                 ///< the best valid sample and the sample statistics
    QaoaParams params;               ///< the tuned angles
    double expectation = 0.0;        ///< <H> at the tuned angles, in QUBO energy units
    int evaluations = 0;             ///< circuit evaluations spent tuning
    int qubits = 0;                  ///< circuit width
    int two_qubit_gates_per_layer = 0;  ///< see Ansatz::two_qubit_gates_per_layer()
    double t_optimize = 0.0;         ///< seconds spent tuning the angles (all circuit evaluations)
    double t_sample = 0.0;           ///< seconds spent on final sampling and decoding

    /// @brief One measured bitstring, kept only with QaoaConfig::record_history.
    struct Sample {
        std::string bits;            ///< character i = qubit i
        std::size_t count = 0;       ///< shots
        std::vector<int> selection;  ///< indices of the 1 bits, via Qubo::var_map
        bool valid = false;          ///< satisfies the exactly-k count
        double energy = 0.0;         ///< QUBO energy (= f when valid; includes the penalty otherwise)
    };
    std::vector<double> history;     ///< <H> per evaluation in QUBO units, in call order (record_history)
    std::vector<Sample> top_samples; ///< most frequent bitstrings, most frequent first (record_history)
};

/**
 * @brief Runs the QAOA stages in a fixed order with injected strategies.
 */
class QaoaSolver {
public:
    /**
     * @param ansatz    The circuit.
     * @param optimizer The angle optimizer.
     * @param decoder   The sample decoder.
     * @param config    Depth, shots, seed and limits.
     * @throws std::invalid_argument on a null strategy or shots < 1.
     */
    QaoaSolver(std::unique_ptr<Ansatz> ansatz, std::unique_ptr<AngleOptimizer> optimizer,
               Decoder decoder, QaoaConfig config);

    /**
     * @brief Solves one QUBO: encode, tune the angles on <H>, sample, decode.
     * @param qubo The QUBO, at most config().max_qubits variables.
     * @return The decoded answer and diagnostics.
     * @throws std::invalid_argument if the QUBO is empty or wider than max_qubits.
     */
    SolveReport solve(const Qubo& qubo) const;

    /// @brief The configuration this solver was built with.
    const QaoaConfig& config() const { return config_; }

private:
    std::unique_ptr<Ansatz> ansatz_;
    std::unique_ptr<AngleOptimizer> optimizer_;
    Decoder decoder_;
    QaoaConfig config_;
};

/**
 * @brief Factory: builds the solver a QaoaConfig describes (ansatz, InterpCobyla, Decoder).
 * @param config The configuration.
 * @return A ready QaoaSolver.
 * @throws std::invalid_argument on an unknown ansatz name.
 */
std::unique_ptr<QaoaSolver> make_solver(const QaoaConfig& config);

}  // namespace qaoa
