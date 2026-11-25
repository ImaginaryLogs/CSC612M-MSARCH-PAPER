#pragma once
/**
 * @file decoder.hpp
 * @brief Decoder: measured bitstrings -> the best valid answer plus sample statistics.
 *
 * A sample is valid when it sets exactly Qubo::target_ones variables to 1. Invalid samples
 * are counted but never repaired (quantum.tex, "Reading the answers"). Valid samples are
 * scored with the QUBO, which equals f(S) on them because the penalty is zero there.
 *
 * @see docs/modules/qaoa-cudaq.md
 */

#include "qaoa/ansatz.hpp"
#include "qaoa/problem.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace qaoa {

/// @brief Statistics over all shots of one sampling.
struct SampleStats {
    std::size_t shots = 0;        ///< total shots
    std::size_t valid_shots = 0;  ///< shots with exactly target_ones ones
    std::size_t best_shots = 0;   ///< shots that hit the best valid energy found
    std::size_t distinct = 0;     ///< distinct bitstrings seen
    /// @brief valid_shots / shots (0 with no shots).
    double valid_share() const { return shots ? double(valid_shots) / shots : 0.0; }
    /// @brief best_shots / shots (0 with no shots).
    double best_share() const { return shots ? double(best_shots) / shots : 0.0; }
    double mean_valid_energy = 0.0;  ///< mean QUBO energy over valid shots; NaN when there were none
};

/// @brief The decoded answer of one sampling.
struct Decoded {
    bool found = false;          ///< false: no valid sample at all
    std::vector<int> selection;  ///< global indices (via Qubo::var_map) of the winner's ones, sorted
    std::vector<uint8_t> bits;   ///< the winning local bit pattern
    double energy = 0.0;         ///< QUBO energy of the winner (= f on valid answers)
    int ties = 0;                ///< other distinct valid bitstrings with the same energy
    SampleStats stats;           ///< statistics over all shots
};

/**
 * @brief Picks the lowest-energy valid sample; ties are broken by bit pattern so the
 *        answer is deterministic.
 */
class Decoder {
public:
    /// @param tol Relative tolerance for "same energy" when counting ties and best shots.
    explicit Decoder(double tol = 1e-9) : tol_(tol) {}

    /**
     * @brief Decodes one sampling.
     * @param counts Shot counts per bitstring.
     * @param qubo The QUBO the circuit encoded (gives energies, target_ones and var_map).
     * @return The best valid answer and the statistics.
     * @throws std::runtime_error on a bitstring that is not all '0'/'1'.
     */
    Decoded decode(const Counts& counts, const Qubo& qubo) const;

    /**
     * @brief Bitstring -> bits, character i = qubit i.
     * @throws std::runtime_error on a character other than '0' or '1'.
     */
    static std::vector<uint8_t> bits_of(const std::string& bitstring);

private:
    double tol_;
};

}  // namespace qaoa
