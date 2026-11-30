#pragma once
/**
 * @file exact_avx2.hpp
 * @brief The exact_avx2 backend: exact_cpu's brute-force search, with each team's last drug
 *        scored four at a time in assembly (src/asm/exact_avx2.asm, 256-bit ymm registers).
 *
 * Same teams in the same order, and every energy is summed exactly as combo::energy() sums
 * it, so the best team, its energy (bit for bit) and the tie count match exact_cpu. One
 * thread, like exact_cpu.
 * @see docs/modules/exact-avx2.md
 */
#include "module.hpp"

#include <cstdint>

extern "C" {

/**
 * @brief The kernel's input and output: all teams that start with one prefix of k - 1 drugs
 *        s0 < ... < s(k-2) and end with a last drug j, first <= j < n.
 *
 * The assembly reads it by fixed byte offsets (the S_* defines in exact_avx2.asm), and
 * exact_avx2.cpp checks those offsets at compile time, so change both together.
 */
struct ExactAvx2Scan {
    const float* w;           ///<  0  the n rewards
    const float* const* rows; ///<  8  n_rows pointers: the row of P of each prefix drug, in order
    const double* terms;      ///< 16  P[sa][sb] for 1 <= a < b <= k - 2, ordered by a, then b
    int64_t n_rows;           ///< 24  k - 1
    int64_t first;            ///< 32  first last drug to score
    int64_t n;                ///< 40  one past the last drug
    double reward;            ///< 48  0 + w[s0] + ... + w[s(k-2)]
    double penalty;           ///< 56  0 + P[s0][s1] + ... + P[s0][s(k-2)]
    double lam;               ///< 64  weight of the penalty
    double best;              ///< 72  in/out: the lowest energy so far
    int64_t best_last;        ///< 80  out: last drug of a new best found here, or -1
    uint64_t ties;            ///< 88  in/out: teams whose energy equals best
};

/**
 * @brief Scores every team of one prefix, four last drugs at a time, and updates best,
 *        best_last and ties as exact_cpu would, team by team. Reads nothing past the n-th
 *        reward or past P. Needs AVX.
 * @param scan The prefix; best and ties must hold the result of every earlier team.
 */
void exact_avx2_scan(ExactAvx2Scan* scan);

}  // extern "C"

namespace combo {

/**
 * @brief The exact_avx2 backend: tries every k-combination of [0, n) and keeps the best.
 * @param inst The instance.
 * @return What solve_exact() returns for it; mem_host_bytes counts this solver's arrays.
 * @throws std::invalid_argument if n < k, or w or P has the wrong size.
 * @throws std::runtime_error if the CPU or the operating system cannot run AVX2 code.
 */
Result solve_exact_avx2(const Instance& inst);

}  // namespace combo
