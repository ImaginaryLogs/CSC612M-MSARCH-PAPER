#pragma once
/**
 * @file exact_cuda.hpp
 * @brief The exact_cuda backend (src/exact_cuda.cu): GPU brute-force search with the same
 *        answer, energy and tie count as combo::solve_exact().
 * @see docs/modules/exact-cuda.md
 */
#include "module.hpp"

/// Largest k the kernel supports (its per-thread team array).
#define EXACT_CUDA_MAX_K 32

namespace combo {

/**
 * @brief Tries every k-combination of [0, n) on the GPU and keeps the best.
 *
 * Matches solve_exact() exactly: the same best team (the first in itertools.combinations
 * order among equal energies), the same energy bit for bit, and the same tie count.
 * t_h2d, t_kernel and t_d2h are CUDA-event times of the copies and the kernel; CUDA
 * context creation is excluded.
 * @param inst The instance.
 * @param max_blocks Thread blocks to launch (256 threads each); <= 0 picks 16 per SM.
 * @return The best team, its energy, the tie count and the timing.
 * @throws std::invalid_argument if n < k, k > EXACT_CUDA_MAX_K or C(n, k) >= 2^63;
 *         std::runtime_error on a CUDA error.
 */
Result solve_exact_cuda(const Instance& inst, int max_blocks = 0);

}  // namespace combo
