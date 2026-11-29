#pragma once
/**
 * @file sa_cuda.hpp
 * @brief CUDA simulated annealing, version 1: one GPU thread per chain (platform "cuda",
 *        src/sa_cuda.cu).
 *
 * Same problem, settings, random numbers and float arithmetic, in the same order, as
 * sa_scalar_solve() (include/sa_scalar.h) and sa_avx2_solve(). For the same seed all
 * three make identical accept/reject decisions and return the same best team, energy and
 * counters (paper test T7). This relies on compiling with --fmad=false: with fused
 * multiply-add on, nvcc may round differently from the CPU.
 *
 * Chain state lives in device memory, interleaved so that element v of chain t is at
 * [v * chains + t]. A run is split into several short kernel launches, because Windows
 * resets a display GPU whose kernel runs longer than about 2 seconds (TDR). How the work
 * is split never changes a decision.
 *
 * CUDA failures (no device, launch errors) throw std::runtime_error; running out of host
 * or device memory returns SA_ERR_NO_MEMORY.
 * @see docs/modules/sa-cuda.md
 */
#include "sa_scalar.h" /* SaProblem, SaSettings, SaResult, SaStatus, sa_status_message */

#include <cstdint>
#include <string>

/// How a run is split into kernel launches. Never changes any decision.
struct SaCudaOptions {
    double target_launch_seconds = 0.1;  ///< launches are sized to take about this long
    long long max_steps_per_launch = 0;  ///< cap on proposals per chain per launch; 0 = none
};

/// What a run did on the GPU.
struct SaCudaStats {
    double t_h2d = 0.0;     ///< seconds copying inputs to the GPU (CUDA events)
    double t_kernel = 0.0;  ///< seconds from the first to the end of the last kernel
    double t_d2h = 0.0;     ///< seconds copying results back
    int launches = 0;       ///< annealing launches (the setup kernel is not counted)
    int blocks = 0;         ///< thread blocks per launch, 256 threads each
};

/**
 * @brief Same contract as sa_scalar_solve(), run on the GPU with one thread per chain.
 * @param options How to split the work; nullptr for the defaults.
 * @param stats Receives GPU timings and launch counts; may be nullptr.
 * @throws std::runtime_error on a CUDA error, including when there is no CUDA device.
 */
SaStatus sa_cuda_solve(const SaProblem *problem, const SaSettings *settings, SaResult *result,
                       uint8_t *trace, const SaCudaOptions *options = nullptr,
                       SaCudaStats *stats = nullptr);

/// The CUDA device that sa_cuda_solve() uses, or "" when there is none.
std::string sa_cuda_device_name();

/**
 * @brief The kernel's Philox4x32-10, run on the GPU so tests can check it against the
 *        scalar one.
 * @param counters 4 * count words; counter i is words [4i, 4i + 4).
 * @param key The two key words, shared by all counters.
 * @param out Receives 4 * count words, laid out like counters.
 * @param count Number of blocks, >= 0.
 * @throws std::runtime_error on a CUDA error.
 */
void sa_cuda_philox(const uint32_t *counters, const uint32_t key[2], uint32_t *out, int count);
