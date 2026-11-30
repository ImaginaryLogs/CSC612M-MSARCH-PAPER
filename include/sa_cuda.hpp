#pragma once
/**
 * @file sa_cuda.hpp
 * @brief CUDA simulated annealing: version 1, one GPU thread per chain (platform "cuda",
 *        src/sa_cuda.cu), and version 2, one warp of 32 threads per chain (platform
 *        "cuda_v2", src/sa_cuda_v2.cu).
 *
 * Same problem, settings, random numbers and float arithmetic, in the same order, as
 * sa_scalar_solve() (include/sa_scalar.h) and sa_avx2_solve(). For the same seed all
 * four make identical accept/reject decisions and return the same best team, energy and
 * counters (paper test T7). They are compiled with --ftz=false and --fmad=false; the
 * latter is a safeguard, as neither annealer multiplies and then adds in float.
 *
 * A run is split into several short kernel launches, because Windows resets a display GPU
 * whose kernel runs longer than about 2 seconds (TDR); each chain's state is kept in
 * device memory between launches. How the work is split never changes a decision.
 *
 * CUDA failures (no device, launch errors) throw std::runtime_error; running out of host
 * or device memory returns SA_ERR_NO_MEMORY.
 * @see docs/modules/sa-cuda.md
 */
#include "sa_scalar.h" /* SaProblem, SaSettings, SaResult, SaStatus, sa_status_message */

#include <cstdint>
#include <string>

/// How the work is run. No option changes any decision.
struct SaCudaOptions {
    double target_launch_seconds = 0.1;  ///< launches are sized to take about this long
    long long max_steps_per_launch = 0;  ///< cap on proposals per chain per launch; 0 = none
    /// v2 only. true: every lane judges one of the next 32 proposals at once, and the warp
    /// commits the first accepted one. false: lane 0 judges one proposal at a time and
    /// broadcasts it (the proposal document's description).
    bool v2_speculate = true;
    /// v2 only: warps (chains) per thread block; fewer are used when their shared memory
    /// does not fit. 0 = the default, 4.
    int v2_chains_per_block = 0;
    /// v2 only: keep each chain's g in global memory even when it fits in shared memory.
    /// v2 does this by itself for an n too large for shared memory; the tests force it to
    /// check that path at small n.
    bool v2_g_in_global = false;
};

/// What a run did on the GPU.
struct SaCudaStats {
    double t_h2d = 0.0;     ///< seconds copying inputs to the GPU (CUDA events)
    double t_kernel = 0.0;  ///< seconds from the first to the end of the last kernel
    double t_d2h = 0.0;     ///< seconds copying results back
    int launches = 0;       ///< annealing launches (the setup kernel is not counted)
    int blocks = 0;         ///< thread blocks per launch (v1: 32 threads each)
    int chains_per_block = 0;        ///< v2: warps per block
    size_t shared_bytes_per_block = 0; ///< v2: dynamic shared memory per block
    bool g_in_shared = false;        ///< v2: whether the chains' g sat in shared memory
    // Peak memory of the solve (shared memory, which is on-chip, is not included).
    size_t device_bytes = 0;         ///< most GPU memory asked for at once (cudaMalloc)
    /// How much the driver's free GPU memory fell from before the first allocation to
    /// after the last kernel. It includes what CUDA reserves on its own (loaded code,
    /// stack space, allocation granules) the first time in a process, and can be 0 later,
    /// when CUDA reuses memory it already holds. Other programs also affect it.
    size_t device_driver_bytes = 0;
    size_t host_bytes = 0;           ///< the solver's host arrays (model, results, trace copy)
};

/**
 * @brief Same contract as sa_scalar_solve(), run on the GPU with one thread per chain (v1).
 * @param options How to split the work; nullptr for the defaults.
 * @param stats Receives GPU timings and launch counts; may be nullptr.
 * @throws std::runtime_error on a CUDA error, including when there is no CUDA device.
 */
SaStatus sa_cuda_solve(const SaProblem *problem, const SaSettings *settings, SaResult *result,
                       uint8_t *trace, const SaCudaOptions *options = nullptr,
                       SaCudaStats *stats = nullptr);

/**
 * @brief Same contract as sa_cuda_solve(), run with one warp per chain (v2). Each chain's
 *        g and team live in the block's shared memory, and the 32 lanes update g together.
 *        When g does not fit there, it stays in global memory (stats->g_in_shared).
 * @throws std::invalid_argument when n is larger than sa_cuda_v2_max_n(): even one chain's
 *         team would not fit in a block's shared memory.
 * @throws std::runtime_error on a CUDA error, including when there is no CUDA device.
 */
SaStatus sa_cuda_v2_solve(const SaProblem *problem, const SaSettings *settings, SaResult *result,
                          uint8_t *trace, const SaCudaOptions *options = nullptr,
                          SaCudaStats *stats = nullptr);

/// The largest n that v2 can run on this GPU (one chain's team in one block's shared
/// memory; its g too, up to about a third of that n), or 0 when there is no CUDA device.
int sa_cuda_v2_max_n();

/// The CUDA device the annealers use, or "" when there is none.
std::string sa_cuda_device_name();

/**
 * @brief The kernels' Philox4x32-10, run on the GPU so tests can check it against the
 *        scalar one.
 * @param counters 4 * count words; counter i is words [4i, 4i + 4).
 * @param key The two key words, shared by all counters.
 * @param out Receives 4 * count words, laid out like counters.
 * @param count Number of blocks, >= 0.
 * @throws std::runtime_error on a CUDA error.
 */
void sa_cuda_philox(const uint32_t *counters, const uint32_t key[2], uint32_t *out, int count);
