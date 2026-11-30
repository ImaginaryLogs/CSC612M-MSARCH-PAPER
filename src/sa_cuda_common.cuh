#pragma once
/**
 * @file sa_cuda_common.cuh
 * @brief What both CUDA annealers share: v1 (src/sa_cuda.cu, one thread per chain) and v2
 *        (src/sa_cuda_v2.cu, one warp per chain).
 *
 * Everything that has to match src/sa_scalar.c for the decisions to be identical is here
 * once: the Philox4x32-10 generator and its counters, the float model (w, lambda*P, the
 * -ln u table and the temperatures, all built on the host), the argument checks and the
 * choice of the winning chain. Also the host plumbing: device buffers, CUDA events, and
 * the loop that splits a run into launches short enough for Windows TDR.
 *
 * Internal to the two .cu files; each gets its own copy (anonymous namespace).
 */
#include "sa_cuda.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int kAcceptTableSize = 4096;     // as sa_scalar.c
constexpr int kAcceptTableShift = 20;      // 32 - 12 bits of L-table index
constexpr int kRefreshEveryAccepts = 1000; // as sa_scalar.c
constexpr uint32_t kStreamProposal = 0;    // Philox counter word 3
constexpr uint32_t kStreamStart = 1;
constexpr long long kFirstLaunchSteps = 16; // per chain, before there is a timing
constexpr int kGroup = 4;                   // drugs per float4 of g and lambda*P

/* ------------------------------------------------------------------------- */
/* Device code                                                                */
/* ------------------------------------------------------------------------- */

struct Draw {
    uint32_t v[4];
};

/// sa_philox4x32_10() of sa_scalar.c.
__device__ __forceinline__ Draw philox4x32_10(uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3,
                                              uint32_t k0, uint32_t k1) {
    for (int round = 0; round < 10; ++round) {
        if (round > 0) {
            k0 += 0x9E3779B9u;
            k1 += 0xBB67AE85u;
        }
        const uint32_t hi0 = __umulhi(0xD2511F53u, c0);
        const uint32_t lo0 = 0xD2511F53u * c0;
        const uint32_t hi1 = __umulhi(0xCD9E8D57u, c2);
        const uint32_t lo1 = 0xCD9E8D57u * c2;
        const uint32_t next0 = hi1 ^ c1 ^ k0;
        const uint32_t next2 = hi0 ^ c3 ^ k1;
        c0 = next0;
        c1 = lo1;
        c2 = next2;
        c3 = lo0;
    }
    return Draw{{c0, c1, c2, c3}};
}

/// random_below() of sa_scalar.c: the high 32 bits of r * bound.
__device__ __forceinline__ int random_below(uint32_t r, int bound) {
    return static_cast<int>(__umulhi(r, static_cast<uint32_t>(bound)));
}

/* ------------------------------------------------------------------------- */
/* Host plumbing                                                              */
/* ------------------------------------------------------------------------- */

inline void check(cudaError_t err, const char *what) {
    if (err == cudaSuccess) return;
    if (err == cudaErrorMemoryAllocation) throw std::bad_alloc();
    throw std::runtime_error(std::string("sa_cuda: ") + what + ": " + cudaGetErrorString(err));
}

/// GPU memory of the solve running on this thread, for SaCudaStats' peak figures.
struct DeviceMemory {
    size_t held = 0;          // bytes asked for and not yet freed
    size_t peak = 0;          // the most of `held`
    size_t free_at_start = 0; // the driver's free memory before the first allocation
};
thread_local DeviceMemory device_memory;

inline size_t driver_free_bytes() {
    size_t free_bytes = 0, total_bytes = 0;
    check(cudaMemGetInfo(&free_bytes, &total_bytes), "cudaMemGetInfo");
    return free_bytes;
}

/// Starts a solve's memory figures; call after the CUDA context exists.
inline void start_memory_stats() {
    device_memory = DeviceMemory{};
    device_memory.free_at_start = driver_free_bytes();
}

/// Fills the memory figures; call while the solve's device buffers are still alive.
inline void finish_memory_stats(SaCudaStats &stats) {
    stats.device_bytes = device_memory.peak;
    const size_t free_now = driver_free_bytes();
    stats.device_driver_bytes =
        device_memory.free_at_start > free_now ? device_memory.free_at_start - free_now : 0;
}

/// A device array of `count` elements (never a zero-byte request).
template <class T>
struct DeviceBuffer {
    T *p = nullptr;
    size_t bytes = 0;
    explicit DeviceBuffer(size_t count) : bytes(count * sizeof(T)) {
        check(cudaMalloc(&p, bytes + sizeof(T)), "cudaMalloc");
        device_memory.held += bytes + sizeof(T);
        device_memory.peak = std::max(device_memory.peak, device_memory.held);
    }
    ~DeviceBuffer() {
        cudaFree(p);
        device_memory.held -= bytes + sizeof(T);
    }
    DeviceBuffer(const DeviceBuffer &) = delete;
    DeviceBuffer &operator=(const DeviceBuffer &) = delete;
    void upload(const T *host) {
        if (bytes) check(cudaMemcpy(p, host, bytes, cudaMemcpyHostToDevice), "copy to device");
    }
    void download(T *host) const {
        if (bytes) check(cudaMemcpy(host, p, bytes, cudaMemcpyDeviceToHost), "copy from device");
    }
};

struct Event {
    cudaEvent_t e{};
    Event() { check(cudaEventCreate(&e), "cudaEventCreate"); }
    ~Event() { cudaEventDestroy(e); }
    Event(const Event &) = delete;
    Event &operator=(const Event &) = delete;
    void record() { check(cudaEventRecord(e), "cudaEventRecord"); }
};

inline double seconds_between(const Event &a, const Event &b) {
    float ms = 0.0f;
    check(cudaEventElapsedTime(&ms, a.e, b.e), "cudaEventElapsedTime");
    return ms / 1e3;
}

inline void require_device() {
    int count = 0;
    const cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess || count < 1) {
        throw std::runtime_error(std::string("sa_cuda: no CUDA device (") +
                                 cudaGetErrorString(err) + ")");
    }
}

/// Runs launch(first_step, end_step) until every chain has done `total` proposals, sizing
/// each launch to take about options.target_launch_seconds. Windows resets a display GPU
/// whose kernel runs longer than about 2 s (TDR). How a run is split changes no decision.
template <class Launch>
void run_in_launches(long long total, const SaCudaOptions &options, SaCudaStats &stats,
                     const Launch &launch) {
    const long long cap = options.max_steps_per_launch > 0 ? options.max_steps_per_launch : total;
    const double target = options.target_launch_seconds > 0 ? options.target_launch_seconds : 0.1;
    long long chunk = std::min(kFirstLaunchSteps, cap);
    for (long long step = 0; step < total;) {
        const long long end = std::min(total, step + chunk);
        const auto started = std::chrono::steady_clock::now();
        launch(step, end);
        check(cudaGetLastError(), "launch annealing kernel");
        check(cudaDeviceSynchronize(), "annealing kernel");
        const double took = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        ++stats.launches;
        // Size the next launch from this one: grow at most 4x, so a launch cannot
        // overshoot by much. Cooling only makes steps cheaper.
        const double scale = std::max(0.25, std::min(4.0, target / std::max(took, 1e-6)));
        chunk = std::max(1LL, std::min(cap, static_cast<long long>((end - step) * scale)));
        step = end;
    }
}

/* ------------------------------------------------------------------------- */
/* The model, exactly as sa_scalar.c builds it                                */
/* ------------------------------------------------------------------------- */

/// The same checks, in the same order, as sa_scalar.c.
inline SaStatus check_arguments(const SaProblem *p, const SaSettings *s, const SaResult *r,
                                const uint8_t *trace) {
    if (p == nullptr || s == nullptr || r == nullptr) return SA_ERR_BAD_ARGUMENT;
    if (p->n < 0 || p->k < 0 || p->k > p->n || !std::isfinite(p->lambda)) return SA_ERR_BAD_ARGUMENT;
    if (p->n > 0 && (p->w == nullptr || p->P == nullptr)) return SA_ERR_BAD_ARGUMENT;
    if (p->k > 0 && r->best == nullptr) return SA_ERR_BAD_ARGUMENT;
    if (s->chains < 1 || s->sweeps < 1 || s->trace_steps < 0) return SA_ERR_BAD_ARGUMENT;
    if (s->trace_steps > 0 && trace == nullptr) return SA_ERR_BAD_ARGUMENT;
    if (!(s->t1 > 0.0 && s->t0 >= s->t1 && std::isfinite(s->t0))) return SA_ERR_BAD_ARGUMENT;
    return SA_OK;
}

/// n rounded up to a multiple of kGroup: the length of a padded row.
inline size_t row_length(size_t n) { return (n + kGroup - 1) / kGroup * kGroup; }

/// The float inputs, built exactly as model_create() and schedule_create() in sa_scalar.c.
/// w and every row of lambda*P are zero padded to row_length(n) so the kernels can load
/// them as float4.
struct HostModel {
    std::vector<float> w;     // row_length(n)
    std::vector<float> lam_p; // n rows of row_length(n), exactly symmetric, zero diagonal
    std::vector<float> neg_ln_u;
    std::vector<float> temps;
    bool can_swap = false;    // false for k = 0 or k = n: only one possible team
};

inline SaStatus build_model(const SaProblem &p, HostModel &m) {
    const size_t n = static_cast<size_t>(p.n);
    const size_t row = row_length(n);
    m.w.assign(row, 0.0f);
    for (size_t v = 0; v < n; ++v) {
        m.w[v] = p.w[v];
        if (!std::isfinite(m.w[v])) return SA_ERR_OUT_OF_RANGE;
    }
    // Upper triangle, mirrored: lambda*P is computed in double and rounded to float once.
    m.lam_p.assign(n * row, 0.0f);
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = i + 1; j < n; ++j) {
            const float value = static_cast<float>(p.lambda * static_cast<double>(p.P[i * n + j]));
            if (!std::isfinite(value)) return SA_ERR_OUT_OF_RANGE;
            m.lam_p[i * row + j] = value;
            m.lam_p[j * row + i] = value;
        }
    }
    m.neg_ln_u.resize(kAcceptTableSize);
    for (int x = 0; x < kAcceptTableSize; ++x) {
        const double u = (static_cast<double>(x) + 0.5) / kAcceptTableSize;
        m.neg_ln_u[x] = static_cast<float>(-std::log(u));
    }
    return SA_OK;
}

/// The bytes a solve's host vectors hold.
template <class T>
size_t vector_bytes(const std::vector<T> &v) {
    return v.capacity() * sizeof(T);
}
inline size_t model_bytes(const HostModel &m) {
    return vector_bytes(m.w) + vector_bytes(m.lam_p) + vector_bytes(m.neg_ln_u) + vector_bytes(m.temps);
}

inline SaStatus build_schedule(HostModel &m, double t0, double t1, int sweeps) {
    m.temps.resize(static_cast<size_t>(sweeps));
    for (int s = 0; s < sweeps; ++s) {
        const double progress = (sweeps > 1) ? static_cast<double>(s) / static_cast<double>(sweeps - 1) : 0.0;
        const float temperature = static_cast<float>(t0 * std::pow(t1 / t0, progress));
        if (!std::isfinite(temperature)) return SA_ERR_OUT_OF_RANGE;
        m.temps[s] = temperature;
    }
    return SA_OK;
}

/// build_model(), then the schedule when there is anything to swap.
inline SaStatus build_model_and_schedule(const SaProblem &p, const SaSettings &s, HostModel &m) {
    const SaStatus status = build_model(p, m);
    if (status != SA_OK) return status;
    m.can_swap = p.k > 0 && p.k < p.n;
    return m.can_swap ? build_schedule(m, s.t0, s.t1, s.sweeps) : SA_OK;
}

/// exact_team_energy() of sa_scalar.c: from the caller's inputs, summed in double.
inline double exact_team_energy(const SaProblem &p, const int *team) {
    const size_t n = static_cast<size_t>(p.n);
    double reward = 0.0;
    double penalty = 0.0;
    for (int a = 0; a < p.k; ++a) {
        reward += static_cast<double>(p.w[team[a]]);
        for (int b = a + 1; b < p.k; ++b) {
            penalty += static_cast<double>(p.P[static_cast<size_t>(team[a]) * n + team[b]]);
        }
    }
    return -reward + p.lambda * penalty;
}

/// run_all_chains()'s end: the best chain by exact energy (the lower-numbered chain wins
/// ties) and the totals. team_of(chain, slot) reads a chain's saved best team.
template <class TeamOf>
void pick_best_chain(const SaProblem &p, const SaSettings &s, bool can_swap,
                     const std::vector<unsigned long long> &accepts, const TeamOf &team_of,
                     SaResult &result) {
    const size_t k = static_cast<size_t>(p.k);
    std::vector<int> team(k + 1), winner(k + 1);
    double overall_best = 0.0;
    long long total_accepts = 0;
    for (size_t c = 0; c < static_cast<size_t>(s.chains); ++c) {
        for (size_t x = 0; x < k; ++x) team[x] = team_of(c, x);
        const double energy = exact_team_energy(p, team.data());
        if (c == 0 || energy < overall_best) {
            overall_best = energy;
            winner = team;
        }
        total_accepts += static_cast<long long>(accepts[c]);
    }
    for (size_t x = 0; x < k; ++x) result.best[x] = winner[x];
    result.e_best = overall_best;
    result.proposals = can_swap ? static_cast<long long>(s.chains) * s.sweeps * p.n : 0;
    result.accepts = total_accepts;
}

/// The part of a public entry point both versions share: check the arguments, run
/// solve(options, stats), and turn running out of memory into a status.
template <class Solve>
SaStatus run_checked(const SaProblem *problem, const SaSettings *settings, const SaResult *result,
                     const uint8_t *trace, const SaCudaOptions *options, SaCudaStats *stats,
                     const Solve &solve) {
    const SaStatus status = check_arguments(problem, settings, result, trace);
    if (status != SA_OK) return status;
    SaCudaStats local;
    SaStatus solved;
    try {
        solved = solve(options != nullptr ? *options : SaCudaOptions{}, local);
    } catch (const std::bad_alloc &) {
        return SA_ERR_NO_MEMORY;
    }
    if (stats != nullptr) *stats = local;
    return solved;
}

}  // namespace
