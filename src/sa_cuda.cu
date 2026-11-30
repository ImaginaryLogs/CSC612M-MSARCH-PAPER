/**
 * @file sa_cuda.cu
 * @brief Simulated annealing on the GPU: v1 (one thread per chain, platform "cuda") and
 *        v2 (one warp per chain, platform "cuda_warp"). See include/sa_cuda.h.
 *
 * Every step mirrors src/sa_scalar.c operation for operation, so the decisions match the
 * scalar backend bit for bit (test T7): the same Philox4x32-10 stream keyed by
 * (seed, stream, chain, step), the same multiply-shift random_below(), the same float
 * expressions (g_j - g_i - lamP_ij, T * L[r >> 20], g + (row_j - row_i)), the same
 * temperature and accept tables (built on the host with the same libm calls), and the
 * same rebuild of g and E every 1,000 accepted swaps. --fmad=false in CMakeLists.txt keeps
 * nvcc from fusing T * L into an FMA, which would round differently.
 * @see docs/modules/cuda-sa.md
 */
#include "sa_cuda.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace {

using u32 = uint32_t;
using u64 = unsigned long long;

constexpr int kAcceptTableSize = 4096;
constexpr int kAcceptShift = 20;
constexpr int kRefreshEveryAccepts = 1000;
constexpr u32 kStreamProposal = 0;
constexpr u32 kStreamStart = 1;

constexpr int kV1Threads = 128;       // chains per block in v1
constexpr int kWarp = 32;
constexpr int kV2ChainsPerBlock = 4;  // warps (= chains) per block in v2
constexpr unsigned kFullMask = 0xffffffffu;

thread_local SaCudaTiming g_last_timing{};
thread_local std::string g_last_error;

// --------------------------------------------------------------------------------------
// Device helpers, the same as sa_scalar.c's
// --------------------------------------------------------------------------------------

__device__ __forceinline__ void philox(u32 c0, u32 c1, u32 c2, u32 c3, u32 k0, u32 k1, u32 out[4]) {
#pragma unroll
    for (int round = 0; round < 10; ++round) {
        if (round > 0) {
            k0 += 0x9E3779B9u;
            k1 += 0xBB67AE85u;
        }
        const u64 product0 = static_cast<u64>(0xD2511F53u) * c0;
        const u64 product1 = static_cast<u64>(0xCD9E8D57u) * c2;
        const u32 next0 = static_cast<u32>(product1 >> 32) ^ c1 ^ k0;
        const u32 next1 = static_cast<u32>(product1);
        const u32 next2 = static_cast<u32>(product0 >> 32) ^ c3 ^ k1;
        const u32 next3 = static_cast<u32>(product0);
        c0 = next0;
        c1 = next1;
        c2 = next2;
        c3 = next3;
    }
    out[0] = c0;
    out[1] = c1;
    out[2] = c2;
    out[3] = c3;
}

__device__ __forceinline__ void draw_random(u64 seed, u32 stream, u32 chain, u64 index, u32 out[4]) {
    philox(static_cast<u32>(index), static_cast<u32>(index >> 32), chain, stream,
           static_cast<u32>(seed), static_cast<u32>(seed >> 32), out);
}

__device__ __forceinline__ int random_below(u32 r, int bound) {
    return static_cast<int>((static_cast<u64>(r) * static_cast<u64>(bound)) >> 32);
}

/// Inputs shared by every chain.
struct Model {
    int n;
    int k;
    int chains;
    int sweeps;
    int can_swap;  // 0 when k == 0 or k == n: nothing to propose
    u64 seed;
    const float* __restrict__ w;
    const float* __restrict__ lam_p;     // n*n, symmetric, row j doubles as column j
    const float* __restrict__ temps;     // one per sweep
    const float* __restrict__ neg_ln_u;  // the L table
    int trace_steps;
    unsigned char* trace;                // chains * trace_steps, or nullptr
    long long* proposals;                // one per chain
    long long* accepts;                  // one per chain
};

// --------------------------------------------------------------------------------------
// v1: one thread per chain. State is chain-interleaved: element v of chain t is at
// [v * chains + t], so a warp's 32 chains read 32 consecutive words for the same v.
// --------------------------------------------------------------------------------------

__global__ void sa_v1_kernel(Model m, float* __restrict__ g_all, int* __restrict__ order_all,
                             int* __restrict__ best_all) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= m.chains) return;
    const int n = m.n;
    const int k = m.k;
    const size_t R = static_cast<size_t>(m.chains);
#define G(v) g_all[static_cast<size_t>(v) * R + t]
#define ORDER(v) order_all[static_cast<size_t>(v) * R + t]
#define BEST(a) best_all[static_cast<size_t>(a) * R + t]

    // chain_init: a random team in the first k slots of order.
    for (int v = 0; v < n; ++v) ORDER(v) = v;
    for (int s = 0; s < k; ++s) {
        u32 d[4];
        draw_random(m.seed, kStreamStart, static_cast<u32>(t), static_cast<u64>(s), d);
        const int u = s + random_below(d[0], n - s);
        const int tmp = ORDER(s);
        ORDER(s) = ORDER(u);
        ORDER(u) = tmp;
    }

    auto compute_g = [&]() {
        for (int v = 0; v < n; ++v) {
            float sum = -__ldg(&m.w[v]);
            for (int s = 0; s < k; ++s) sum += __ldg(&m.lam_p[static_cast<size_t>(v) * n + ORDER(s)]);
            G(v) = sum;
        }
    };
    auto team_energy = [&]() {
        float e = 0.0f;
        for (int a = 0; a < k; ++a) {
            const int ia = ORDER(a);
            e -= __ldg(&m.w[ia]);
            for (int b = a + 1; b < k; ++b) e += __ldg(&m.lam_p[static_cast<size_t>(ia) * n + ORDER(b)]);
        }
        return e;
    };

    compute_g();
    float energy = team_energy();
    float best_energy = energy;
    for (int a = 0; a < k; ++a) BEST(a) = ORDER(a);

    long long proposals = 0;
    long long accepts = 0;
    if (m.can_swap) {
        u64 step = 0;
        int since_refresh = 0;
        for (int sweep = 0; sweep < m.sweeps; ++sweep) {
            const float temperature = __ldg(&m.temps[sweep]);
            for (int q = 0; q < n; ++q, ++step) {
                u32 d[4];
                draw_random(m.seed, kStreamProposal, static_cast<u32>(t), step, d);
                const int a = random_below(d[0], k);
                const int b = k + random_below(d[1], n - k);
                const int i = ORDER(a);
                const int j = ORDER(b);
                const float delta = G(j) - G(i) - __ldg(&m.lam_p[static_cast<size_t>(i) * n + j]);
                const bool accepted =
                    delta <= 0.0f || delta < temperature * __ldg(&m.neg_ln_u[d[2] >> kAcceptShift]);
                ++proposals;
                if (m.trace != nullptr && step < static_cast<u64>(m.trace_steps))
                    m.trace[static_cast<size_t>(t) * m.trace_steps + step] = accepted ? 1 : 0;
                if (accepted) {
                    // g += lambda*P[j] - lambda*P[i]: the O(n) update, one thread, strided by R.
                    const float* row_j = m.lam_p + static_cast<size_t>(j) * n;
                    const float* row_i = m.lam_p + static_cast<size_t>(i) * n;
                    for (int v = 0; v < n; ++v) G(v) += __ldg(&row_j[v]) - __ldg(&row_i[v]);
                    ORDER(a) = j;
                    ORDER(b) = i;
                    energy += delta;
                    if (energy < best_energy) {
                        best_energy = energy;
                        for (int s = 0; s < k; ++s) BEST(s) = ORDER(s);
                    }
                    ++accepts;
                    if (++since_refresh == kRefreshEveryAccepts) {
                        compute_g();
                        energy = team_energy();
                        since_refresh = 0;
                    }
                }
            }
        }
    }
    m.proposals[t] = proposals;
    m.accepts[t] = accepts;
#undef G
#undef ORDER
#undef BEST
}

// --------------------------------------------------------------------------------------
// v2: one warp per chain. All 32 lanes compute the same proposal and decision (uniform
// control flow), then share the O(n) g update and the O(n k) rebuild.
// --------------------------------------------------------------------------------------

__global__ void sa_v2_kernel(Model m, float* __restrict__ g_global, int* __restrict__ order_all,
                             int* __restrict__ best_all, int g_in_shared) {
    extern __shared__ float g_shared[];
    const int warp = threadIdx.x / kWarp;
    const int lane = threadIdx.x % kWarp;
    const int chain = blockIdx.x * kV2ChainsPerBlock + warp;
    if (chain >= m.chains) return;  // whole warp leaves together
    const int n = m.n;
    const int k = m.k;
    float* g = g_in_shared ? g_shared + static_cast<size_t>(warp) * n
                           : g_global + static_cast<size_t>(chain) * n;
    int* order = order_all + static_cast<size_t>(chain) * n;
    int* best = best_all + static_cast<size_t>(chain) * (k > 0 ? k : 1);

    // chain_init: identity, then lane 0 draws the k start swaps.
    for (int v = lane; v < n; v += kWarp) order[v] = v;
    __syncwarp();
    if (lane == 0) {
        for (int s = 0; s < k; ++s) {
            u32 d[4];
            draw_random(m.seed, kStreamStart, static_cast<u32>(chain), static_cast<u64>(s), d);
            const int u = s + random_below(d[0], n - s);
            const int tmp = order[s];
            order[s] = order[u];
            order[u] = tmp;
        }
    }
    __syncwarp();

    // Each lane rebuilds its own entries of g with the scalar loop order, so every entry
    // is bit-identical to sa_scalar.c's compute_g().
    auto compute_g = [&]() {
        for (int v = lane; v < n; v += kWarp) {
            float sum = -__ldg(&m.w[v]);
            for (int s = 0; s < k; ++s) sum += __ldg(&m.lam_p[static_cast<size_t>(v) * n + order[s]]);
            g[v] = sum;
        }
        __syncwarp();
    };
    // Every lane computes the (k^2) team energy itself: same value in every lane.
    auto team_energy = [&]() {
        float e = 0.0f;
        for (int a = 0; a < k; ++a) {
            const int ia = order[a];
            e -= __ldg(&m.w[ia]);
            for (int b = a + 1; b < k; ++b) e += __ldg(&m.lam_p[static_cast<size_t>(ia) * n + order[b]]);
        }
        return e;
    };

    compute_g();
    float energy = team_energy();
    float best_energy = energy;
    for (int a = lane; a < k; a += kWarp) best[a] = order[a];

    long long proposals = 0;
    long long accepts = 0;
    if (m.can_swap) {
        u64 step = 0;
        int since_refresh = 0;
        for (int sweep = 0; sweep < m.sweeps; ++sweep) {
            const float temperature = __ldg(&m.temps[sweep]);
            for (int q = 0; q < n; ++q, ++step) {
                u32 d[4];
                draw_random(m.seed, kStreamProposal, static_cast<u32>(chain), step, d);
                const int a = random_below(d[0], k);
                const int b = k + random_below(d[1], n - k);
                const int i = order[a];
                const int j = order[b];
                const float delta = g[j] - g[i] - __ldg(&m.lam_p[static_cast<size_t>(i) * n + j]);
                const bool accepted =
                    delta <= 0.0f || delta < temperature * __ldg(&m.neg_ln_u[d[2] >> kAcceptShift]);
                ++proposals;
                if (lane == 0 && m.trace != nullptr && step < static_cast<u64>(m.trace_steps))
                    m.trace[static_cast<size_t>(chain) * m.trace_steps + step] = accepted ? 1 : 0;
                if (accepted) {  // uniform across the warp
                    __syncwarp();  // every lane has read g[i], g[j], order[a], order[b]
                    const float* row_j = m.lam_p + static_cast<size_t>(j) * n;
                    const float* row_i = m.lam_p + static_cast<size_t>(i) * n;
                    for (int v = lane; v < n; v += kWarp) g[v] += __ldg(&row_j[v]) - __ldg(&row_i[v]);
                    if (lane == 0) {
                        order[a] = j;
                        order[b] = i;
                    }
                    __syncwarp();  // g and order are final before anyone reads them again
                    energy += delta;
                    if (energy < best_energy) {
                        best_energy = energy;
                        for (int s = lane; s < k; s += kWarp) best[s] = order[s];
                    }
                    ++accepts;
                    if (++since_refresh == kRefreshEveryAccepts) {
                        compute_g();
                        energy = team_energy();
                        since_refresh = 0;
                    }
                }
            }
        }
    }
    __syncwarp(kFullMask);
    if (lane == 0) {
        m.proposals[chain] = proposals;
        m.accepts[chain] = accepts;
    }
}

// --------------------------------------------------------------------------------------
// Host side
// --------------------------------------------------------------------------------------

/// Thrown inside sa_cuda_solve() on any CUDA failure; turned into SA_ERR_DEVICE.
struct CudaFailure {
    std::string what;
};

void check(cudaError_t err, const char* what) {
    if (err != cudaSuccess) throw CudaFailure{std::string(what) + ": " + cudaGetErrorString(err)};
}

/// cudaMalloc'd buffer freed on scope exit.
template <typename T>
struct DeviceBuffer {
    T* ptr = nullptr;
    explicit DeviceBuffer(size_t count) {
        check(cudaMalloc(reinterpret_cast<void**>(&ptr), (count > 0 ? count : 1) * sizeof(T)), "cudaMalloc");
    }
    ~DeviceBuffer() { cudaFree(ptr); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};

/// cudaEvent_t pair freed on scope exit.
struct Events {
    cudaEvent_t e[4]{};
    Events() {
        for (auto& ev : e) check(cudaEventCreate(&ev), "cudaEventCreate");
    }
    ~Events() {
        for (auto& ev : e)
            if (ev) cudaEventDestroy(ev);
    }
    double seconds(int a, int b) const {
        float ms = 0.0f;
        check(cudaEventElapsedTime(&ms, e[a], e[b]), "cudaEventElapsedTime");
        return ms / 1000.0;
    }
};

/// sa_scalar.c's check_arguments(), unchanged.
SaStatus check_arguments(const SaProblem* p, const SaSettings* s, const SaResult* r, const uint8_t* trace) {
    if (p == nullptr || s == nullptr || r == nullptr) return SA_ERR_BAD_ARGUMENT;
    if (p->n < 0 || p->k < 0 || p->k > p->n || !std::isfinite(p->lambda)) return SA_ERR_BAD_ARGUMENT;
    if (p->n > 0 && (p->w == nullptr || p->P == nullptr)) return SA_ERR_BAD_ARGUMENT;
    if (p->k > 0 && r->best == nullptr) return SA_ERR_BAD_ARGUMENT;
    if (s->chains < 1 || s->sweeps < 1 || s->trace_steps < 0) return SA_ERR_BAD_ARGUMENT;
    if (s->trace_steps > 0 && trace == nullptr) return SA_ERR_BAD_ARGUMENT;
    if (!(s->t1 > 0.0 && s->t0 >= s->t1 && std::isfinite(s->t0))) return SA_ERR_BAD_ARGUMENT;
    return SA_OK;
}

/// sa_scalar.c's exact_team_energy(): original inputs, summed in double.
double exact_team_energy(const SaProblem* p, const int* team) {
    const size_t n = static_cast<size_t>(p->n);
    double reward = 0.0;
    double penalty = 0.0;
    for (int a = 0; a < p->k; ++a) {
        reward += static_cast<double>(p->w[team[a]]);
        for (int b = a + 1; b < p->k; ++b) penalty += static_cast<double>(p->P[team[a] * n + team[b]]);
    }
    return -reward + p->lambda * penalty;
}

SaStatus solve(const SaProblem* p, const SaSettings* s, SaResult* r, uint8_t* trace, SaCudaVersion version) {
    g_last_error.clear();
    g_last_timing = SaCudaTiming{};
    SaStatus status = check_arguments(p, s, r, trace);
    if (status != SA_OK) return status;
    if (version != SA_CUDA_THREAD_PER_CHAIN && version != SA_CUDA_WARP_PER_CHAIN) return SA_ERR_BAD_ARGUMENT;

    const int n = p->n;
    const int k = p->k;
    const int R = s->chains;
    const bool can_swap = k > 0 && k < n;

    // Model, built exactly as sa_scalar.c's model_create() and schedule_create().
    std::vector<float> w(static_cast<size_t>(n));
    std::vector<float> lam_p(static_cast<size_t>(n) * n);
    for (int v = 0; v < n; ++v) {
        w[v] = p->w[v];
        if (!std::isfinite(w[v])) return SA_ERR_OUT_OF_RANGE;
    }
    for (size_t i = 0; i < static_cast<size_t>(n); ++i) {
        lam_p[i * n + i] = 0.0f;
        for (size_t j = i + 1; j < static_cast<size_t>(n); ++j) {
            const float value = static_cast<float>(p->lambda * static_cast<double>(p->P[i * n + j]));
            if (!std::isfinite(value)) return SA_ERR_OUT_OF_RANGE;
            lam_p[i * n + j] = value;
            lam_p[j * n + i] = value;
        }
    }
    std::vector<float> neg_ln_u(kAcceptTableSize);
    for (int m = 0; m < kAcceptTableSize; ++m)
        neg_ln_u[m] = static_cast<float>(-std::log((static_cast<double>(m) + 0.5) / kAcceptTableSize));
    std::vector<float> temps(static_cast<size_t>(s->sweeps), 0.0f);
    if (can_swap) {
        for (int sw = 0; sw < s->sweeps; ++sw) {
            const double progress = (s->sweeps > 1) ? static_cast<double>(sw) / (s->sweeps - 1) : 0.0;
            const float temperature = static_cast<float>(s->t0 * std::pow(s->t1 / s->t0, progress));
            if (!std::isfinite(temperature)) return SA_ERR_OUT_OF_RANGE;
            temps[sw] = temperature;
        }
    }

    try {
        int device = 0;
        check(cudaGetDevice(&device), "cudaGetDevice");
        cudaDeviceProp prop{};
        check(cudaGetDeviceProperties(&prop, device), "cudaGetDeviceProperties");
        std::strncpy(g_last_timing.device, prop.name, sizeof g_last_timing.device - 1);

        const size_t nn = static_cast<size_t>(n);
        const size_t kk = static_cast<size_t>(k > 0 ? k : 1);
        DeviceBuffer<float> d_w(nn), d_lam_p(nn * nn), d_temps(temps.size()), d_table(kAcceptTableSize);
        DeviceBuffer<int> d_order(nn * R), d_best(kk * R);
        DeviceBuffer<long long> d_props(R), d_accs(R);
        const size_t trace_bytes = static_cast<size_t>(R) * s->trace_steps;
        DeviceBuffer<unsigned char> d_trace(trace_bytes);

        // v2 keeps g in shared memory when 4 chains' g fit (opting in above 48 KB).
        int g_in_shared = 0;
        size_t shared_bytes = 0;
        if (version == SA_CUDA_WARP_PER_CHAIN) {
            const size_t want = sizeof(float) * nn * kV2ChainsPerBlock;
            if (want <= static_cast<size_t>(prop.sharedMemPerBlockOptin)) {
                g_in_shared = 1;
                shared_bytes = want;
                check(cudaFuncSetAttribute(sa_v2_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                           static_cast<int>(want)),
                      "cudaFuncSetAttribute");
            }
        }
        // g in global memory: v1 always, v2 when it does not fit in shared memory.
        DeviceBuffer<float> d_g(g_in_shared ? 1 : nn * R);

        Events ev;
        check(cudaEventRecord(ev.e[0]), "cudaEventRecord");
        check(cudaMemcpy(d_w.ptr, w.data(), nn * sizeof(float), cudaMemcpyHostToDevice), "copy w");
        check(cudaMemcpy(d_lam_p.ptr, lam_p.data(), nn * nn * sizeof(float), cudaMemcpyHostToDevice), "copy lamP");
        check(cudaMemcpy(d_temps.ptr, temps.data(), temps.size() * sizeof(float), cudaMemcpyHostToDevice),
              "copy temps");
        check(cudaMemcpy(d_table.ptr, neg_ln_u.data(), kAcceptTableSize * sizeof(float), cudaMemcpyHostToDevice),
              "copy L table");
        if (trace_bytes > 0) check(cudaMemset(d_trace.ptr, 0, trace_bytes), "clear trace");
        check(cudaEventRecord(ev.e[1]), "cudaEventRecord");

        Model m{};
        m.n = n;
        m.k = k;
        m.chains = R;
        m.sweeps = s->sweeps;
        m.can_swap = can_swap ? 1 : 0;
        m.seed = s->seed;
        m.w = d_w.ptr;
        m.lam_p = d_lam_p.ptr;
        m.temps = d_temps.ptr;
        m.neg_ln_u = d_table.ptr;
        m.trace_steps = s->trace_steps;
        m.trace = trace_bytes > 0 ? d_trace.ptr : nullptr;
        m.proposals = d_props.ptr;
        m.accepts = d_accs.ptr;

        if (version == SA_CUDA_THREAD_PER_CHAIN) {
            const int blocks = (R + kV1Threads - 1) / kV1Threads;
            g_last_timing.blocks = blocks;
            g_last_timing.threads = kV1Threads;
            sa_v1_kernel<<<blocks, kV1Threads>>>(m, d_g.ptr, d_order.ptr, d_best.ptr);
        } else {
            const int blocks = (R + kV2ChainsPerBlock - 1) / kV2ChainsPerBlock;
            g_last_timing.blocks = blocks;
            g_last_timing.threads = kV2ChainsPerBlock * kWarp;
            g_last_timing.shared_bytes = static_cast<int>(shared_bytes);
            g_last_timing.g_in_shared = g_in_shared;
            sa_v2_kernel<<<blocks, kV2ChainsPerBlock * kWarp, shared_bytes>>>(m, d_g.ptr, d_order.ptr, d_best.ptr,
                                                                              g_in_shared);
        }
        check(cudaGetLastError(), "kernel launch");
        check(cudaEventRecord(ev.e[2]), "cudaEventRecord");

        std::vector<int> best_all(kk * R);
        std::vector<long long> props(R), accs(R);
        check(cudaMemcpy(best_all.data(), d_best.ptr, best_all.size() * sizeof(int), cudaMemcpyDeviceToHost),
              "copy best");
        check(cudaMemcpy(props.data(), d_props.ptr, R * sizeof(long long), cudaMemcpyDeviceToHost), "copy props");
        check(cudaMemcpy(accs.data(), d_accs.ptr, R * sizeof(long long), cudaMemcpyDeviceToHost), "copy accs");
        if (trace_bytes > 0)
            check(cudaMemcpy(trace, d_trace.ptr, trace_bytes, cudaMemcpyDeviceToHost), "copy trace");
        check(cudaEventRecord(ev.e[3]), "cudaEventRecord");
        check(cudaEventSynchronize(ev.e[3]), "cudaEventSynchronize");
        g_last_timing.t_h2d = ev.seconds(0, 1);
        g_last_timing.t_kernel = ev.seconds(1, 2);
        g_last_timing.t_d2h = ev.seconds(2, 3);

        // Pick the winner on the host, as sa_scalar.c's run_all_chains() does: exact double
        // energy of each chain's best team, lowest chain id on ties.
        std::vector<int> team(kk);
        double overall_best = 0.0;
        long long total_props = 0;
        long long total_accs = 0;
        for (int c = 0; c < R; ++c) {
            for (int a = 0; a < k; ++a) {
                // v1 stores best[a * R + c]; v2 stores best[c * k + a].
                team[a] = version == SA_CUDA_THREAD_PER_CHAIN ? best_all[static_cast<size_t>(a) * R + c]
                                                               : best_all[static_cast<size_t>(c) * kk + a];
            }
            const double e = exact_team_energy(p, team.data());
            if (c == 0 || e < overall_best) {
                overall_best = e;
                if (k > 0) std::memcpy(r->best, team.data(), static_cast<size_t>(k) * sizeof(int));
            }
            total_props += props[c];
            total_accs += accs[c];
        }
        r->e_best = overall_best;
        r->proposals = total_props;
        r->accepts = total_accs;
        return SA_OK;
    } catch (const CudaFailure& f) {
        g_last_error = f.what;
        cudaGetLastError();  // clear a sticky launch error so the next call can run
        return SA_ERR_DEVICE;
    }
}

}  // namespace

extern "C" {

SaStatus sa_cuda_solve(const SaProblem* problem, const SaSettings* settings, SaResult* result, uint8_t* trace,
                       SaCudaVersion version) {
    return solve(problem, settings, result, trace, version);
}

SaStatus sa_cuda_solve_v1(const SaProblem* problem, const SaSettings* settings, SaResult* result,
                          uint8_t* trace) {
    return solve(problem, settings, result, trace, SA_CUDA_THREAD_PER_CHAIN);
}

SaStatus sa_cuda_solve_v2(const SaProblem* problem, const SaSettings* settings, SaResult* result,
                          uint8_t* trace) {
    return solve(problem, settings, result, trace, SA_CUDA_WARP_PER_CHAIN);
}

void sa_cuda_last_timing(SaCudaTiming* out) {
    if (out != nullptr) *out = g_last_timing;
}

const char* sa_cuda_last_error(void) { return g_last_error.c_str(); }

}  // extern "C"
