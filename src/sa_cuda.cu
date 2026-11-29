/**
 * @file sa_cuda.cu
 * @brief CUDA simulated annealing, version 1 (platform "cuda"): one GPU thread runs one
 *        chain, the algorithm of src/sa_scalar.c step for step. Read that file first.
 *
 * Why the decisions match the CPU bit for bit:
 *   - the same Philox4x32-10 counters (seed; stream, chain, step), so every step draws
 *     the same words
 *   - w, lambda*P, the L table and the temperatures are computed on the host exactly as
 *     sa_scalar.c computes them (lambda*P rounded once from double) and copied over
 *   - each float operation is the scalar one, in the same order. GPU float add, subtract
 *     and multiply are IEEE correctly rounded; CMake adds --ftz=false (keep denormals)
 *     and --fmad=false (no fused multiply-add). The latter is a safeguard: this file has
 *     no float multiply-then-add today, and a build with FMA on passes the same tests
 *   - the winning chain is picked on the host from exact double energies, lower chain
 *     number first, as run_all_chains() does
 *
 * The chains never talk to each other, so no synchronization is needed. Layout and loop
 * choices, each measured on an RTX 5070 Ti (docs/modules/sa-cuda.md):
 *   - lambda*P rows are zero padded to a multiple of 4 floats, and each chain's g is stored
 *     in groups of 4 drugs interleaved across chains: group x of chain t is the float4
 *     number x * chains + t. So the 32 threads of a warp, working on the same group, touch
 *     one contiguous block (the proposal's chain-interleaved layout, 4 drugs wide).
 *   - the g update loads 8 float4 groups (32 drugs) per iteration from each row through
 *     the read-only cache (__ldg). With one scalar load per iteration it was bound by
 *     load latency: every iteration waited for its loads before issuing the next ones.
 *   - 32 threads per block (one warp), so even a few hundred chains spread over many SMs.
 *
 * Long runs are split into launches that each take about target_launch_seconds, saving
 * every chain's state in between (Windows TDR resets a display GPU after about 2 s).
 * @see docs/modules/sa-cuda.md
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

constexpr int kThreadsPerBlock = 32; // one warp; spreads the chains over the SMs
constexpr int kAcceptTableSize = 4096;     // as sa_scalar.c
constexpr int kAcceptTableShift = 20;      // 32 - 12 bits of L-table index
constexpr int kRefreshEveryAccepts = 1000; // as sa_scalar.c
constexpr uint32_t kStreamProposal = 0;    // Philox counter word 3
constexpr uint32_t kStreamStart = 1;
constexpr long long kFirstLaunchSteps = 16; // per chain, before there is a timing
constexpr int kGroup = 4;                   // drugs per float4 group of g and lambda*P
constexpr int kUnroll = 8;                  // float4 groups per update-loop iteration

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

/// Everything a kernel needs. Per-chain arrays are interleaved: element v of chain t is at
/// [v * chains + t], except g, which is interleaved in groups of 4 drugs (g_index()).
struct KernelArgs {
    const float *lam_p;    // n rows of `row` floats, symmetric, zero padded
    const float *w;        // n
    const float *temps;    // one per sweep
    const float *neg_ln_u; // the L table
    float *g;              // row * chains, in groups of 4 drugs per chain
    int *order;            // n * chains; the first k of a chain are its team
    int *best_team;        // k * chains
    float *energy;         // one per chain, from here on
    float *best_energy;
    unsigned long long *accepts;
    int *since_refresh;
    uint8_t *trace;        // chains rows of trace_steps, or nullptr
    long long trace_steps;
    unsigned long long seed;
    int n;
    int row;               // n rounded up to a multiple of 4
    int k;
    int chains;
};

/// Where drug v of chain t's g lives: lane v % 4 of float4 number (v / 4) * chains + t.
__device__ __forceinline__ size_t g_index(const KernelArgs &a, int v, int t) {
    return (static_cast<size_t>(v >> 2) * a.chains + t) * kGroup + (v & 3);
}

/// Row `drug` of lambda*P.
__device__ __forceinline__ const float *lam_row(const KernelArgs &a, int drug) {
    return a.lam_p + static_cast<size_t>(drug) * a.row;
}

/// compute_g() of sa_scalar.c for chain t: g[v] = -w[v] + sum over the team of lambda*P.
__device__ void compute_g(const KernelArgs &a, int t) {
    const size_t stride = static_cast<size_t>(a.chains);
    const int *order = a.order + t;
    for (int v = 0; v < a.n; ++v) {
        float sum = -a.w[v];
        const float *row = lam_row(a, v);
        for (int m = 0; m < a.k; ++m) sum += row[order[m * stride]];
        a.g[g_index(a, v, t)] = sum;
    }
}

/// team_energy() of sa_scalar.c for chain t, in the same summation order.
__device__ float team_energy(const KernelArgs &a, int t) {
    const size_t stride = static_cast<size_t>(a.chains);
    const int *order = a.order + t;
    float energy = 0.0f;
    for (int x = 0; x < a.k; ++x) {
        const int drug = order[x * stride];
        energy -= a.w[drug];
        const float *row = lam_row(a, drug);
        for (int y = x + 1; y < a.k; ++y) energy += row[order[y * stride]];
    }
    return energy;
}

/// g_update() of sa_scalar.c for chain t: g[v] += row_j[v] - row_i[v] for every drug, the
/// same two float operations (subtract, then add), four drugs per float4. The padding
/// drugs get 0 - 0 added to their zeros and are never read.
__device__ __forceinline__ void update_g(const KernelArgs &a, int t, int drug_j, int drug_i) {
    const float4 *__restrict__ row_j = reinterpret_cast<const float4 *>(lam_row(a, drug_j));
    const float4 *__restrict__ row_i = reinterpret_cast<const float4 *>(lam_row(a, drug_i));
    float4 *__restrict__ g = reinterpret_cast<float4 *>(a.g) + t; // group x at g[x * stride]
    const size_t stride = static_cast<size_t>(a.chains);
    const int groups = a.row / kGroup;
    int x = 0;
    for (; x + kUnroll <= groups; x += kUnroll) {
        float4 d[kUnroll], old[kUnroll];
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            const float4 j = __ldg(row_j + x + u);
            const float4 i = __ldg(row_i + x + u);
            d[u] = make_float4(j.x - i.x, j.y - i.y, j.z - i.z, j.w - i.w);
        }
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) old[u] = g[(x + u) * stride];
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            g[(x + u) * stride] = make_float4(old[u].x + d[u].x, old[u].y + d[u].y,
                                              old[u].z + d[u].z, old[u].w + d[u].w);
        }
    }
    for (; x < groups; ++x) {
        const float4 j = __ldg(row_j + x);
        const float4 i = __ldg(row_i + x);
        const float4 v = g[x * stride];
        g[x * stride] = make_float4(v.x + (j.x - i.x), v.y + (j.y - i.y), v.z + (j.z - i.z),
                                    v.w + (j.w - i.w));
    }
}

__device__ void save_best_team(const KernelArgs &a, int t) {
    const size_t stride = static_cast<size_t>(a.chains);
    for (int x = 0; x < a.k; ++x) a.best_team[x * stride + t] = a.order[x * stride + t];
}

/// chain_init() of sa_scalar.c: a random starting team by partial Fisher-Yates, then g,
/// E and the best team.
__global__ void sa_init_kernel(KernelArgs a) {
    const int t = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (t >= a.chains) return;
    const size_t stride = static_cast<size_t>(a.chains);
    int *order = a.order + t;
    for (int v = 0; v < a.n; ++v) order[v * stride] = v;
    for (int v = a.n; v < a.row; ++v) a.g[g_index(a, v, t)] = 0.0f; // padding drugs
    const uint32_t key0 = static_cast<uint32_t>(a.seed);
    const uint32_t key1 = static_cast<uint32_t>(a.seed >> 32);
    for (int s = 0; s < a.k; ++s) {
        const Draw d = philox4x32_10(static_cast<uint32_t>(s), 0u, static_cast<uint32_t>(t),
                                     kStreamStart, key0, key1);
        const int u = s + random_below(d.v[0], a.n - s);
        const int tmp = order[s * stride];
        order[s * stride] = order[u * stride];
        order[u * stride] = tmp;
    }
    compute_g(a, t);
    const float energy = team_energy(a, t);
    a.energy[t] = energy;
    a.best_energy[t] = energy;
    save_best_team(a, t);
    a.accepts[t] = 0;
    a.since_refresh[t] = 0;
}

/// run_chain() of sa_scalar.c for the proposals first_step .. end_step - 1 of every chain.
/// Resumes from the state saved by the previous launch.
__global__ void sa_run_kernel(KernelArgs a, long long first_step, long long end_step) {
    const int t = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (t >= a.chains) return;

    const size_t stride = static_cast<size_t>(a.chains);
    int *order = a.order + t;
    const uint32_t key0 = static_cast<uint32_t>(a.seed);
    const uint32_t key1 = static_cast<uint32_t>(a.seed >> 32);
    const int outsiders = a.n - a.k;

    float energy = a.energy[t];
    float best_energy = a.best_energy[t];
    unsigned long long accepts = a.accepts[t];
    int since_refresh = a.since_refresh[t];

    // The sweep and the position in it, tracked so no 64-bit division runs per step.
    int sweep = static_cast<int>(first_step / a.n);
    int q = static_cast<int>(first_step % a.n);
    float temperature = a.temps[sweep];

    for (long long step = first_step; step < end_step; ++step, ++q) {
        if (q == a.n) {
            q = 0;
            temperature = a.temps[++sweep];
        }
        const Draw d = philox4x32_10(static_cast<uint32_t>(step), static_cast<uint32_t>(step >> 32),
                                     static_cast<uint32_t>(t), kStreamProposal, key0, key1);
        // propose_swap()
        const int slot_a = random_below(d.v[0], a.k);             // a team slot
        const int slot_b = a.k + random_below(d.v[1], outsiders); // an outsider slot
        const int drug_i = order[slot_a * stride];
        const int drug_j = order[slot_b * stride];
        const float delta = a.g[g_index(a, drug_j, t)] - a.g[g_index(a, drug_i, t)] -
                            lam_row(a, drug_i)[drug_j];
        // should_accept()
        if (!(delta <= 0.0f || delta < temperature * a.neg_ln_u[d.v[2] >> kAcceptTableShift])) continue;

        // commit_swap()
        if (step < a.trace_steps) a.trace[static_cast<size_t>(t) * a.trace_steps + step] = 1;
        update_g(a, t, drug_j, drug_i);
        order[slot_a * stride] = drug_j;
        order[slot_b * stride] = drug_i;
        energy += delta;
        if (energy < best_energy) {
            best_energy = energy;
            save_best_team(a, t);
        }
        ++accepts;
        if (++since_refresh == kRefreshEveryAccepts) {
            compute_g(a, t);
            energy = team_energy(a, t);
            since_refresh = 0;
        }
    }

    a.energy[t] = energy;
    a.best_energy[t] = best_energy;
    a.accepts[t] = accepts;
    a.since_refresh[t] = since_refresh;
}

__global__ void sa_philox_kernel(const uint32_t *counters, uint32_t key0, uint32_t key1,
                                 uint32_t *out, int count) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= count) return;
    const uint32_t *c = counters + 4 * static_cast<size_t>(i);
    const Draw d = philox4x32_10(c[0], c[1], c[2], c[3], key0, key1);
    for (int word = 0; word < 4; ++word) out[4 * static_cast<size_t>(i) + word] = d.v[word];
}

/* ------------------------------------------------------------------------- */
/* Host helpers                                                               */
/* ------------------------------------------------------------------------- */

void check(cudaError_t err, const char *what) {
    if (err == cudaSuccess) return;
    if (err == cudaErrorMemoryAllocation) throw std::bad_alloc();
    throw std::runtime_error(std::string("sa_cuda: ") + what + ": " + cudaGetErrorString(err));
}

/// A device array of `count` elements (never a zero-byte request).
template <class T>
struct DeviceBuffer {
    T *p = nullptr;
    size_t bytes = 0;
    explicit DeviceBuffer(size_t count) : bytes(count * sizeof(T)) {
        check(cudaMalloc(&p, bytes + sizeof(T)), "cudaMalloc");
    }
    ~DeviceBuffer() { cudaFree(p); }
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

double seconds_between(const Event &a, const Event &b) {
    float ms = 0.0f;
    check(cudaEventElapsedTime(&ms, a.e, b.e), "cudaEventElapsedTime");
    return ms / 1e3;
}

void require_device() {
    int count = 0;
    const cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess || count < 1) {
        throw std::runtime_error(std::string("sa_cuda: no CUDA device (") +
                                 cudaGetErrorString(err) + ")");
    }
}

/// The same checks, in the same order, as sa_scalar.c.
SaStatus check_arguments(const SaProblem *p, const SaSettings *s, const SaResult *r,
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

/// n rounded up to a multiple of kGroup.
size_t row_length(size_t n) { return (n + kGroup - 1) / kGroup * kGroup; }

/// The float inputs, built exactly as model_create() and schedule_create() in sa_scalar.c.
struct HostModel {
    std::vector<float> w;
    std::vector<float> lam_p;
    std::vector<float> neg_ln_u;
    std::vector<float> temps;
};

SaStatus build_model(const SaProblem &p, HostModel &m) {
    const size_t n = static_cast<size_t>(p.n);
    m.w.assign(n, 0.0f);
    for (size_t v = 0; v < n; ++v) {
        m.w[v] = p.w[v];
        if (!std::isfinite(m.w[v])) return SA_ERR_OUT_OF_RANGE;
    }
    // Upper triangle, mirrored: exactly symmetric with a zero diagonal. Rows are zero
    // padded to a multiple of 4 floats so the kernel can load them as float4.
    const size_t row = row_length(n);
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

SaStatus build_schedule(HostModel &m, double t0, double t1, int sweeps) {
    m.temps.resize(static_cast<size_t>(sweeps));
    for (int s = 0; s < sweeps; ++s) {
        const double progress = (sweeps > 1) ? static_cast<double>(s) / static_cast<double>(sweeps - 1) : 0.0;
        const float temperature = static_cast<float>(t0 * std::pow(t1 / t0, progress));
        if (!std::isfinite(temperature)) return SA_ERR_OUT_OF_RANGE;
        m.temps[s] = temperature;
    }
    return SA_OK;
}

/// exact_team_energy() of sa_scalar.c: from the caller's inputs, summed in double.
double exact_team_energy(const SaProblem &p, const int *team) {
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

SaStatus solve_on_gpu(const SaProblem &p, const SaSettings &s, SaResult &result, uint8_t *trace,
                      const SaCudaOptions &options, SaCudaStats &stats) {
    HostModel model;
    SaStatus status = build_model(p, model);
    if (status != SA_OK) return status;
    // With k = 0 or k = n there is only one possible team and nothing to swap.
    const bool can_swap = p.k > 0 && p.k < p.n;
    if (can_swap) {
        status = build_schedule(model, s.t0, s.t1, s.sweeps);
        if (status != SA_OK) return status;
    }

    const size_t chains = static_cast<size_t>(s.chains);
    const size_t n = static_cast<size_t>(p.n);
    const size_t k = static_cast<size_t>(p.k);
    const size_t trace_bytes = trace != nullptr ? chains * static_cast<size_t>(s.trace_steps) : 0;
    if (trace_bytes) std::memset(trace, 0, trace_bytes);

    if (p.n == 0) {  // one team, the empty one; nothing to send to the GPU
        result.e_best = exact_team_energy(p, nullptr);
        result.proposals = 0;
        result.accepts = 0;
        return SA_OK;
    }

    require_device();
    check(cudaFree(nullptr), "CUDA init");  // creating the context is not timed

    const size_t row = row_length(n);
    DeviceBuffer<float> lam_p_d(n * row), w_d(n), temps_d(model.temps.size()),
        neg_ln_u_d(kAcceptTableSize), g_d(row * chains), energy_d(chains), best_energy_d(chains);
    DeviceBuffer<int> order_d(n * chains), best_team_d(k * chains), since_d(chains);
    DeviceBuffer<unsigned long long> accepts_d(chains);
    DeviceBuffer<uint8_t> trace_d(trace_bytes);
    Event e0, e1, e2, e3;

    e0.record();
    lam_p_d.upload(model.lam_p.data());
    w_d.upload(model.w.data());
    temps_d.upload(model.temps.data());
    neg_ln_u_d.upload(model.neg_ln_u.data());
    if (trace_bytes) check(cudaMemset(trace_d.p, 0, trace_bytes), "clear trace");
    e1.record();

    KernelArgs a{};
    a.lam_p = lam_p_d.p;
    a.w = w_d.p;
    a.temps = temps_d.p;
    a.neg_ln_u = neg_ln_u_d.p;
    a.g = g_d.p;
    a.order = order_d.p;
    a.best_team = best_team_d.p;
    a.energy = energy_d.p;
    a.best_energy = best_energy_d.p;
    a.accepts = accepts_d.p;
    a.since_refresh = since_d.p;
    a.trace = trace_bytes ? trace_d.p : nullptr;
    a.trace_steps = trace_bytes ? s.trace_steps : 0;
    a.seed = s.seed;
    a.n = p.n;
    a.row = static_cast<int>(row);
    a.k = p.k;
    a.chains = s.chains;

    const unsigned blocks = static_cast<unsigned>((chains + kThreadsPerBlock - 1) / kThreadsPerBlock);
    stats.blocks = static_cast<int>(blocks);
    sa_init_kernel<<<blocks, kThreadsPerBlock>>>(a);
    check(cudaGetLastError(), "launch setup kernel");
    check(cudaDeviceSynchronize(), "setup kernel");

    if (can_swap) {
        const long long total = static_cast<long long>(s.sweeps) * p.n;  // proposals per chain
        const long long cap = options.max_steps_per_launch > 0 ? options.max_steps_per_launch : total;
        const double target = options.target_launch_seconds > 0 ? options.target_launch_seconds : 0.1;
        long long chunk = std::min(kFirstLaunchSteps, cap);
        for (long long step = 0; step < total;) {
            const long long end = std::min(total, step + chunk);
            const auto started = std::chrono::steady_clock::now();
            sa_run_kernel<<<blocks, kThreadsPerBlock>>>(a, step, end);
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
    e2.record();

    std::vector<int> best_teams(k * chains);
    std::vector<unsigned long long> accepts(chains);
    best_team_d.download(best_teams.data());
    accepts_d.download(accepts.data());
    if (trace_bytes) trace_d.download(trace);
    e3.record();
    check(cudaEventSynchronize(e3.e), "cudaEventSynchronize");
    stats.t_h2d = seconds_between(e0, e1);
    stats.t_kernel = seconds_between(e1, e2);
    stats.t_d2h = seconds_between(e2, e3);

    // The best chain by exact energy; the lower-numbered chain wins ties.
    std::vector<int> team(k + 1), winner(k + 1);
    double overall_best = 0.0;
    long long total_accepts = 0;
    for (size_t c = 0; c < chains; ++c) {
        for (size_t x = 0; x < k; ++x) team[x] = best_teams[x * chains + c];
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
    return SA_OK;
}

}  // namespace

/* ------------------------------------------------------------------------- */
/* Public entry points                                                        */
/* ------------------------------------------------------------------------- */

SaStatus sa_cuda_solve(const SaProblem *problem, const SaSettings *settings, SaResult *result,
                       uint8_t *trace, const SaCudaOptions *options, SaCudaStats *stats) {
    const SaStatus status = check_arguments(problem, settings, result, trace);
    if (status != SA_OK) return status;
    SaCudaStats local;
    SaStatus solved;
    try {
        solved = solve_on_gpu(*problem, *settings, *result, trace,
                              options != nullptr ? *options : SaCudaOptions{}, local);
    } catch (const std::bad_alloc &) {
        return SA_ERR_NO_MEMORY;
    }
    if (stats != nullptr) *stats = local;
    return solved;
}

std::string sa_cuda_device_name() {
    int count = 0, device = 0;
    cudaDeviceProp props{};
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < 1) return "";
    if (cudaGetDevice(&device) != cudaSuccess) return "";
    if (cudaGetDeviceProperties(&props, device) != cudaSuccess) return "";
    return props.name;
}

void sa_cuda_philox(const uint32_t *counters, const uint32_t key[2], uint32_t *out, int count) {
    if (count <= 0) return;
    require_device();
    const size_t words = 4 * static_cast<size_t>(count);
    DeviceBuffer<uint32_t> in_d(words), out_d(words);
    in_d.upload(counters);
    sa_philox_kernel<<<(count + kThreadsPerBlock - 1) / kThreadsPerBlock, kThreadsPerBlock>>>(
        in_d.p, key[0], key[1], out_d.p, count);
    check(cudaGetLastError(), "launch philox kernel");
    check(cudaDeviceSynchronize(), "philox kernel");
    out_d.download(out);
}
