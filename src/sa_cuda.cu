/**
 * @file sa_cuda.cu
 * @brief CUDA simulated annealing, version 1 (platform "cuda"): one GPU thread runs one
 *        chain, the algorithm of src/sa_scalar.c step for step. Read that file first.
 *        Version 2, a warp per chain, is src/sa_cuda_v2.cu; both share
 *        src/sa_cuda_common.cuh.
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
#include "sa_cuda_common.cuh"

namespace {

constexpr int kThreadsPerBlock = 32; // one warp; spreads the chains over the SMs
constexpr int kUnroll = 8;           // float4 groups per update-loop iteration

/* ------------------------------------------------------------------------- */
/* Device code                                                                */
/* ------------------------------------------------------------------------- */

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

/// compute_g() of sa_scalar.c for chain t: g[v] = -w[v] + sum over the team of lambda*P,
/// adding in team order. The scalar code reads row v at column order[m]; this reads row
/// order[m] at column v, the same value because lambda*P is exactly symmetric. A thread
/// then walks k rows front to back instead of jumping a row for every drug. That matters
/// in the rebuild every 1000 accepts, which a chain usually does while the rest of its
/// warp waits.
__device__ void compute_g(const KernelArgs &a, int t) {
    const size_t stride = static_cast<size_t>(a.chains);
    const int *order = a.order + t;
    for (int v = 0; v < a.n; ++v) {
        float sum = -a.w[v];
        for (int m = 0; m < a.k; ++m) sum += lam_row(a, order[m * stride])[v];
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
/* Host                                                                       */
/* ------------------------------------------------------------------------- */

SaStatus solve_v1(const SaProblem &p, const SaSettings &s, SaResult &result, uint8_t *trace,
                  const SaCudaOptions &options, SaCudaStats &stats) {
    HostModel model;
    const SaStatus status = build_model_and_schedule(p, s, model);
    if (status != SA_OK) return status;

    const size_t chains = static_cast<size_t>(s.chains);
    const size_t n = static_cast<size_t>(p.n);
    const size_t k = static_cast<size_t>(p.k);
    const size_t trace_bytes = trace != nullptr ? chains * static_cast<size_t>(s.trace_steps) : 0;
    if (trace_bytes) std::memset(trace, 0, trace_bytes);

    if (p.n == 0) {  // one team, the empty one; nothing to send to the GPU
        pick_best_chain(p, s, false, std::vector<unsigned long long>(chains, 0),
                        [](size_t, size_t) { return 0; }, result);
        return SA_OK;
    }

    require_device();
    check(cudaFree(nullptr), "CUDA init");  // creating the context is not timed
    start_memory_stats();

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

    if (model.can_swap) {
        const long long total = static_cast<long long>(s.sweeps) * p.n;  // proposals per chain
        run_in_launches(total, options, stats, [&](long long first, long long end) {
            sa_run_kernel<<<blocks, kThreadsPerBlock>>>(a, first, end);
        });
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
    finish_memory_stats(stats);
    stats.host_bytes = model_bytes(model) + vector_bytes(best_teams) + vector_bytes(accepts) + trace_bytes;

    pick_best_chain(p, s, model.can_swap, accepts,
                    [&](size_t c, size_t x) { return best_teams[x * chains + c]; }, result);
    return SA_OK;
}

}  // namespace

/* ------------------------------------------------------------------------- */
/* Public entry points                                                        */
/* ------------------------------------------------------------------------- */

SaStatus sa_cuda_solve(const SaProblem *problem, const SaSettings *settings, SaResult *result,
                       uint8_t *trace, const SaCudaOptions *options, SaCudaStats *stats) {
    return run_checked(problem, settings, result, trace, options, stats,
                       [&](const SaCudaOptions &o, SaCudaStats &st) {
                           return solve_v1(*problem, *settings, *result, trace, o, st);
                       });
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
