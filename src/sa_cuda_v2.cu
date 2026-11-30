/**
 * @file sa_cuda_v2.cu
 * @brief CUDA simulated annealing, version 2 (platform "cuda_v2"): one warp, 32 threads,
 *        runs one chain. The algorithm of src/sa_scalar.c step for step; the shared host
 *        code and the random numbers are in src/sa_cuda_common.cuh.
 *
 * Where the 32 lanes work (the proposal's sa_v2, appendix "Classical Solver Designs"):
 *   - each chain's g (floats) and team order (16-bit drug numbers) live in the block's
 *     shared memory, 4 chains (warps) per block by default. The warps never talk to each
 *     other, so only __syncwarp is needed
 *   - the g update after an accepted swap is shared by all lanes: lane l takes the float4
 *     groups l, l + 32, ... of rows lambda*P[j] and lambda*P[i], so the warp's loads cover
 *     one contiguous 512-byte block per iteration (coalesced)
 *   - setup, the every-1000-accepts rebuild of g, saving the best team and saving the
 *     chain between launches are shared the same way
 *
 * Choosing the proposal (options.v2_speculate):
 *   - false, the proposal's description: lane 0 draws the random numbers and decides, and
 *     broadcasts the decision with __shfl_sync; the other 31 lanes wait on every
 *     rejected step
 *   - true: lane l judges proposal step + l against the current state, all 32 at once.
 *     __ballot_sync finds the first accepted lane. Every lane before it would be rejected
 *     by one-at-a-time evaluation too, since nothing changed in between, so those steps
 *     are done; that lane is committed, and the lanes after it are judged again in the
 *     next pass. The random numbers depend only on (seed, chain, step), never on the
 *     state, which is what makes this exact. It is the GPU form of the AVX2 kernel's
 *     8-wide speculative pass.
 * Either way the decisions are exactly those of sa_scalar.c.
 *
 * When one chain's g and team do not fit in a block's shared memory (n above 16,896 on an
 * RTX 5070 Ti), g stays in global memory and only the team stays in shared memory. The
 * arithmetic is the same. The annealing kernel is compiled once for each case, so the
 * usual one still knows that its g is in shared memory.
 *
 * A pass never crosses a sweep boundary, so all of it uses one temperature.
 * @see docs/modules/sa-cuda.md
 */
#include "sa_cuda_common.cuh"

namespace {

constexpr int kWarpSize = 32;
constexpr int kDefaultChainsPerBlock = 4; // as the proposal
constexpr int kSetupChainsPerBlock = 4;
constexpr int kUpdateUnroll = 8;          // float4 groups per lane per update iteration (measured)

/* ------------------------------------------------------------------------- */
/* Device code                                                                */
/* ------------------------------------------------------------------------- */

struct V2Args {
    const float *lam_p;    // n rows of `row` floats, symmetric, zero padded
    const float *w;        // row, zero padded
    const float *temps;    // one per sweep
    const float *neg_ln_u; // the L table
    // Each chain's state between launches, contiguous per chain.
    float *g;              // chains rows of `row`
    int *order;            // chains rows of n
    int *best_team;        // chains rows of k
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
    int chains_per_block;
    int chain_shared_bytes;
    bool speculate;
};

__device__ __forceinline__ const float *lam_row(const V2Args &a, int drug) {
    return a.lam_p + static_cast<size_t>(drug) * a.row;
}

/// compute_g() of sa_scalar.c, shared by the warp: lane l builds the float4 groups l,
/// l + 32, ... Each drug's sum adds -w and then the team's lambda*P values in team order,
/// as the scalar loop does (row order[m] holds column order[m], by symmetry).
template <class Order>
__device__ void compute_g_warp(const V2Args &a, float *g, const Order *order, int lane) {
    const float4 *w4 = reinterpret_cast<const float4 *>(a.w);
    float4 *g4 = reinterpret_cast<float4 *>(g);
    for (int x = lane; x < a.row / kGroup; x += kWarpSize) {
        const float4 w = w4[x];
        float4 sum = make_float4(-w.x, -w.y, -w.z, -w.w);
        for (int m = 0; m < a.k; ++m) {
            const float4 r = reinterpret_cast<const float4 *>(lam_row(a, order[m]))[x];
            sum = make_float4(sum.x + r.x, sum.y + r.y, sum.z + r.z, sum.w + r.w);
        }
        g4[x] = sum;
    }
}

/// team_energy() of sa_scalar.c, in the same summation order. Every lane computes the same
/// value (their reads coincide).
template <class Order>
__device__ float team_energy_warp(const V2Args &a, const Order *order) {
    float energy = 0.0f;
    for (int x = 0; x < a.k; ++x) {
        const int drug = order[x];
        energy -= a.w[drug];
        const float *row = lam_row(a, drug);
        for (int y = x + 1; y < a.k; ++y) energy += row[order[y]];
    }
    return energy;
}

/// g_update() of sa_scalar.c, shared by the warp: lane l updates the float4 groups l,
/// l + 32, ... (the same subtract-then-add on every drug).
__device__ __forceinline__ void update_g_warp(const V2Args &a, float *g, int drug_j, int drug_i,
                                              int lane) {
    const float4 *__restrict__ row_j = reinterpret_cast<const float4 *>(lam_row(a, drug_j));
    const float4 *__restrict__ row_i = reinterpret_cast<const float4 *>(lam_row(a, drug_i));
    float4 *__restrict__ g4 = reinterpret_cast<float4 *>(g);
    const int groups = a.row / kGroup;
    int x = lane;
    for (; x + (kUpdateUnroll - 1) * kWarpSize < groups; x += kUpdateUnroll * kWarpSize) {
        float4 d[kUpdateUnroll];
#pragma unroll
        for (int u = 0; u < kUpdateUnroll; ++u) {
            const float4 j = __ldg(row_j + x + u * kWarpSize);
            const float4 i = __ldg(row_i + x + u * kWarpSize);
            d[u] = make_float4(j.x - i.x, j.y - i.y, j.z - i.z, j.w - i.w);
        }
#pragma unroll
        for (int u = 0; u < kUpdateUnroll; ++u) {
            const float4 v = g4[x + u * kWarpSize];
            g4[x + u * kWarpSize] = make_float4(v.x + d[u].x, v.y + d[u].y, v.z + d[u].z, v.w + d[u].w);
        }
    }
    for (; x < groups; x += kWarpSize) {
        const float4 j = __ldg(row_j + x);
        const float4 i = __ldg(row_i + x);
        const float4 v = g4[x];
        g4[x] = make_float4(v.x + (j.x - i.x), v.y + (j.y - i.y), v.z + (j.z - i.z), v.w + (j.w - i.w));
    }
}

struct Proposal {
    int slot_a, slot_b, drug_i, drug_j;
    float delta;
    int accept;
};

/// propose_swap() and should_accept() of sa_scalar.c for proposal `step` of chain t,
/// against the chain's current state in shared memory.
__device__ __forceinline__ Proposal judge(const V2Args &a, const float *g, const uint16_t *order,
                                          long long step, int t, float temperature) {
    const Draw d = philox4x32_10(static_cast<uint32_t>(step), static_cast<uint32_t>(step >> 32),
                                 static_cast<uint32_t>(t), kStreamProposal,
                                 static_cast<uint32_t>(a.seed), static_cast<uint32_t>(a.seed >> 32));
    Proposal p;
    p.slot_a = random_below(d.v[0], a.k);                 // a team slot
    p.slot_b = a.k + random_below(d.v[1], a.n - a.k);     // an outsider slot
    p.drug_i = order[p.slot_a];
    p.drug_j = order[p.slot_b];
    p.delta = g[p.drug_j] - g[p.drug_i] - lam_row(a, p.drug_i)[p.drug_j];
    p.accept = p.delta <= 0.0f || p.delta < temperature * a.neg_ln_u[d.v[2] >> kAcceptTableShift];
    return p;
}

/// chain_init() of sa_scalar.c, one warp per chain, on the chain's saved state.
__global__ void sa2_init_kernel(V2Args a) {
    const int lane = threadIdx.x & (kWarpSize - 1);
    const int t = static_cast<int>((blockIdx.x * blockDim.x + threadIdx.x) / kWarpSize);
    if (t >= a.chains) return;
    int *order = a.order + static_cast<size_t>(t) * a.n;
    float *g = a.g + static_cast<size_t>(t) * a.row;

    for (int v = lane; v < a.n; v += kWarpSize) order[v] = v;
    __syncwarp();
    if (lane == 0) { // the partial Fisher-Yates is sequential
        const uint32_t key0 = static_cast<uint32_t>(a.seed);
        const uint32_t key1 = static_cast<uint32_t>(a.seed >> 32);
        for (int s = 0; s < a.k; ++s) {
            const Draw d = philox4x32_10(static_cast<uint32_t>(s), 0u, static_cast<uint32_t>(t),
                                         kStreamStart, key0, key1);
            const int u = s + random_below(d.v[0], a.n - s);
            const int tmp = order[s];
            order[s] = order[u];
            order[u] = tmp;
        }
    }
    __syncwarp();
    compute_g_warp(a, g, order, lane);
    const float energy = team_energy_warp(a, order);
    int *best = a.best_team + static_cast<size_t>(t) * a.k;
    for (int x = lane; x < a.k; x += kWarpSize) best[x] = order[x];
    if (lane == 0) {
        a.energy[t] = energy;
        a.best_energy[t] = energy;
        a.accepts[t] = 0;
        a.since_refresh[t] = 0;
    }
}

/// run_chain() of sa_scalar.c for proposals first_step .. end_step - 1 of every chain, one
/// warp per chain. kGInShared says where the chain's g lives while it runs: copied into
/// shared memory, or (when it does not fit there) in place in its row of global memory.
template <bool kGInShared>
__global__ void sa2_run_kernel(V2Args a, long long first_step, long long end_step) {
    extern __shared__ __align__(16) unsigned char smem[];
    const int lane = threadIdx.x & (kWarpSize - 1);
    const int warp = threadIdx.x / kWarpSize;
    const int t = static_cast<int>(blockIdx.x) * a.chains_per_block + warp;
    if (t >= a.chains) return; // the whole warp: every lane has the same t

    unsigned char *mine = smem + static_cast<size_t>(warp) * a.chain_shared_bytes;
    float *saved_g = a.g + static_cast<size_t>(t) * a.row;
    float *g;
    uint16_t *order;
    if constexpr (kGInShared) {
        g = reinterpret_cast<float *>(mine);
        order = reinterpret_cast<uint16_t *>(mine + static_cast<size_t>(a.row) * sizeof(float));
    } else {
        g = saved_g;
        order = reinterpret_cast<uint16_t *>(mine);
    }
    int *saved_order = a.order + static_cast<size_t>(t) * a.n;
    int *best_team = a.best_team + static_cast<size_t>(t) * a.k;

    // Load the chain into shared memory.
    if constexpr (kGInShared) {
        for (int x = lane; x < a.row / kGroup; x += kWarpSize)
            reinterpret_cast<float4 *>(g)[x] = reinterpret_cast<const float4 *>(saved_g)[x];
    }
    for (int v = lane; v < a.n; v += kWarpSize) order[v] = static_cast<uint16_t>(saved_order[v]);
    __syncwarp();

    // Each lane holds its own copy of the chain's scalars. All lanes see the same
    // decisions, so the copies stay equal.
    float energy = a.energy[t];
    float best_energy = a.best_energy[t];
    unsigned long long accepts = a.accepts[t];
    int since_refresh = a.since_refresh[t];

    int sweep = static_cast<int>(first_step / a.n);
    int q = static_cast<int>(first_step % a.n);
    float temperature = a.temps[sweep];

    for (long long step = first_step; step < end_step;) {
        if (q == a.n) {
            q = 0;
            temperature = a.temps[++sweep];
        }
        Proposal p{};
        int winner = 0; // the lane holding the accepted proposal
        if (a.speculate) {
            // Lane l judges proposal step + l. The pass stops at the end of the sweep, so
            // every lane uses the same temperature.
            long long left = end_step - step;
            if (left > a.n - q) left = a.n - q;
            const int count = left < kWarpSize ? static_cast<int>(left) : kWarpSize;
            if (lane < count) p = judge(a, g, order, step + lane, t, temperature);
            const unsigned ballot = __ballot_sync(0xffffffffu, p.accept);
            if (ballot == 0) { // all rejected: the whole pass is decided
                step += count;
                q += count;
                continue;
            }
            winner = __ffs(ballot) - 1; // the lanes before it are rejected
        } else {
            if (lane == 0) p = judge(a, g, order, step, t, temperature);
            if (!__shfl_sync(0xffffffffu, p.accept, 0)) {
                ++step;
                ++q;
                continue;
            }
        }
        const int slot_a = __shfl_sync(0xffffffffu, p.slot_a, winner);
        const int slot_b = __shfl_sync(0xffffffffu, p.slot_b, winner);
        const int drug_i = __shfl_sync(0xffffffffu, p.drug_i, winner);
        const int drug_j = __shfl_sync(0xffffffffu, p.drug_j, winner);
        const float delta = __shfl_sync(0xffffffffu, p.delta, winner);
        step += winner;
        q += winner;

        // commit_swap()
        if (lane == 0 && step < a.trace_steps) a.trace[static_cast<size_t>(t) * a.trace_steps + step] = 1;
        update_g_warp(a, g, drug_j, drug_i, lane);
        if (lane == 0) {
            order[slot_a] = static_cast<uint16_t>(drug_j);
            order[slot_b] = static_cast<uint16_t>(drug_i);
        }
        __syncwarp(); // other lanes read the new g and order next
        energy += delta;
        if (energy < best_energy) {
            best_energy = energy;
            for (int x = lane; x < a.k; x += kWarpSize) best_team[x] = order[x];
        }
        ++accepts;
        if (++since_refresh == kRefreshEveryAccepts) {
            compute_g_warp(a, g, order, lane);
            __syncwarp();
            energy = team_energy_warp(a, order);
            since_refresh = 0;
        }
        ++step;
        ++q;
    }

    // Save the chain for the next launch (a g in global memory is already there).
    __syncwarp();
    if constexpr (kGInShared) {
        for (int x = lane; x < a.row / kGroup; x += kWarpSize)
            reinterpret_cast<float4 *>(saved_g)[x] = reinterpret_cast<const float4 *>(g)[x];
    }
    for (int v = lane; v < a.n; v += kWarpSize) saved_order[v] = order[v];
    if (lane == 0) {
        a.energy[t] = energy;
        a.best_energy[t] = best_energy;
        a.accepts[t] = accepts;
        a.since_refresh[t] = since_refresh;
    }
}

/* ------------------------------------------------------------------------- */
/* Host                                                                       */
/* ------------------------------------------------------------------------- */

/// Shared memory one chain needs: its g (a padded row of floats) when that is kept there,
/// then its team order (n 16-bit drug numbers), each a multiple of 16 bytes.
size_t chain_shared_bytes(size_t n, bool g_in_shared) {
    return (g_in_shared ? row_length(n) * sizeof(float) : 0) + (n * sizeof(uint16_t) + 15) / 16 * 16;
}

/// The most dynamic shared memory a block may use on this GPU, once a kernel opts in.
size_t shared_limit() {
    int device = 0, bytes = 0;
    check(cudaGetDevice(&device), "cudaGetDevice");
    check(cudaDeviceGetAttribute(&bytes, cudaDevAttrMaxSharedMemoryPerBlockOptin, device),
          "shared memory limit");
    return static_cast<size_t>(bytes);
}

/// The largest n whose chain state fits in `limit` bytes of shared memory.
int largest_n(size_t limit, bool g_in_shared) {
    // The order holds 16-bit drug numbers, and each drug takes at least 2 bytes.
    size_t n = std::min<size_t>(limit / (g_in_shared ? 6 : 2) + 16, 65536);
    while (n > 0 && chain_shared_bytes(n, g_in_shared) > limit) --n;
    return static_cast<int>(n);
}

SaStatus solve_v2(const SaProblem &p, const SaSettings &s, SaResult &result, uint8_t *trace,
                  const SaCudaOptions &options, SaCudaStats &stats) {
    bool g_in_shared = true;
    if (p.n > 0) { // checked first, so an oversized n fails before the O(n^2) model build
        require_device();
        const size_t limit = shared_limit();
        g_in_shared = !options.v2_g_in_global &&
                      chain_shared_bytes(static_cast<size_t>(p.n), true) <= limit;
        if (!g_in_shared && p.n > largest_n(limit, false)) {
            throw std::invalid_argument(
                "cuda_v2 keeps each chain's team in shared memory: n=" + std::to_string(p.n) +
                " needs " + std::to_string(chain_shared_bytes(static_cast<size_t>(p.n), false)) +
                " bytes, but a block on this GPU has " + std::to_string(limit) + " (n <= " +
                std::to_string(largest_n(limit, false)) + "); use platform \"cuda\"");
        }
    }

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

    check(cudaFree(nullptr), "CUDA init");  // creating the context is not timed
    start_memory_stats();

    const size_t row = row_length(n);
    const size_t per_chain = chain_shared_bytes(n, g_in_shared);
    const size_t limit = shared_limit();
    const auto run_kernel = g_in_shared ? &sa2_run_kernel<true> : &sa2_run_kernel<false>;
    // Blocks may use more than the default 48 KB of shared memory only if the kernel asks.
    check(cudaFuncSetAttribute(run_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                               static_cast<int>(limit)),
          "allow large shared memory");
    // As many chains per block as asked, within the shared memory and the kernel's thread
    // limit (its registers per thread bound the block size).
    cudaFuncAttributes kernel{};
    check(cudaFuncGetAttributes(&kernel, reinterpret_cast<const void *>(run_kernel)),
          "kernel attributes");
    const int wanted = options.v2_chains_per_block > 0 ? options.v2_chains_per_block : kDefaultChainsPerBlock;
    const int per_block = static_cast<int>(std::min<size_t>(
        std::min(wanted, kernel.maxThreadsPerBlock / kWarpSize), limit / per_chain));
    const size_t shared = per_block * per_chain;

    DeviceBuffer<float> lam_p_d(n * row), w_d(row), temps_d(model.temps.size()),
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

    V2Args a{};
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
    a.chains_per_block = per_block;
    a.chain_shared_bytes = static_cast<int>(per_chain);
    a.speculate = options.v2_speculate;

    const unsigned setup_blocks = static_cast<unsigned>((chains + kSetupChainsPerBlock - 1) / kSetupChainsPerBlock);
    sa2_init_kernel<<<setup_blocks, kSetupChainsPerBlock * kWarpSize>>>(a);
    check(cudaGetLastError(), "launch setup kernel");
    check(cudaDeviceSynchronize(), "setup kernel");

    const unsigned blocks = static_cast<unsigned>((chains + per_block - 1) / per_block);
    stats.blocks = static_cast<int>(blocks);
    stats.chains_per_block = per_block;
    stats.shared_bytes_per_block = shared;
    stats.g_in_shared = g_in_shared;
    if (model.can_swap) {
        const long long total = static_cast<long long>(s.sweeps) * p.n;  // proposals per chain
        run_in_launches(total, options, stats, [&](long long first, long long end) {
            run_kernel<<<blocks, per_block * kWarpSize, shared>>>(a, first, end);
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
                    [&](size_t c, size_t x) { return best_teams[c * k + x]; }, result);
    return SA_OK;
}

}  // namespace

/* ------------------------------------------------------------------------- */
/* Public entry points                                                        */
/* ------------------------------------------------------------------------- */

SaStatus sa_cuda_v2_solve(const SaProblem *problem, const SaSettings *settings, SaResult *result,
                          uint8_t *trace, const SaCudaOptions *options, SaCudaStats *stats) {
    return run_checked(problem, settings, result, trace, options, stats,
                       [&](const SaCudaOptions &o, SaCudaStats &st) {
                           return solve_v2(*problem, *settings, *result, trace, o, st);
                       });
}

int sa_cuda_v2_max_n() {
    if (sa_cuda_device_name().empty()) return 0;
    return largest_n(shared_limit(), false);
}
