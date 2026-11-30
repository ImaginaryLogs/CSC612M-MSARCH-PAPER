/**
 * @file exact_cuda.cu
 * @brief The exact_cuda backend: brute-force search over every k-combination on the GPU,
 *        cross-checked against exact_cpu (src/module_1.cpp).
 *
 * The C(n, k) combinations are numbered 0 .. C(n,k)-1 in itertools.combinations order
 * (lexicographic). Each thread takes a contiguous range of those ranks, unranks the first
 * one (combinatorial number system), then walks the rest with the same in-place advance
 * as exact_cpu. Every team is scored exactly as combo::energy() does it: float w and P
 * summed in double, in the same order, with FMA contraction off (--fmad=false in
 * CMakeLists.txt), so each energy is bit-identical to the CPU's. The reduction keeps the
 * lowest energy, breaks ties by the lowest rank (the CPU keeps the first), and adds up the
 * tie counts, so the best team, its energy and `ties` all match exact_cpu exactly.
 *
 * The ranks are split over several kernel launches of about 0.1 s each, because Windows
 * resets a display GPU whose kernel runs longer than about 2 s (TDR). Each block keeps a
 * running best in device memory across launches; how the work is split changes nothing.
 *
 * w and P live in shared memory when they fit, else they are read through the read-only
 * cache.
 * @see docs/modules/exact-cuda.md
 */
#include "exact_cuda.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using u64 = unsigned long long;

constexpr int kThreads = 256;
constexpr double kTargetLaunchSeconds = 0.1;
constexpr u64 kFirstLaunchTeamsPerThread = 256;

/// One partial answer: the best energy seen, the rank of its first team, and how many
/// teams had exactly that energy.
struct Best {
    double e;
    u64 rank;
    u64 ties;
};

__host__ __device__ inline Best combine(Best a, Best b) {
    if (b.ties == 0) return a;
    if (a.ties == 0) return b;
    if (b.e < a.e) return b;
    if (a.e < b.e) return a;
    return Best{a.e, a.rank < b.rank ? a.rank : b.rank, a.ties + b.ties};
}

void check(cudaError_t err, const char* what) {
    if (err != cudaSuccess)
        throw std::runtime_error(std::string("exact_cuda: ") + what + ": " + cudaGetErrorString(err));
}

/// binom[a * (k + 1) + b] = C(a, b) for 0 <= a <= n, 0 <= b <= k; throws if C(n, k) >= 2^63.
std::vector<u64> binomials(int n, int k) {
    std::vector<u64> t(static_cast<size_t>(n + 1) * (k + 1), 0);
    const u64 cap = u64(1) << 63;
    for (int a = 0; a <= n; ++a) {
        t[static_cast<size_t>(a) * (k + 1)] = 1;
        for (int b = 1; b <= k && b <= a; ++b) {
            const u64 x = t[static_cast<size_t>(a - 1) * (k + 1) + b - 1];
            const u64 y = b <= a - 1 ? t[static_cast<size_t>(a - 1) * (k + 1) + b] : 0;
            if (x >= cap - y) throw std::invalid_argument("exact_cuda: C(n, k) is too large (>= 2^63)");
            t[static_cast<size_t>(a) * (k + 1) + b] = x + y;
        }
    }
    return t;
}

__device__ double team_energy(const float* w, const float* P, int n, double lam, const int* sel, int k) {
    double reward = 0.0;
    for (int a = 0; a < k; ++a) reward += w[sel[a]];
    double penalty = 0.0;
    for (int a = 0; a < k; ++a)
        for (int b = a + 1; b < k; ++b) penalty += P[static_cast<size_t>(sel[a]) * n + sel[b]];
    return -reward + lam * penalty;
}

/// Scores the teams with ranks first .. last - 1, and folds each block's best into out.
__global__ void exact_kernel(const float* __restrict__ w_g, const float* __restrict__ P_g, int n, int k,
                             double lam, u64 first, u64 last, u64 per_thread,
                             const u64* __restrict__ binom, bool shared_wp, Best* __restrict__ out) {
    extern __shared__ float smem[];
    const float* w = w_g;
    const float* P = P_g;
    if (shared_wp) {
        float* ws = smem;
        float* Ps = smem + n;
        for (int i = threadIdx.x; i < n; i += blockDim.x) ws[i] = w_g[i];
        for (int i = threadIdx.x; i < n * n; i += blockDim.x) Ps[i] = P_g[i];
        __syncthreads();
        w = ws;
        P = Ps;
    }

    Best mine{0.0, 0, 0};
    const u64 tid = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    const u64 begin = first + tid * per_thread;
    if (begin < last) {
        const u64 end = begin + per_thread < last ? begin + per_thread : last;
        int sel[EXACT_CUDA_MAX_K];
        // Unrank `begin`: the lexicographic combination with that index.
        u64 r = begin;
        int c = 0;
        for (int i = 0; i < k; ++i) {
            for (;;) {
                const u64 below = binom[static_cast<size_t>(n - 1 - c) * (k + 1) + (k - 1 - i)];
                if (r < below) break;
                r -= below;
                ++c;
            }
            sel[i] = c++;
        }
        for (u64 rank = begin; rank < end; ++rank) {
            const double e = team_energy(w, P, n, lam, sel, k);
            if (mine.ties == 0 || e < mine.e) mine = Best{e, rank, 1};
            else if (e == mine.e) ++mine.ties;
            // Advance in place, as exact_cpu does.
            int i = k - 1;
            while (i >= 0 && sel[i] == n - k + i) --i;
            if (i < 0) break;
            ++sel[i];
            for (int j = i + 1; j < k; ++j) sel[j] = sel[j - 1] + 1;
        }
    }

    __shared__ Best part[kThreads];
    part[threadIdx.x] = mine;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) part[threadIdx.x] = combine(part[threadIdx.x], part[threadIdx.x + s]);
        __syncthreads();
    }
    if (threadIdx.x == 0) out[blockIdx.x] = combine(out[blockIdx.x], part[0]);
}

/// The team with lexicographic rank `rank` (host side, for the answer).
std::vector<int> unrank(u64 rank, int n, int k, const std::vector<u64>& binom) {
    std::vector<int> sel(static_cast<size_t>(k));
    int c = 0;
    for (int i = 0; i < k; ++i) {
        for (;;) {
            const u64 below = binom[static_cast<size_t>(n - 1 - c) * (k + 1) + (k - 1 - i)];
            if (rank < below) break;
            rank -= below;
            ++c;
        }
        sel[static_cast<size_t>(i)] = c++;
    }
    return sel;
}

template <class T>
struct DeviceBuffer {
    T* p = nullptr;
    explicit DeviceBuffer(size_t count) { check(cudaMalloc(&p, count * sizeof(T) + 1), "cudaMalloc"); }
    ~DeviceBuffer() { cudaFree(p); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};

size_t driver_free_bytes() {
    size_t free_bytes = 0, total_bytes = 0;
    check(cudaMemGetInfo(&free_bytes, &total_bytes), "cudaMemGetInfo");
    return free_bytes;
}

struct Event {
    cudaEvent_t e{};
    Event() { check(cudaEventCreate(&e), "cudaEventCreate"); }
    ~Event() { cudaEventDestroy(e); }
};

double seconds(const Event& a, const Event& b) {
    float ms = 0.0f;
    check(cudaEventElapsedTime(&ms, a.e, b.e), "cudaEventElapsedTime");
    return ms / 1e3;
}

}  // namespace

namespace combo {

Result solve_exact_cuda(const Instance& inst, int max_blocks) {
    const int n = inst.n, k = inst.k;
    if (n < k || k < 0)
        throw std::invalid_argument("infeasible instance: n=" + std::to_string(n) + " < k=" +
                                    std::to_string(k) + ", no k-combination exists");
    if (k > EXACT_CUDA_MAX_K)
        throw std::invalid_argument("exact_cuda supports k <= " + std::to_string(EXACT_CUDA_MAX_K));
    if (inst.w.size() != static_cast<size_t>(n) || inst.P.size() != static_cast<size_t>(n) * n)
        throw std::invalid_argument("exact_cuda: w must have n entries and P n*n");

    Result res;
    if (k == 0) {  // one team, the empty one
        res.e_solver = 0.0;
        res.ties = 1;
        res.proposals = 1;
        return res;
    }

    const std::vector<u64> binom = binomials(n, k);
    const u64 total = binom[static_cast<size_t>(n) * (k + 1) + k];

    int device = 0, sms = 0;
    check(cudaGetDevice(&device), "cudaGetDevice");
    check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device), "cudaDeviceGetAttribute");
    int smem_max = 0;
    check(cudaDeviceGetAttribute(&smem_max, cudaDevAttrMaxSharedMemoryPerBlock, device), "cudaDeviceGetAttribute");
    const size_t smem = (static_cast<size_t>(n) + static_cast<size_t>(n) * n) * sizeof(float);
    // Leave room for the static reduction buffer.
    const bool shared_wp = smem + sizeof(Best) * kThreads <= static_cast<size_t>(smem_max);

    // Enough threads to fill the GPU, but never more than there are teams.
    const u64 want_blocks = max_blocks > 0 ? static_cast<u64>(max_blocks) : static_cast<u64>(sms) * 16;
    const u64 needed_blocks = (total + kThreads - 1) / kThreads;
    const u64 blocks = want_blocks < needed_blocks ? want_blocks : needed_blocks;
    const u64 threads = blocks * kThreads;

    check(cudaFree(nullptr), "CUDA init");  // context creation is not timed
    const size_t free_at_start = driver_free_bytes();
    Event e0, e1, e2, e3;
    DeviceBuffer<float> w_d(static_cast<size_t>(n)), P_d(static_cast<size_t>(n) * n);
    DeviceBuffer<u64> binom_d(binom.size());
    DeviceBuffer<Best> out_d(static_cast<size_t>(blocks));
    // The buffers above are all this solve asks for (each with one spare byte).
    res.mem_device_bytes = (static_cast<size_t>(n) + static_cast<size_t>(n) * n) * sizeof(float) +
                           binom.size() * sizeof(u64) + static_cast<size_t>(blocks) * sizeof(Best) + 4;

    check(cudaEventRecord(e0.e), "cudaEventRecord");
    check(cudaMemcpy(w_d.p, inst.w.data(), n * sizeof(float), cudaMemcpyHostToDevice), "copy w");
    check(cudaMemcpy(P_d.p, inst.P.data(), static_cast<size_t>(n) * n * sizeof(float), cudaMemcpyHostToDevice), "copy P");
    check(cudaMemcpy(binom_d.p, binom.data(), binom.size() * sizeof(u64), cudaMemcpyHostToDevice), "copy binom");
    check(cudaMemset(out_d.p, 0, static_cast<size_t>(blocks) * sizeof(Best)), "clear results");  // ties = 0
    check(cudaEventRecord(e1.e), "cudaEventRecord");
    u64 chunk = threads * kFirstLaunchTeamsPerThread;
    for (u64 first = 0; first < total;) {
        const u64 last = total - first > chunk ? first + chunk : total;
        const u64 per_thread = (last - first + threads - 1) / threads;
        const auto started = std::chrono::steady_clock::now();
        exact_kernel<<<static_cast<unsigned>(blocks), kThreads, shared_wp ? smem : 0>>>(
            w_d.p, P_d.p, n, k, inst.lam, first, last, per_thread, binom_d.p, shared_wp, out_d.p);
        check(cudaGetLastError(), "kernel launch");
        check(cudaDeviceSynchronize(), "kernel");
        const double took = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        // Size the next launch from this one, growing at most 4x so none overshoots much.
        double scale = kTargetLaunchSeconds / (took > 1e-6 ? took : 1e-6);
        scale = scale > 4.0 ? 4.0 : (scale < 0.25 ? 0.25 : scale);
        chunk = static_cast<u64>(static_cast<double>(last - first) * scale);
        if (chunk < threads) chunk = threads;
        first = last;
        ++res.launches;
    }
    check(cudaEventRecord(e2.e), "cudaEventRecord");
    std::vector<Best> parts(static_cast<size_t>(blocks));
    check(cudaMemcpy(parts.data(), out_d.p, parts.size() * sizeof(Best), cudaMemcpyDeviceToHost), "copy result");
    check(cudaEventRecord(e3.e), "cudaEventRecord");
    check(cudaEventSynchronize(e3.e), "cudaEventSynchronize");

    Best best{0.0, 0, 0};
    for (const Best& b : parts) best = combine(best, b);
    if (best.ties == 0) throw std::runtime_error("exact_cuda: no team was scored");

    res.best = unrank(best.rank, n, k, binom);
    res.e_solver = best.e;
    res.ties = best.ties > static_cast<u64>(std::numeric_limits<int>::max())
                   ? std::numeric_limits<int>::max() : static_cast<int>(best.ties);
    res.proposals = static_cast<long long>(total);
    res.t_h2d = seconds(e0, e1);
    res.t_kernel = seconds(e1, e2);
    res.t_d2h = seconds(e2, e3);
    const size_t free_now = driver_free_bytes();  // the buffers are still alive
    res.mem_device_driver_bytes = free_at_start > free_now ? free_at_start - free_now : 0;
    // The caller's copy of the instance (w and P), the binomial table and the partial answers.
    res.mem_host_bytes = (inst.w.capacity() + inst.P.capacity()) * sizeof(float) +
                         binom.capacity() * sizeof(u64) + parts.capacity() * sizeof(Best);
    return res;
}

}  // namespace combo
