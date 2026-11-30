/*
 * sa_cuda_test.cpp -- standalone checks for the GPU simulated annealing (src/sa_cuda.cu).
 * No Python needed; registered with ctest by CMakeLists.txt (`ctest --test-dir build`).
 *
 * Paper test T7 for CUDA: v1 (thread per chain) and v2 (warp per chain) must make the
 * same accept/reject decisions as sa_scalar.c, chain for chain, and return the same best
 * team, energy and counters, across sizes, team sizes, seeds, chain counts and
 * temperatures (hot runs exercise the g rebuild every 1,000 accepts). Also checks that
 * bad arguments are refused like the scalar backend refuses them.
 * Exits 0 on success, 1 on any failure, 77 (ctest "skipped") when there is no GPU.
 */
#include "sa_cuda.h"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

static int failures = 0;

#define CHECK(condition, ...)                                 \
    do {                                                      \
        if (!(condition)) {                                   \
            ++failures;                                       \
            std::printf("  FAIL line %d: ", __LINE__);        \
            std::printf(__VA_ARGS__);                         \
            std::printf("\n");                                \
        }                                                     \
    } while (0)

static uint64_t rng_state = 0x9E3779B97F4A7C15ULL;
static uint64_t next_u64() {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 7;
    rng_state ^= rng_state << 17;
    return rng_state;
}
static float uniform(float lo, float hi) {
    return lo + (hi - lo) * static_cast<float>((next_u64() >> 40) * (1.0 / 16777216.0));
}

struct Instance {
    int n, k;
    std::vector<float> w, P;
};

static Instance random_instance(int n, int k) {
    Instance inst{n, k, std::vector<float>(n), std::vector<float>(static_cast<size_t>(n) * n, 0.0f)};
    for (int i = 0; i < n; ++i) inst.w[i] = uniform(0.1f, 1.0f);
    for (int i = 0; i < n; ++i)
        for (int j = i + 1; j < n; ++j) {
            const float v = (next_u64() % 3 == 0) ? 0.0f : uniform(0.0f, 1.0f);  // some zeros, like real P
            inst.P[static_cast<size_t>(i) * n + j] = v;
            inst.P[static_cast<size_t>(j) * n + i] = v;
        }
    return inst;
}

struct Run {
    SaStatus status;
    std::vector<int> best;
    double e;
    long long proposals, accepts;
    std::vector<uint8_t> trace;
};

static Run run(int which, const Instance& inst, double lambda, const SaSettings& s) {
    SaProblem p{inst.n, inst.k, lambda, inst.w.data(), inst.P.data()};
    Run r{};
    r.best.assign(inst.k > 0 ? inst.k : 1, -1);
    r.trace.assign(static_cast<size_t>(s.chains) * s.trace_steps + 1, 0xAA);
    SaResult res{};
    res.best = r.best.data();
    uint8_t* trace = s.trace_steps > 0 ? r.trace.data() : nullptr;
    if (which == 0) r.status = sa_scalar_solve(&p, &s, &res, trace);
    else r.status = sa_cuda_solve(&p, &s, &res, trace, which == 1 ? SA_CUDA_THREAD_PER_CHAIN : SA_CUDA_WARP_PER_CHAIN);
    r.e = res.e_best;
    r.proposals = res.proposals;
    r.accepts = res.accepts;
    return r;
}

static void agree(const char* label, int n, int k, double lambda, uint64_t seed, int chains, int sweeps, double t0,
                  double t1) {
    const Instance inst = random_instance(n, k);
    SaSettings s{seed, chains, sweeps, t0, t1, n * sweeps < 4000 ? n * sweeps : 4000};
    const Run ref = run(0, inst, lambda, s);
    CHECK(ref.status == SA_OK, "%s: scalar failed", label);
    for (int v = 1; v <= 2; ++v) {
        const Run got = run(v, inst, lambda, s);
        CHECK(got.status == SA_OK, "%s v%d: status %d (%s)", label, v, got.status, sa_cuda_last_error());
        if (got.status != SA_OK) continue;
        CHECK(got.best == ref.best, "%s v%d: best team differs", label, v);
        CHECK(got.e == ref.e, "%s v%d: energy %.17g vs %.17g", label, v, got.e, ref.e);
        CHECK(got.proposals == ref.proposals, "%s v%d: proposals %lld vs %lld", label, v, got.proposals,
              ref.proposals);
        CHECK(got.accepts == ref.accepts, "%s v%d: accepts %lld vs %lld", label, v, got.accepts, ref.accepts);
        size_t first_diff = static_cast<size_t>(-1);
        for (size_t x = 0; x < static_cast<size_t>(chains) * s.trace_steps; ++x)
            if (got.trace[x] != ref.trace[x]) {
                first_diff = x;
                break;
            }
        CHECK(first_diff == static_cast<size_t>(-1), "%s v%d: trace differs at chain %zu step %zu", label, v,
              first_diff / s.trace_steps, first_diff % s.trace_steps);
    }
}

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("sa_cuda_test: no CUDA device, skipped\n");
        return 77;
    }

    std::printf("T7: CUDA v1/v2 vs scalar, decision for decision\n");
    agree("n8 k2", 8, 2, 1.0, 1, 3, 50, 2.0, 0.02);
    agree("n21 k3", 21, 3, 1.0, 1234, 8, 100, 2.0, 0.02);
    agree("n21 k7", 21, 7, 2.0, 7, 33, 60, 1.0, 0.01);
    agree("n64 k5", 64, 5, 1.0, 99, 70, 40, 2.0, 0.02);
    agree("n100 k10 hot", 100, 10, 1.0, 5, 9, 60, 8.0, 4.0);     // ~all accepted: many g rebuilds
    agree("n300 k5 cold", 300, 5, 1.0, 11, 5, 20, 0.001, 0.001);  // almost nothing accepted
    agree("n513 k9", 513, 9, 0.5, 3, 4, 10, 2.0, 0.02);           // n not a multiple of 32
    agree("n2500 k5 global g", 2500, 5, 1.0, 17, 5, 3, 2.0, 0.02);  // v2: g too big for shared memory
    agree("n10 k1", 10, 1, 1.0, 2, 4, 30, 2.0, 0.02);
    agree("n10 k9", 10, 9, 1.0, 2, 4, 30, 2.0, 0.02);

    std::printf("edge cases\n");
    {
        const Instance inst = random_instance(6, 6);  // k == n: nothing to swap
        SaSettings s{1, 3, 10, 1.0, 0.1, 0};
        const Run ref = run(0, inst, 1.0, s);
        for (int v = 1; v <= 2; ++v) {
            const Run got = run(v, inst, 1.0, s);
            CHECK(got.status == SA_OK && got.best == ref.best && got.e == ref.e && got.proposals == 0,
                  "k == n, v%d", v);
        }
    }
    {
        const Instance inst = random_instance(6, 2);
        SaSettings bad{1, 0, 10, 1.0, 0.1, 0};  // no chains
        CHECK(run(1, inst, 1.0, bad).status == SA_ERR_BAD_ARGUMENT, "chains = 0 accepted");
        SaSettings cold{1, 1, 10, 0.1, 1.0, 0};  // t0 < t1
        CHECK(run(2, inst, 1.0, cold).status == SA_ERR_BAD_ARGUMENT, "t0 < t1 accepted");
        Instance nan_inst = inst;
        nan_inst.w[0] = std::numeric_limits<float>::quiet_NaN();
        SaSettings ok{1, 1, 10, 1.0, 0.1, 0};
        CHECK(run(1, nan_inst, 1.0, ok).status == SA_ERR_OUT_OF_RANGE, "NaN reward accepted");
    }

    if (failures == 0) std::printf("sa_cuda_test: all checks passed\n");
    else std::printf("sa_cuda_test: %d failure(s)\n", failures);
    return failures == 0 ? 0 : 1;
}
