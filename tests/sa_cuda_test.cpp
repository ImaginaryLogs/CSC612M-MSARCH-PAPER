/*
 * sa_cuda_test.cpp -- standalone checks for CUDA simulated annealing, v1 (one thread per
 * chain, src/sa_cuda.cu) and v2 (one warp per chain, src/sa_cuda_v2.cu). No Python
 * needed. Built and registered with ctest by CMakeLists.txt when CUDA is found.
 *
 * Every GPU kernel -- v1, v2, and v2 with lane 0 deciding (v2_speculate off) -- is
 * checked decision for decision against sa_scalar.c and, when the AVX2 backend is built
 * (SA_TEST_HAVE_AVX2), against it too, and both v2 kernels also against v1 (paper test
 * T7): same trace, same best team, same energy, same counters. It also checks that how a
 * run is split into kernel launches, how many chains share a v2 block, and whether v2
 * keeps g in shared or global memory change nothing, and runs T7 as the proposal states
 * it: the first million decisions of 64 chains.
 *
 * Exits 77 (ctest "skipped") when there is no CUDA device.
 */
#include "sa_cuda.hpp"
#ifdef SA_TEST_HAVE_AVX2
#include "sa_avx2.h"
#endif

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <string>
#include <vector>

static int failures = 0;

#define CHECK(condition, ...)                                   \
    do {                                                        \
        if (!(condition)) {                                     \
            failures++;                                         \
            if (failures <= 40) {                               \
                printf("  FAIL line %d: ", __LINE__);           \
                printf(__VA_ARGS__);                            \
                printf("\n");                                   \
            }                                                   \
        }                                                       \
    } while (0)

/* ---- the GPU kernels under test ---------------------------------------- */

struct Backend {
    const char *name;
    bool v2;
    bool speculate;
};
static const Backend kBackends[] = {
    {"v1", false, true},
    {"v2", true, true},
    {"v2 lane-0", true, false},
};

/* ---- helpers ----------------------------------------------------------- */

static uint64_t rng_state = 0x9E3779B97F4A7C15ULL;
static uint64_t next_u64()
{
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 7;
    rng_state ^= rng_state << 17;
    return rng_state;
}
static double next_uniform() { return (double)(next_u64() >> 11) / 9007199254740992.0; }

struct Instance {
    int n, k;
    double lambda;
    std::vector<float> w, P;
    SaProblem problem() const { return SaProblem{n, k, lambda, w.data(), P.data()}; }
};

static Instance random_instance(int n, int k, double lambda)
{
    Instance in{n, k, lambda, std::vector<float>(n), std::vector<float>((size_t)n * n, 0.0f)};
    for (int i = 0; i < n; i++) in.w[i] = (float)(0.1 + 0.9 * next_uniform());
    for (int i = 0; i < n; i++)
        for (int j = i + 1; j < n; j++)
            in.P[(size_t)i * n + j] = in.P[(size_t)j * n + i] = (float)next_uniform();
    return in;
}

static SaSettings default_settings()
{
    SaSettings s;
    s.seed = 1234;
    s.chains = 8;
    s.sweeps = 300;
    s.t0 = 2.0;
    s.t1 = 0.02;
    s.trace_steps = 0;
    return s;
}

/* One backend's complete output. */
struct Run {
    SaStatus status;
    std::vector<int> best;
    SaResult result;
    std::vector<uint8_t> trace;
};

typedef SaStatus (*CpuSolve)(const SaProblem *, const SaSettings *, SaResult *, uint8_t *);

static Run prepare_run(const SaProblem &p, const SaSettings &s)
{
    Run r;
    r.status = SA_OK;
    r.best.assign((size_t)p.k + 1, -1);
    r.result = SaResult{nullptr, 0, 0, 0};
    r.trace.assign((size_t)s.chains * s.trace_steps + 1, 2);
    return r;
}

static Run run_cpu(CpuSolve solve, const SaProblem &p, const SaSettings &s)
{
    Run r = prepare_run(p, s);
    r.result.best = r.best.data();
    r.status = solve(&p, &s, &r.result, s.trace_steps ? r.trace.data() : nullptr);
    return r;
}

static Run run_gpu(const Backend &b, const SaProblem &p, const SaSettings &s,
                   SaCudaOptions options = SaCudaOptions{}, SaCudaStats *stats = nullptr)
{
    options.v2_speculate = b.speculate;
    Run r = prepare_run(p, s);
    r.result.best = r.best.data();
    uint8_t *trace = s.trace_steps ? r.trace.data() : nullptr;
    r.status = b.v2 ? sa_cuda_v2_solve(&p, &s, &r.result, trace, &options, stats)
                    : sa_cuda_solve(&p, &s, &r.result, trace, &options, stats);
    return r;
}

/* Identical decisions and identical results; reports the first differing decision. */
static bool same(const Run &a, const Run &b, int k, const SaSettings &s, const std::string &label)
{
    const int before = failures;
    CHECK(a.status == SA_OK && b.status == SA_OK, "%s: status %d vs %d", label.c_str(), a.status, b.status);
    if (a.status != SA_OK || b.status != SA_OK) return false;
    if (s.trace_steps) {
        const size_t bytes = (size_t)s.chains * s.trace_steps;
        if (memcmp(a.trace.data(), b.trace.data(), bytes) != 0) {
            size_t t = 0;
            while (a.trace[t] == b.trace[t]) t++;
            CHECK(0, "%s: first different decision at chain %d step %d (%d vs %d)", label.c_str(),
                  (int)(t / s.trace_steps), (int)(t % s.trace_steps), a.trace[t], b.trace[t]);
        }
    }
    CHECK(a.result.accepts == b.result.accepts, "%s: accepts %lld vs %lld", label.c_str(),
          a.result.accepts, b.result.accepts);
    CHECK(a.result.proposals == b.result.proposals, "%s: proposals %lld vs %lld", label.c_str(),
          a.result.proposals, b.result.proposals);
    CHECK(a.result.e_best == b.result.e_best, "%s: e_best %.17g vs %.17g", label.c_str(),
          a.result.e_best, b.result.e_best);
    CHECK(k == 0 || memcmp(a.best.data(), b.best.data(), (size_t)k * sizeof(int)) == 0,
          "%s: different best teams", label.c_str());
    return failures == before;
}

/* The CPU runs every GPU kernel is compared with, and v1 for the v2 kernels. */
struct References {
    Run scalar, v1;
#ifdef SA_TEST_HAVE_AVX2
    Run avx2;
    bool has_avx2 = false;
#endif
};

static References references(const SaProblem &p, const SaSettings &s)
{
    References r;
    r.scalar = run_cpu(sa_scalar_solve, p, s);
    r.v1 = run_gpu(kBackends[0], p, s);
#ifdef SA_TEST_HAVE_AVX2
    r.has_avx2 = sa_avx2_supported() != 0;
    if (r.has_avx2) r.avx2 = run_cpu(sa_avx2_solve, p, s);
#endif
    return r;
}

static bool matches(const References &ref, const Backend &b, const Run &gpu, int k,
                    const SaSettings &s, const std::string &label)
{
    const std::string at = label + " [" + b.name + "]";
    bool ok = same(ref.scalar, gpu, k, s, at + " vs scalar");
#ifdef SA_TEST_HAVE_AVX2
    if (ref.has_avx2) ok = same(ref.avx2, gpu, k, s, at + " vs avx2") && ok;
#endif
    if (b.v2) ok = same(ref.v1, gpu, k, s, at + " vs v1") && ok;
    return ok;
}

static SaSettings with_full_trace(SaSettings s, int n)
{
    if (s.trace_steps == 0) {
        const long long steps = (long long)s.sweeps * n;
        s.trace_steps = (int)(steps < 2000000 ? steps : 2000000);
    }
    return s;
}

/* Every GPU kernel against the references. Returns true if all are identical. */
static bool all_kernels_match(const Instance &in, SaSettings s, const std::string &label,
                              const SaCudaOptions &options = SaCudaOptions{})
{
    s = with_full_trace(s, in.n);
    const SaProblem p = in.problem();
    const References ref = references(p, s);
    bool ok = true;
    for (const Backend &b : kBackends)
        ok = matches(ref, b, run_gpu(b, p, s, options), in.k, s, label) && ok;
    return ok;
}

/* ---- tests ------------------------------------------------------------- */

/* The GPU Philox against the published Random123 known answers and the scalar one. */
static void test_philox_on_gpu()
{
    printf("GPU Philox vs known answers and scalar Philox\n");
    const uint32_t kat_ctr[12] = {0, 0, 0, 0, ~0u, ~0u, ~0u, ~0u,
                                  0x243f6a88u, 0x85a308d3u, 0x13198a2eu, 0x03707344u};
    const uint32_t kat_key[3][2] = {{0, 0}, {~0u, ~0u}, {0xa4093822u, 0x299f31d0u}};
    const uint32_t kat_out[3][4] = {{0x6627e8d5u, 0xe169c58du, 0xbc57ac4cu, 0x9b00dbd8u},
                                    {0x408f276du, 0x41c83b0eu, 0xa20bc7c6u, 0x6d5451fdu},
                                    {0xd16cfe09u, 0x94fdccebu, 0x5001e420u, 0x24126ea1u}};
    for (int c = 0; c < 3; c++) {
        uint32_t out[4];
        sa_cuda_philox(kat_ctr + 4 * c, kat_key[c], out, 1);
        CHECK(memcmp(out, kat_out[c], sizeof out) == 0, "known answer %d: got %08x %08x %08x %08x", c,
              out[0], out[1], out[2], out[3]);
    }
    const int count = 5000;
    std::vector<uint32_t> ctr(4 * count), out(4 * count);
    for (auto &x : ctr) x = (uint32_t)next_u64();
    const uint32_t key[2] = {(uint32_t)next_u64(), (uint32_t)next_u64()};
    sa_cuda_philox(ctr.data(), key, out.data(), count);
    int bad = 0;
    for (int i = 0; i < count; i++) {
        uint32_t expect[4];
        sa_philox4x32_10(&ctr[4 * i], key, expect);
        bad += memcmp(expect, &out[4 * i], sizeof expect) != 0;
    }
    CHECK(bad == 0, "%d of %d random blocks differ from the scalar Philox", bad, count);
}

/* With equal rewards and no penalties every swap has delta 0; at a denormal temperature
   only the "delta <= 0" half of the accept test can take them. */
static void test_sideways_moves_accepted()
{
    printf("sideways moves accepted at a vanishing temperature\n");
    Instance in{13, 5, 1.0, std::vector<float>(13, 0.5f), std::vector<float>(13 * 13, 0.0f)};
    SaSettings s = default_settings();
    s.chains = 2;
    s.sweeps = 20;
    s.t0 = s.t1 = 1e-44;
    for (const Backend &b : kBackends) {
        const Run r = run_gpu(b, in.problem(), s);
        CHECK(r.status == SA_OK, "%s: solve failed", b.name);
        CHECK(r.result.accepts == r.result.proposals, "%s: accepted %lld of %lld sideways moves", b.name,
              r.result.accepts, r.result.proposals);
    }
}

static void test_toy_example()
{
    printf("toy example\n");
    const float w[4] = {0.9f, 0.8f, 0.6f, 0.5f};
    const float P[16] = {0.0f, 0.9f, 0.15f, 0.0f, 0.9f, 0.0f, 0.2f, 0.1f,
                         0.15f, 0.2f, 0.0f, 0.0f, 0.0f, 0.1f, 0.0f, 0.0f};
    const SaProblem p = {4, 2, 1.0, w, P};
    for (const Backend &b : kBackends) {
        const Run r = run_gpu(b, p, default_settings());
        CHECK(r.status == SA_OK, "%s: status %s", b.name, sa_status_message(r.status));
        CHECK(std::fabs(r.result.e_best - (-1.4)) < 1e-3, "%s: energy %f", b.name, r.result.e_best);
        CHECK((r.best[0] == 0 && r.best[1] == 3) || (r.best[0] == 3 && r.best[1] == 0), "%s: team {%d,%d}",
              b.name, r.best[0], r.best[1]);
    }
}

static void test_t7_configurations()
{
#ifdef SA_TEST_HAVE_AVX2
    printf("same decisions as scalar, AVX2 and v1 (T7), every kernel\n");
#else
    printf("same decisions as scalar and v1 (T7; AVX2 not built), every kernel\n");
#endif
    /* The sizes of the AVX2 test: tiny, around 8 and 32, and n - k = 1 / k = 1. */
    const int cases[][2] = {{2, 1},  {3, 1},   {3, 2},  {4, 2},   {5, 4},  {8, 3},    {9, 4},
                            {12, 4}, {16, 8},  {17, 1}, {17, 16}, {24, 12}, {31, 7},  {33, 9},
                            {40, 6}, {64, 5},  {65, 17}, {100, 10}, {129, 3}, {257, 9}, {600, 12}};
    const double lambdas[] = {0.5, 1.0, 2.0};
    const uint64_t seeds[] = {1, 1234, (1ULL << 40) + 7};
    const double temps[][2] = {{2.0, 0.02}, {8.0, 8.0}, {0.001, 0.001}};
    int passed = 0, total = 0;
    for (const auto &c : cases) {
        for (int x = 0; x < 3; x++) {
            const Instance in = random_instance(c[0], c[1], lambdas[x]);
            SaSettings s = default_settings();
            s.seed = seeds[x];
            s.chains = 3;
            s.sweeps = c[0] >= 256 ? 40 : 150;
            s.t0 = temps[x][0];
            s.t1 = temps[x][1];
            char label[96];
            snprintf(label, sizeof label, "n=%d k=%d lambda=%.1f seed=%llu T=%g..%g", c[0], c[1],
                     lambdas[x], (unsigned long long)s.seed, s.t0, s.t1);
            passed += all_kernels_match(in, s, label);
            total++;
        }
    }
    printf("  %d of %d configurations identical on all %d kernels\n", passed, total,
           (int)(sizeof kBackends / sizeof kBackends[0]));
}

/* v1 packs 32 chains per block and v2 4: chain counts on both sides of warp and block
   boundaries of both. */
static void test_chain_counts()
{
    printf("chain counts across warp and block boundaries\n");
    const int counts[] = {1, 3, 4, 5, 31, 32, 33, 127, 128, 129, 255, 256, 257, 700};
    int passed = 0;
    for (int chains : counts) {
        const Instance in = random_instance(50, 6, 1.0);
        SaSettings s = default_settings();
        s.chains = chains;
        s.sweeps = 40;
        passed += all_kernels_match(in, s, "chains=" + std::to_string(chains));
    }
    printf("  %d of %d chain counts identical\n", passed, (int)(sizeof counts / sizeof counts[0]));
}

/* v2's update hands each lane every 32nd group of 4 drugs, four at a time: sizes around
   the group, warp (128 drugs) and unrolled (512 drugs) boundaries. */
static void test_v2_update_boundaries()
{
    printf("sizes around the warp-wide update's boundaries\n");
    const int sizes[] = {5,   31,  32,  33,  63,  64,  65,  125, 127,  128,  129,
                         255, 256, 257, 511, 512, 513, 515, 640, 1023, 1025, 2048};
    int passed = 0;
    for (int n : sizes) {
        const Instance in = random_instance(n, n > 8 ? 7 : 3, 1.0);
        SaSettings s = default_settings();
        s.chains = 6;
        s.sweeps = n > 600 ? 4 : 30;
        passed += all_kernels_match(in, s, "n=" + std::to_string(n));
    }
    printf("  %d of %d sizes identical\n", passed, (int)(sizeof sizes / sizeof sizes[0]));
}

/* How many chains share a v2 block (and its shared memory) must not change anything. */
static void test_v2_chains_per_block()
{
    printf("v2: chains per block change nothing\n");
    const Instance in = random_instance(300, 9, 1.0);
    SaSettings s = with_full_trace(default_settings(), in.n);
    s.chains = 37;
    s.sweeps = 20;
    s.trace_steps = s.sweeps * in.n;
    const Run scalar = run_cpu(sa_scalar_solve, in.problem(), s);
    for (int per_block : {1, 2, 3, 4, 5, 8, 32}) {
        for (const Backend &b : kBackends) {
            if (!b.v2) continue;
            SaCudaOptions options;
            options.v2_chains_per_block = per_block;
            SaCudaStats stats;
            const Run gpu = run_gpu(b, in.problem(), s, options, &stats);
            same(scalar, gpu, in.k, s, std::string(b.name) + " with " + std::to_string(per_block) +
                                           " chains per block");
            CHECK(stats.chains_per_block <= per_block && stats.chains_per_block >= 1,
                  "asked for %d chains per block, got %d", per_block, stats.chains_per_block);
        }
    }
}

/* v2's other path: g left in global memory, as it is when it does not fit in shared
   memory. Forced here, at sizes where it would fit. */
static void test_v2_g_in_global()
{
    printf("v2 with g in global memory (the path for very large n)\n");
    struct Case { int n, k, chains, sweeps; double t0, t1; };
    /* Tiny; more chains than a warp; hot; across update boundaries; large; and two long
       runs that rebuild g many times. */
    const Case cases[] = {{2, 1, 3, 150, 2.0, 0.02},  {33, 9, 40, 150, 2.0, 0.02},
                          {129, 3, 5, 150, 8.0, 8.0}, {513, 7, 6, 30, 2.0, 0.02},
                          {2500, 5, 5, 3, 2.0, 0.02}, {40, 6, 4, 3000, 2.0, 0.02},
                          {300, 20, 4, 400, 4.0, 0.5}};
    int passed = 0, total = 0;
    for (const Case &c : cases) {
        const Instance in = random_instance(c.n, c.k, 1.0);
        SaSettings s = default_settings();
        s.chains = c.chains;
        s.sweeps = c.sweeps;
        s.t0 = c.t0;
        s.t1 = c.t1;
        s = with_full_trace(s, c.n);
        const Run scalar = run_cpu(sa_scalar_solve, in.problem(), s);
        for (const Backend &b : kBackends) {
            if (!b.v2) continue;
            for (long long cap : {0LL, 23LL}) { /* launches sized by time, then 23 steps each */
                SaCudaOptions options;
                options.v2_g_in_global = true;
                options.max_steps_per_launch = cap;
                if (cap) options.target_launch_seconds = 1.0;
                SaCudaStats stats;
                const Run gpu = run_gpu(b, in.problem(), s, options, &stats);
                const std::string label = std::string(b.name) + ", g in global, n=" + std::to_string(c.n) +
                                          ", cap " + std::to_string(cap);
                passed += same(scalar, gpu, in.k, s, label);
                total++;
                CHECK(!stats.g_in_shared, "%s: g sat in shared memory", label.c_str());
            }
        }
    }
    printf("  %d of %d runs identical to scalar\n", passed, total);

    const Instance in = random_instance(2048, 5, 1.0);
    SaSettings s = default_settings();
    s.sweeps = 1;
    SaCudaStats stats;
    const Run normal = run_gpu(kBackends[1], in.problem(), s, SaCudaOptions{}, &stats);
    CHECK(normal.status == SA_OK && stats.g_in_shared, "n = 2048 should keep g in shared memory");
}

/* How the run is split into launches must not change anything: one proposal per launch,
   splits that cut sweeps at every offset, and one big launch. */
static void test_launch_splitting()
{
    printf("splitting the run into launches changes nothing\n");
    const Instance in = random_instance(23, 5, 1.0);
    SaSettings s = default_settings();
    s.chains = 40;
    s.sweeps = 60;
    s.trace_steps = s.sweeps * in.n;
    const long long caps[] = {1, 7, 22, 23, 24, 100, 1000000};
    const Run scalar = run_cpu(sa_scalar_solve, in.problem(), s);
    for (const Backend &b : kBackends) {
        for (long long cap : caps) {
            SaCudaOptions options;
            options.max_steps_per_launch = cap;
            options.target_launch_seconds = 1.0; /* let the cap decide */
            SaCudaStats stats;
            const Run gpu = run_gpu(b, in.problem(), s, options, &stats);
            const std::string label = std::string(b.name) + ", max " + std::to_string(cap) +
                                      " steps per launch (" + std::to_string(stats.launches) + " launches)";
            same(scalar, gpu, in.k, s, label);
            const long long total = (long long)s.sweeps * in.n;
            CHECK(cap >= total || stats.launches >= total / cap, "%s: too few launches", label.c_str());
        }
    }
}

/* Hundreds of thousands of accepts: many every-1000-accepts refreshes, across launches. */
static void test_long_runs()
{
    printf("long runs, many refreshes, same decisions\n");
    SaSettings s = default_settings();
    s.chains = 4;
    s.sweeps = 3000;
    all_kernels_match(random_instance(40, 6, 1.0), s, "n=40 k=6 long");
    s.sweeps = 400;
    s.t0 = 4.0;
    s.t1 = 0.5;
    all_kernels_match(random_instance(300, 20, 1.0), s, "n=300 k=20 hot");
}

/* T7 as the proposal states it: the first 10^6 decisions of chains 0..63. */
static void test_t7_million_decisions()
{
    printf("T7: first 1,000,000 decisions of 64 chains\n");
    const Instance in = random_instance(100, 5, 1.0);
    SaSettings s = default_settings();
    s.seed = 2026;
    s.chains = 64;
    s.sweeps = 10000; /* 10000 * 100 = 10^6 proposals per chain */
    s.trace_steps = 1000000;
    const SaProblem p = in.problem();
    const References ref = references(p, s);
    for (const Backend &b : kBackends) {
        SaCudaStats stats;
        const Run gpu = run_gpu(b, p, s, SaCudaOptions{}, &stats);
        const bool ok = matches(ref, b, gpu, in.k, s, "T7");
        printf("  %-9s %s: %lld accepts in 64,000,000 proposals, %d launches, GPU kernel %.2f s\n",
               b.name, ok ? "identical" : "DIFFERENT", gpu.result.accepts, stats.launches, stats.t_kernel);
    }
}

/* A chain whose team is too big for a block's shared memory is refused before any work is
   done (below that limit, a g too big for it just stays in global memory). */
static void test_v2_size_limit()
{
    const int max_n = sa_cuda_v2_max_n();
    printf("v2 size limit (n <= %d on this GPU)\n", max_n);
    CHECK(max_n >= 2048, "v2 must handle the proposal's sizes, max n = %d", max_n);
    const float dummy = 0.0f; /* never read: the size is checked first */
    const SaProblem too_big = {max_n + 1, 3, 1.0, &dummy, &dummy};
    const SaSettings s = default_settings();
    int best[3];
    SaResult result = {best, 0, 0, 0};
    bool refused = false;
    try {
        sa_cuda_v2_solve(&too_big, &s, &result, nullptr);
    } catch (const std::invalid_argument &) {
        refused = true;
    }
    CHECK(refused, "n = %d should be refused", max_n + 1);
}

/* The same results for k = 0 / k = n / n = 0 (including the order of the all-drug team),
   and the same status as the scalar backend for every input it refuses. */
static void test_edge_cases()
{
    printf("edge cases\n");
    const float w[3] = {0.5f, 0.25f, 0.75f};
    const float P[9] = {0, 0.1f, 0.2f, 0.1f, 0, 0.3f, 0.2f, 0.3f, 0};
    const float nan_w[3] = {NAN, 1.0f, 1.0f};
    const float inf_w[3] = {INFINITY, 1.0f, 1.0f};
    const SaSettings settings = default_settings();

    const SaProblem solvable[] = {{3, 3, 1.0, w, P}, {3, 0, 1.0, w, P}, {0, 0, 1.0, nullptr, nullptr},
                                  {3, 1, 1.0, w, P}, {3, 2, -1.0, w, P}};
    for (const SaProblem &p : solvable) {
        SaSettings s = settings;
        s.chains = 5;
        s.sweeps = 20;
        const Run a = run_cpu(sa_scalar_solve, p, s);
        for (const Backend &b : kBackends) {
            char label[64];
            snprintf(label, sizeof label, "edge n=%d k=%d [%s]", p.n, p.k, b.name);
            same(a, run_gpu(b, p, s), p.k, s, label);
        }
    }

    struct Bad { const char *what; SaProblem p; SaSettings s; };
    std::vector<Bad> bad;
    auto add = [&](const char *what, SaProblem p, SaSettings s) { bad.push_back({what, p, s}); };
    add("k > n", {3, 4, 1.0, w, P}, settings);
    SaSettings s = settings;
    s.t0 = -1.0; s.t1 = -1.0; add("negative temperatures", {3, 1, 1.0, w, P}, s);
    s = settings; s.t1 = 0.0; add("t1 = 0", {3, 1, 1.0, w, P}, s);
    s = settings; s.t0 = 0.01; s.t1 = 0.5; add("t0 < t1", {3, 1, 1.0, w, P}, s);
    s = settings; s.t0 = NAN; add("NaN temperature", {3, 1, 1.0, w, P}, s);
    s = settings; s.chains = 0; add("no chains", {3, 1, 1.0, w, P}, s);
    s = settings; s.sweeps = 0; add("no sweeps", {3, 1, 1.0, w, P}, s);
    s = settings; s.trace_steps = 10; add("trace without a buffer", {3, 1, 1.0, w, P}, s);
    add("NaN reward", {3, 1, 1.0, nan_w, P}, settings);
    add("infinite reward", {3, 1, 1.0, inf_w, P}, settings);
    add("lambda too large", {3, 1, 1e300, w, P}, settings);
    s = settings; s.t0 = 1e300; add("temperature too large", {3, 1, 1.0, w, P}, s);
    for (const Bad &b : bad) {
        int best[3];
        SaResult ra = {best, 0, 0, 0}, rb = {best, 0, 0, 0}, rc = {best, 0, 0, 0};
        const SaStatus expect = sa_scalar_solve(&b.p, &b.s, &ra, nullptr);
        const SaStatus v1 = sa_cuda_solve(&b.p, &b.s, &rb, nullptr);
        const SaStatus v2 = sa_cuda_v2_solve(&b.p, &b.s, &rc, nullptr);
        CHECK(expect != SA_OK && v1 == expect && v2 == expect, "%s: scalar %d, v1 %d, v2 %d", b.what,
              expect, v1, v2);
    }
}

int main()
{
    const std::string device = sa_cuda_device_name();
    if (device.empty()) {
        printf("no CUDA device: skipped\n");
        return 77;
    }
    printf("device: %s\n", device.c_str());
    void (*const tests[])() = {test_philox_on_gpu,         test_sideways_moves_accepted,
                               test_toy_example,           test_t7_configurations,
                               test_chain_counts,          test_v2_update_boundaries,
                               test_v2_chains_per_block,   test_launch_splitting,
                               test_long_runs,             test_t7_million_decisions,
                               /* The tests above share one random stream: add new
                                  ones below, so their instances stay the same. */
                               test_v2_g_in_global,        test_v2_size_limit,
                               test_edge_cases};
    for (const auto test : tests) {
        try {
            test();
        } catch (const std::exception &e) {
            printf("  FAIL: exception: %s\n", e.what());
            failures++;
        }
        fflush(stdout);
    }
    if (failures == 0) {
        printf("\nall checks passed\n");
        return 0;
    }
    printf("\n%d check(s) failed\n", failures);
    return 1;
}
