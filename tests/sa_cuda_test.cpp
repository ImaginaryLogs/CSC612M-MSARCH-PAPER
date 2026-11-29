/*
 * sa_cuda_test.cpp -- standalone checks for CUDA simulated annealing v1 (src/sa_cuda.cu).
 * No Python needed. Built and registered with ctest by CMakeLists.txt when CUDA is found.
 *
 * The CUDA solver is checked decision for decision against sa_scalar.c and, when the AVX2
 * backend is built (SA_TEST_HAVE_AVX2), against it too (paper test T7): same trace, same
 * best team, same energy, same counters. It also checks that how a run is split into
 * kernel launches changes nothing, and runs T7 as the proposal states it: the first
 * million decisions of 64 chains.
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
#include <string>
#include <vector>

static int failures = 0;

#define CHECK(condition, ...)                                   \
    do {                                                        \
        if (!(condition)) {                                     \
            failures++;                                         \
            printf("  FAIL line %d: ", __LINE__);               \
            printf(__VA_ARGS__);                                \
            printf("\n");                                       \
        }                                                       \
    } while (0)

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

static Run run_cpu(CpuSolve solve, const SaProblem &p, const SaSettings &s)
{
    Run r;
    r.best.assign((size_t)p.k + 1, -1);
    r.result = SaResult{r.best.data(), 0, 0, 0};
    r.trace.assign((size_t)s.chains * s.trace_steps + 1, 2);
    r.status = solve(&p, &s, &r.result, s.trace_steps ? r.trace.data() : nullptr);
    return r;
}

static Run run_gpu(const SaProblem &p, const SaSettings &s, const SaCudaOptions *options = nullptr,
                   SaCudaStats *stats = nullptr)
{
    Run r;
    r.best.assign((size_t)p.k + 1, -1);
    r.result = SaResult{r.best.data(), 0, 0, 0};
    r.trace.assign((size_t)s.chains * s.trace_steps + 1, 2);
    r.status = sa_cuda_solve(&p, &s, &r.result, s.trace_steps ? r.trace.data() : nullptr, options, stats);
    return r;
}

/* Identical decisions and identical results; reports the first differing decision. */
static bool same(const Run &a, const Run &b, int k, const SaSettings &s, const char *label)
{
    const int before = failures;
    CHECK(a.status == SA_OK && b.status == SA_OK, "%s: status %d vs %d", label, a.status, b.status);
    if (a.status != SA_OK || b.status != SA_OK) return false;
    if (s.trace_steps) {
        const size_t bytes = (size_t)s.chains * s.trace_steps;
        if (memcmp(a.trace.data(), b.trace.data(), bytes) != 0) {
            size_t t = 0;
            while (a.trace[t] == b.trace[t]) t++;
            CHECK(0, "%s: first different decision at chain %d step %d (%d vs %d)", label,
                  (int)(t / s.trace_steps), (int)(t % s.trace_steps), a.trace[t], b.trace[t]);
        }
    }
    CHECK(a.result.accepts == b.result.accepts, "%s: accepts %lld vs %lld", label, a.result.accepts,
          b.result.accepts);
    CHECK(a.result.proposals == b.result.proposals, "%s: proposals %lld vs %lld", label,
          a.result.proposals, b.result.proposals);
    CHECK(a.result.e_best == b.result.e_best, "%s: e_best %.17g vs %.17g", label, a.result.e_best,
          b.result.e_best);
    CHECK(k == 0 || memcmp(a.best.data(), b.best.data(), (size_t)k * sizeof(int)) == 0,
          "%s: different best teams", label);
    return failures == before;
}

/* The GPU run against the scalar run (and the AVX2 run when built). */
static bool matches_cpu(const Instance &in, SaSettings s, const char *label,
                        const SaCudaOptions *options = nullptr)
{
    if (s.trace_steps == 0) {
        const long long steps = (long long)s.sweeps * in.n;
        s.trace_steps = (int)(steps < 2000000 ? steps : 2000000);
    }
    const SaProblem p = in.problem();
    const Run scalar = run_cpu(sa_scalar_solve, p, s);
    const Run gpu = run_gpu(p, s, options);
    bool ok = same(scalar, gpu, in.k, s, label);
#ifdef SA_TEST_HAVE_AVX2
    if (sa_avx2_supported()) {
        const Run avx2 = run_cpu(sa_avx2_solve, p, s);
        const std::string with = std::string(label) + " [avx2 vs cuda]";
        ok = same(avx2, gpu, in.k, s, with.c_str()) && ok;
    }
#endif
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
    const Run r = run_gpu(in.problem(), s);
    CHECK(r.status == SA_OK, "solve failed");
    CHECK(r.result.accepts == r.result.proposals, "accepted %lld of %lld sideways moves",
          r.result.accepts, r.result.proposals);
}

static void test_toy_example()
{
    printf("toy example\n");
    const float w[4] = {0.9f, 0.8f, 0.6f, 0.5f};
    const float P[16] = {0.0f, 0.9f, 0.15f, 0.0f, 0.9f, 0.0f, 0.2f, 0.1f,
                         0.15f, 0.2f, 0.0f, 0.0f, 0.0f, 0.1f, 0.0f, 0.0f};
    const SaProblem p = {4, 2, 1.0, w, P};
    const Run r = run_gpu(p, default_settings());
    CHECK(r.status == SA_OK, "status: %s", sa_status_message(r.status));
    CHECK(std::fabs(r.result.e_best - (-1.4)) < 1e-3, "energy %f", r.result.e_best);
    CHECK((r.best[0] == 0 && r.best[1] == 3) || (r.best[0] == 3 && r.best[1] == 0), "team {%d,%d}",
          r.best[0], r.best[1]);
    printf("  best {%d,%d}  E=%.4f  accepts=%lld/%lld\n", r.best[0], r.best[1], r.result.e_best,
           r.result.accepts, r.result.proposals);
}

static void test_matches_scalar_and_avx2()
{
#ifdef SA_TEST_HAVE_AVX2
    printf("same decisions as scalar and AVX2 (T7)\n");
#else
    printf("same decisions as scalar (T7; AVX2 not built)\n");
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
            passed += matches_cpu(in, s, label);
            total++;
        }
    }
    printf("  %d of %d configurations identical\n", passed, total);
}

/* One thread per chain, 256 threads per block: chain counts on both sides of a warp and
   a block boundary, which also exercises the interleaved chain-state layout. */
static void test_chain_counts()
{
    printf("chain counts across warp and block boundaries\n");
    const int counts[] = {1, 31, 32, 33, 255, 256, 257, 700};
    int passed = 0;
    for (int chains : counts) {
        const Instance in = random_instance(50, 6, 1.0);
        SaSettings s = default_settings();
        s.chains = chains;
        s.sweeps = 40;
        char label[64];
        snprintf(label, sizeof label, "chains=%d", chains);
        passed += matches_cpu(in, s, label);
    }
    printf("  %d of %d chain counts identical\n", passed, (int)(sizeof counts / sizeof counts[0]));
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
    for (long long cap : caps) {
        SaCudaOptions options;
        options.max_steps_per_launch = cap;
        options.target_launch_seconds = 1.0; /* let the cap decide */
        SaCudaStats stats;
        const Run gpu = run_gpu(in.problem(), s, &options, &stats);
        char label[64];
        snprintf(label, sizeof label, "max %lld steps per launch (%d launches)", cap, stats.launches);
        same(scalar, gpu, in.k, s, label);
        const long long total = (long long)s.sweeps * in.n;
        CHECK(cap >= total || stats.launches >= total / cap, "%s: too few launches", label);
    }
}

/* Hundreds of thousands of accepts: many every-1000-accepts refreshes, across launches. */
static void test_long_runs()
{
    printf("long runs, many refreshes, same decisions\n");
    SaSettings s = default_settings();
    s.chains = 4;
    s.sweeps = 3000;
    matches_cpu(random_instance(40, 6, 1.0), s, "n=40 k=6 long");
    s.sweeps = 400;
    s.t0 = 4.0;
    s.t1 = 0.5;
    matches_cpu(random_instance(300, 20, 1.0), s, "n=300 k=20 hot");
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
    SaCudaStats stats;
    const SaProblem p = in.problem();
    const Run scalar = run_cpu(sa_scalar_solve, p, s);
    const Run gpu = run_gpu(p, s, nullptr, &stats);
    const bool ok = same(scalar, gpu, in.k, s, "T7 scalar vs cuda");
#ifdef SA_TEST_HAVE_AVX2
    if (sa_avx2_supported()) {
        const Run avx2 = run_cpu(sa_avx2_solve, p, s);
        same(avx2, gpu, in.k, s, "T7 avx2 vs cuda");
    }
#endif
    printf("  %s: %lld accepts in 64,000,000 proposals, %d launches, GPU kernel %.2f s\n",
           ok ? "identical" : "DIFFERENT", gpu.result.accepts, stats.launches, stats.t_kernel);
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
        const Run b = run_gpu(p, s);
        char label[64];
        snprintf(label, sizeof label, "edge n=%d k=%d", p.n, p.k);
        same(a, b, p.k, s, label);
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
        SaResult ra = {best, 0, 0, 0}, rb = {best, 0, 0, 0};
        const SaStatus expect = sa_scalar_solve(&b.p, &b.s, &ra, nullptr);
        const SaStatus got = sa_cuda_solve(&b.p, &b.s, &rb, nullptr);
        CHECK(expect != SA_OK && got == expect, "%s: scalar %d, cuda %d", b.what, expect, got);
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
    try {
        test_philox_on_gpu();
        test_sideways_moves_accepted();
        test_toy_example();
        test_matches_scalar_and_avx2();
        test_chain_counts();
        test_launch_splitting();
        test_long_runs();
        test_t7_million_decisions();
        test_edge_cases();
    } catch (const std::exception &e) {
        printf("  FAIL: exception: %s\n", e.what());
        failures++;
    }
    if (failures == 0) {
        printf("\nall checks passed\n");
        return 0;
    }
    printf("\n%d check(s) failed\n", failures);
    return 1;
}
