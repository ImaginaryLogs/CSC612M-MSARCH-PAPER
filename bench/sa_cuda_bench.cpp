/*
 * sa_cuda_bench.cpp -- times CUDA simulated annealing v1 (a thread per chain) and v2 (a
 * warp per chain) against each other and the CPU annealers.
 *
 *   sa_cuda_bench [--quick] [--repeats R] [--k K] [--n N,N,...] [--chains C,C,...]
 *                 [--lane0] [--per-block C] [--csv FILE]
 *
 * For each n, the CPU backends (scalar, and AVX2 when built) run a few chains on one
 * thread; their throughput does not depend on the number of chains, since they run one
 * chain after another. v1 and v2 run R chains at once, for a range of R. --lane0 adds v2
 * with lane 0 deciding (v2_speculate off); --per-block sets v2's chains per block. Every
 * run uses the same synthetic instance, schedule (T0 = 2 -> T1 = 0.02, lambda = 1) and
 * proposals per chain. Rates are end to end (the whole solve call, as Python sees it);
 * the CSV also has the GPU kernel time. At 64 chains each GPU kernel's result is checked
 * against the CPU's (same decisions, so the same answer).
 */
#include "sa_cuda.hpp"
#ifdef SA_BENCH_HAVE_AVX2 /* Windows x64 only, like the AVX2 backend */
#include "sa_avx2.h"
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <string>
#include <vector>

static uint64_t rng_state = 88172645463325252ULL;
static double next_uniform()
{
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 7;
    rng_state ^= rng_state << 17;
    return (double)(rng_state >> 11) / 9007199254740992.0;
}

struct Instance {
    std::vector<float> w, P;
};

static Instance random_instance(int n)
{
    Instance in{std::vector<float>(n), std::vector<float>((size_t)n * n, 0.0f)};
    for (int i = 0; i < n; i++) in.w[i] = (float)(0.1 + 0.9 * next_uniform());
    for (int i = 0; i < n; i++)
        for (int j = i + 1; j < n; j++)
            in.P[(size_t)i * n + j] = in.P[(size_t)j * n + i] = (float)next_uniform();
    return in;
}

enum class Kind { Scalar, Avx2, V1, V2, V2Lane0 };

struct Outcome {
    double wall = 1e300;   /* best end-to-end seconds */
    double kernel = 1e300; /* best GPU kernel seconds */
    std::vector<int> best;
    SaResult result{};
    SaCudaStats stats;
};

static int per_block_option = 0;

static SaStatus solve_once(Kind kind, const SaProblem &p, const SaSettings &s, SaResult &r,
                           SaCudaStats &stats)
{
    SaCudaOptions options;
    options.v2_chains_per_block = per_block_option;
    switch (kind) {
    case Kind::Scalar: return sa_scalar_solve(&p, &s, &r, nullptr);
#ifdef SA_BENCH_HAVE_AVX2
    case Kind::Avx2: return sa_avx2_solve(&p, &s, &r, nullptr);
#else
    case Kind::Avx2: return SA_ERR_UNSUPPORTED_CPU;
#endif
    case Kind::V1: return sa_cuda_solve(&p, &s, &r, nullptr, &options, &stats);
    case Kind::V2: return sa_cuda_v2_solve(&p, &s, &r, nullptr, &options, &stats);
    case Kind::V2Lane0:
        options.v2_speculate = false;
        return sa_cuda_v2_solve(&p, &s, &r, nullptr, &options, &stats);
    }
    return SA_ERR_BAD_ARGUMENT;
}

static Outcome time_solve(Kind kind, const SaProblem &p, const SaSettings &s, int repeats)
{
    Outcome o;
    o.best.assign(p.k + 1, 0);
    for (int rep = 0; rep < repeats; rep++) {
        o.result.best = o.best.data();
        SaCudaStats stats;
        const auto t0 = std::chrono::steady_clock::now();
        const SaStatus status = solve_once(kind, p, s, o.result, stats);
        const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (status != SA_OK) {
            fprintf(stderr, "solve failed: %s\n", sa_status_message(status));
            exit(1);
        }
        o.wall = std::min(o.wall, wall);
        o.kernel = std::min(o.kernel, stats.t_kernel);
        o.stats = stats;
    }
    return o;
}

static double rate_of(const Outcome &o) { return (double)o.result.proposals / o.wall; }

static bool same_answer(const Outcome &a, const Outcome &b, int k)
{
    return a.result.e_best == b.result.e_best && a.result.accepts == b.result.accepts &&
           a.result.proposals == b.result.proposals &&
           memcmp(a.best.data(), b.best.data(), k * sizeof(int)) == 0;
}

/* "256,4096" -> {256, 4096}; ignores entries that are not positive. */
static std::vector<int> parse_list(const char *text)
{
    std::vector<int> values;
    for (const char *p = text; *p != '\0';) {
        char *end = nullptr;
        const long v = strtol(p, &end, 10);
        if (end == p) break;
        if (v > 0) values.push_back((int)v);
        p = (*end == ',') ? end + 1 : end;
    }
    return values;
}

static void write_csv(FILE *csv, int n, int k, const char *name, int chains, const Outcome &o, bool gpu)
{
    if (!csv) return;
    fprintf(csv, "%d,%d,%s,%d,%lld,%.6f,", n, k, name, chains, o.result.proposals, o.wall);
    if (gpu) fprintf(csv, "%.6f", o.kernel);
    fprintf(csv, ",%.3f,", rate_of(o) / 1e6);
    if (gpu) fprintf(csv, "%d,%d", o.stats.launches, o.stats.chains_per_block);
    fprintf(csv, "\n");
}

static int run(int argc, char **argv)
{
    bool quick = false, lane0 = false;
    int repeats = 3;
    int k = 5;
    const char *csv_path = nullptr;
    std::vector<int> size_list, chain_list;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--quick")) quick = true;
        else if (!strcmp(argv[i], "--lane0")) lane0 = true;
        else if (!strcmp(argv[i], "--per-block") && i + 1 < argc) per_block_option = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--repeats") && i + 1 < argc) repeats = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--k") && i + 1 < argc) k = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--n") && i + 1 < argc) size_list = parse_list(argv[++i]);
        else if (!strcmp(argv[i], "--chains") && i + 1 < argc) chain_list = parse_list(argv[++i]);
        else if (!strcmp(argv[i], "--csv") && i + 1 < argc) csv_path = argv[++i];
        else {
            fprintf(stderr,
                    "usage: %s [--quick] [--repeats R] [--k K] [--n N,..] [--chains C,..] [--lane0] "
                    "[--per-block C] [--csv FILE]\n",
                    argv[0]);
            return 2;
        }
    }
    const std::string device = sa_cuda_device_name();
    if (device.empty()) {
        fprintf(stderr, "no CUDA device\n");
        return 1;
    }
#ifdef SA_BENCH_HAVE_AVX2
    /* Keep the CPU timings on one fast core (the first logical processor is a P-core on
       the hybrid CPUs this was measured on). */
    SetThreadAffinityMask(GetCurrentThread(), 1);
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
    const bool have_avx2 = sa_avx2_supported() != 0;
#else
    const bool have_avx2 = false;
#endif
    const Kind cpu_kind = have_avx2 ? Kind::Avx2 : Kind::Scalar;
    const char *cpu_name = have_avx2 ? "AVX2" : "scalar";

    FILE *csv = nullptr;
    if (csv_path != nullptr && (csv = fopen(csv_path, "w")) == nullptr) {
        fprintf(stderr, "cannot write %s\n", csv_path);
        return 1;
    }
    if (csv) fprintf(csv, "n,k,backend,chains,proposals,wall_s,kernel_s,msteps_per_s,launches,chains_per_block\n");

    printf("# CUDA SA v1 (thread per chain) vs v2 (warp per chain) vs CPU annealing\n\n");
    printf("device: %s; k=%d, T0=2 -> T1=0.02, lambda=1, best of %d, end-to-end rates\n",
           device.c_str(), k, repeats);

    const std::vector<int> sizes = !size_list.empty() ? size_list
                                   : quick ? std::vector<int>{256, 2048}
                                           : std::vector<int>{64, 256, 1024, 2048};
    const std::vector<int> chain_counts = !chain_list.empty() ? chain_list
                                          : quick ? std::vector<int>{1, 256, 4096}
                                                  : std::vector<int>{1, 64, 512, 4096, 16384};
    const long long steps_per_chain = quick ? 12800 : 25600;
    const int v2_max_n = sa_cuda_v2_max_n();

    for (int n : sizes) {
        const Instance in = random_instance(n);
        const SaProblem p = {n, k, 1.0, in.w.data(), in.P.data()};
        SaSettings s;
        s.seed = 2026;
        s.sweeps = (int)std::max<long long>(20, steps_per_chain / n);
        s.t0 = 2.0;
        s.t1 = 0.02;
        s.trace_steps = 0;
        const bool v2_fits = n <= v2_max_n;

        std::vector<std::pair<Kind, const char *>> gpus = {{Kind::V1, "v1"}};
        if (v2_fits) gpus.push_back({Kind::V2, "v2"});
        if (v2_fits && lane0) gpus.push_back({Kind::V2Lane0, "v2 lane-0"});

        /* Warm up: CUDA context, kernel load. */
        s.chains = 64;
        for (const auto &g : gpus) time_solve(g.first, p, s, 1);

        s.chains = 8;
        const Outcome scalar = time_solve(Kind::Scalar, p, s, repeats);
        write_csv(csv, n, k, "scalar", 8, scalar, false);
        Outcome cpu = scalar;
        if (have_avx2) {
            cpu = time_solve(Kind::Avx2, p, s, repeats);
            write_csv(csv, n, k, "avx2", 8, cpu, false);
        }
        s.chains = 1;
        const Outcome one_cpu = time_solve(cpu_kind, p, s, repeats);

        printf("\n## n = %d  (%d sweeps, %lld proposals per chain)\n\n", n, s.sweeps,
               (long long)s.sweeps * n);
        printf("CPU, one thread: scalar %.1f Msteps/s", rate_of(scalar) / 1e6);
        if (have_avx2) printf(", AVX2 %.1f Msteps/s", rate_of(cpu) / 1e6);
        printf(".\nOne chain, end to end: %s %.3f ms", cpu_name, 1e3 * one_cpu.wall);
        for (const auto &g : gpus) {
            const Outcome one = time_solve(g.first, p, s, repeats);
            printf(", %s %.3f ms", g.second, 1e3 * one.wall);
        }
        printf(".\n");

        /* Same decisions at 64 chains. */
        s.chains = 64;
        const Outcome reference = time_solve(cpu_kind, p, s, 1);
        printf("At 64 chains vs %s:", cpu_name);
        for (const auto &g : gpus) {
            const Outcome o = time_solve(g.first, p, s, 1);
            printf(" %s %s", g.second, same_answer(o, reference, k) ? "same answer" : "DIFFERENT ANSWER");
            if (o.stats.chains_per_block) printf(" (%d chains per block)", o.stats.chains_per_block);
        }
        printf("\n");
        if (!v2_fits) printf("v2 skipped: n is above its shared-memory limit (%d)\n", v2_max_n);

        printf("\n| chains |");
        for (const auto &g : gpus) printf(" %s Msteps/s |", g.second);
        if (v2_fits) printf(" v2 / v1 |");
        printf(" best CUDA vs %s |\n|---:|", cpu_name);
        for (size_t c = 0; c < gpus.size() + (v2_fits ? 1 : 0) + 1; c++) printf("---:|");
        printf("\n");
        for (int chains : chain_counts) {
            s.chains = chains;
            printf("| %d |", chains);
            double v1 = 0, v2 = 0, best = 0;
            for (const auto &g : gpus) {
                const Outcome o = time_solve(g.first, p, s, repeats);
                const double rate = rate_of(o);
                if (g.first == Kind::V1) v1 = rate;
                if (g.first == Kind::V2) v2 = rate;
                best = std::max(best, rate);
                printf(" %.1f |", rate / 1e6);
                fflush(stdout);
                write_csv(csv, n, k, g.second, chains, o, true);
            }
            if (v2_fits) printf(" %.2fx |", v2 / v1);
            printf(" %.2fx |\n", best / rate_of(cpu));
            fflush(stdout);
        }
    }
    if (csv) fclose(csv);
    return 0;
}

int main(int argc, char **argv)
{
    try {
        return run(argc, argv);
    } catch (const std::exception &e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
