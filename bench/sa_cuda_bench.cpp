/*
 * sa_cuda_bench.cpp -- times CUDA simulated annealing v1 against the CPU annealers.
 *
 *   sa_cuda_bench [--quick] [--repeats R] [--k K] [--n N,N,...] [--chains C,C,...]
 *                 [--csv FILE]
 *
 * For each n, the CPU backends (scalar, and AVX2 when built) run a few chains on one
 * thread; their throughput does not depend on the number of chains, since they run one
 * chain after another. CUDA runs R chains at once, one GPU thread each, for a range of R.
 * Every run uses the same synthetic instance, schedule (T0 = 2 -> T1 = 0.02, lambda = 1)
 * and proposals per chain. "end-to-end" is the whole solve call (host setup, copies and
 * kernels, as Python sees it); "kernel" is the GPU kernels alone. At R = 64 the CUDA
 * result is checked against the CPU's (same decisions, so the same answer).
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

struct Outcome {
    double wall = 1e300;   /* best end-to-end seconds */
    double kernel = 1e300; /* best GPU kernel seconds */
    std::vector<int> best;
    SaResult result{};
    SaCudaStats stats;
};

typedef SaStatus (*CpuSolve)(const SaProblem *, const SaSettings *, SaResult *, uint8_t *);

static Outcome time_solve(const SaProblem &p, const SaSettings &s, int repeats, CpuSolve cpu)
{
    Outcome o;
    o.best.assign(p.k + 1, 0);
    for (int r = 0; r < repeats; r++) {
        o.result.best = o.best.data();
        SaCudaStats stats;
        const auto t0 = std::chrono::steady_clock::now();
        const SaStatus status = cpu != nullptr
                                    ? cpu(&p, &s, &o.result, nullptr)
                                    : sa_cuda_solve(&p, &s, &o.result, nullptr, nullptr, &stats);
        const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (status != SA_OK) {
            fprintf(stderr, "solve failed: %s\n", sa_status_message(status));
            exit(1);
        }
        o.wall = std::min(o.wall, wall);
        if (cpu == nullptr) {
            o.kernel = std::min(o.kernel, stats.t_kernel);
            o.stats = stats;
        }
    }
    return o;
}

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

int main(int argc, char **argv)
{
    bool quick = false;
    int repeats = 3;
    int k = 5;
    const char *csv_path = nullptr;
    std::vector<int> size_list, chain_list;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--quick")) quick = true;
        else if (!strcmp(argv[i], "--repeats") && i + 1 < argc) repeats = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--k") && i + 1 < argc) k = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--n") && i + 1 < argc) size_list = parse_list(argv[++i]);
        else if (!strcmp(argv[i], "--chains") && i + 1 < argc) chain_list = parse_list(argv[++i]);
        else if (!strcmp(argv[i], "--csv") && i + 1 < argc) csv_path = argv[++i];
        else {
            fprintf(stderr,
                    "usage: %s [--quick] [--repeats R] [--k K] [--n N,..] [--chains C,..] [--csv FILE]\n",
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
#endif
    FILE *csv = nullptr;
    if (csv_path != nullptr && (csv = fopen(csv_path, "w")) == nullptr) {
        fprintf(stderr, "cannot write %s\n", csv_path);
        return 1;
    }
    if (csv) fprintf(csv, "n,k,backend,chains,proposals,wall_s,kernel_s,msteps_per_s,launches\n");

    printf("# CUDA SA v1 vs CPU annealing\n\n");
    printf("device: %s; k=%d, T0=2 -> T1=0.02, lambda=1, best of %d\n", device.c_str(), k, repeats);

    const std::vector<int> sizes = !size_list.empty() ? size_list
                                   : quick ? std::vector<int>{256, 2048}
                                         : std::vector<int>{64, 256, 1024, 2048};
    const std::vector<int> chain_counts = !chain_list.empty() ? chain_list
                                          : quick ? std::vector<int>{1, 256, 4096}
                                                : std::vector<int>{1, 64, 512, 4096, 16384};
    const long long steps_per_chain = quick ? 12800 : 25600;

    for (int n : sizes) {
        const Instance in = random_instance(n);
        const SaProblem p = {n, k, 1.0, in.w.data(), in.P.data()};
        SaSettings s;
        s.seed = 2026;
        s.sweeps = (int)std::max<long long>(20, steps_per_chain / n);
        s.t0 = 2.0;
        s.t1 = 0.02;
        s.trace_steps = 0;

        /* Warm up: CUDA context, kernel load. */
        s.chains = 64;
        time_solve(p, s, 1, nullptr);

        s.chains = 8;
        const Outcome scalar = time_solve(p, s, repeats, sa_scalar_solve);
        const double scalar_rate = (double)scalar.result.proposals / scalar.wall;
        double cpu_rate = scalar_rate;
        const char *cpu_name = "scalar";
#ifdef SA_BENCH_HAVE_AVX2
        Outcome avx2;
        if (sa_avx2_supported()) {
            avx2 = time_solve(p, s, repeats, sa_avx2_solve);
            cpu_rate = (double)avx2.result.proposals / avx2.wall;
            cpu_name = "AVX2";
        }
#endif
        s.chains = 1;
        const Outcome one_cpu = time_solve(p, s, repeats,
#ifdef SA_BENCH_HAVE_AVX2
                                           sa_avx2_supported() ? sa_avx2_solve : sa_scalar_solve);
#else
                                           sa_scalar_solve);
#endif

        /* Same decisions at 64 chains. */
        s.chains = 64;
        const Outcome gpu64 = time_solve(p, s, 1, nullptr);
        const Outcome ref64 = time_solve(p, s, 1,
#ifdef SA_BENCH_HAVE_AVX2
                                         sa_avx2_supported() ? sa_avx2_solve : sa_scalar_solve);
#else
                                         sa_scalar_solve);
#endif

        printf("\n## n = %d  (%d sweeps, %lld proposals per chain)\n\n", n, s.sweeps,
               (long long)s.sweeps * n);
        printf("CPU, one thread: scalar %.1f Msteps/s", scalar_rate / 1e6);
#ifdef SA_BENCH_HAVE_AVX2
        if (sa_avx2_supported()) printf(", AVX2 %.1f Msteps/s", cpu_rate / 1e6);
#endif
        printf(". One chain on the CPU (%s): %.3f ms.\n", cpu_name, 1e3 * one_cpu.wall);
        printf("CUDA vs %s at 64 chains: %s\n\n", cpu_name,
               same_answer(gpu64, ref64, k) ? "same answer" : "DIFFERENT ANSWER");
        printf("| chains | CUDA end-to-end ms | CUDA kernel ms | CUDA Msteps/s | vs %s (1 thread) "
               "| vs scalar (1 thread) | launches |\n", cpu_name);
        printf("|---:|---:|---:|---:|---:|---:|---:|\n");
        if (csv) {
            fprintf(csv, "%d,%d,scalar,8,%lld,%.6f,,%.3f,\n", n, k, scalar.result.proposals,
                    scalar.wall, scalar_rate / 1e6);
#ifdef SA_BENCH_HAVE_AVX2
            if (sa_avx2_supported())
                fprintf(csv, "%d,%d,avx2,8,%lld,%.6f,,%.3f,\n", n, k, avx2.result.proposals,
                        avx2.wall, cpu_rate / 1e6);
#endif
        }
        for (int chains : chain_counts) {
            s.chains = chains;
            const Outcome gpu = time_solve(p, s, repeats, nullptr);
            const double rate = (double)gpu.result.proposals / gpu.wall;
            printf("| %d | %.2f | %.2f | %.1f | %.2fx | %.2fx | %d |\n", chains, 1e3 * gpu.wall,
                   1e3 * gpu.kernel, rate / 1e6, rate / cpu_rate, rate / scalar_rate,
                   gpu.stats.launches);
            fflush(stdout);
            if (csv)
                fprintf(csv, "%d,%d,cuda,%d,%lld,%.6f,%.6f,%.3f,%d\n", n, k, chains,
                        gpu.result.proposals, gpu.wall, gpu.kernel, rate / 1e6, gpu.stats.launches);
        }
    }
    if (csv) fclose(csv);
    return 0;
}
