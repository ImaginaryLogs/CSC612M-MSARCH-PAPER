/*
 * sa_cuda_bench.cpp -- times CUDA simulated annealing v1 (a thread per chain) and v2 (a
 * warp per chain) against each other and the CPU annealers.
 *
 *   sa_cuda_bench [--quick] [--repeats R] [--k K] [--n N,N,...] [--chains C,C,...]
 *                 [--lane0] [--per-block C] [--csv FILE]
 *   sa_cuda_bench --single v1|v2|lane0 --n N --chains C [--sweeps S] [--launch-steps X]
 *                 [--k K] [--per-block C]
 *   sa_cuda_bench --decisions --n N --chains C [--sweeps S] [--k K]
 *
 * --single runs one solve of one GPU kernel and nothing else, for a profiler
 * (scripts/profile_cuda.ps1). Launches size themselves as in a normal run; with
 * --launch-steps X they grow 16, 64, 256, ... and stay at X proposals per chain, so a
 * given launch number always covers the same steps.
 * --decisions runs v1 once with every decision recorded and works out, for each quarter of
 * the run, the accept rate, how many of a v1 warp's 32 lanes work when it runs the g
 * update, and how many proposals one speculative v2 pass decides. These are counts from
 * the decisions themselves (every backend makes the same ones), not profiler readings.
 *
 * For each n, the CPU backends (scalar, and AVX2 when built) run on one thread, one chain
 * after another. Each solve first builds lambda*P once (O(n^2): about 30 ms at n = 2048,
 * 0.5 s at 8192), so a CPU rate does depend on the number of chains. The CPU time is a
 * fixed setup plus the same time per chain, so it is timed at 8 and 64 chains and the
 * rate given is the one with many chains (setup spread thin), which is what to compare
 * with the GPU's best over many chains. v1 and v2 run R chains at once, for a range of R. --lane0 adds v2
 * with lane 0 deciding (v2_speculate off); --per-block sets v2's chains per block. Every
 * run uses the same synthetic instance, schedule (T0 = 2 -> T1 = 0.02, lambda = 1) and
 * proposals per chain. Rates are end to end (the whole solve call, as Python sees it);
 * the CSV also has the GPU kernel time. At 64 chains each GPU kernel's result is checked
 * against the CPU's (same decisions, so the same answer).
 */
#include "sa_cuda.hpp"
#ifdef SA_BENCH_HAVE_AVX2
#include "sa_avx2.h"
#endif
#ifdef _WIN32
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <sched.h> /* sched_setaffinity (g++ defines _GNU_SOURCE) */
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

/* A CPU backend's setup time per solve and its rate with many chains. */
struct CpuRate {
    double setup = 0; /* seconds: the part of a solve that does not grow with chains */
    double many = 0;  /* proposals per second with the setup spread over many chains */
};

/* Fits time = setup + chains * chain_time from solves with 8 and 64 chains. */
static CpuRate cpu_rate(Kind kind, const char *name, const SaProblem &p, SaSettings s, int repeats,
                        long long per_chain, FILE *csv)
{
    s.chains = 8;
    const Outcome few = time_solve(kind, p, s, repeats);
    write_csv(csv, p.n, p.k, name, 8, few, false);
    s.chains = 64;
    const Outcome more = time_solve(kind, p, s, repeats);
    write_csv(csv, p.n, p.k, name, 64, more, false);
    const double chain_time = (more.wall - few.wall) / (64 - 8);
    CpuRate rate;
    rate.setup = std::max(0.0, few.wall - 8 * chain_time);
    rate.many = chain_time > 0 ? (double)per_chain / chain_time : rate_of(more);
    return rate;
}

/* The settings every mode shares: the schedule and, unless --sweeps is given, enough
   sweeps for steps_per_chain proposals per chain. */
static SaSettings make_settings(int n, long long steps_per_chain, int sweeps_option)
{
    SaSettings s;
    s.seed = 2026;
    s.chains = 1;
    s.sweeps = sweeps_option > 0 ? sweeps_option : (int)std::max<long long>(20, steps_per_chain / n);
    s.t0 = 2.0;
    s.t1 = 0.02;
    s.trace_steps = 0;
    return s;
}

/* --single: one solve of one GPU kernel, nothing else on the GPU. */
static int run_single(const std::string &backend, int n, int k, int chains, int sweeps,
                      long long launch_steps)
{
    SaCudaOptions options;
    options.v2_chains_per_block = per_block_option;
    options.v2_speculate = backend != "lane0";
    if (launch_steps > 0) { /* a fixed size: launches only grow, up to the cap */
        options.max_steps_per_launch = launch_steps;
        options.target_launch_seconds = 1e9;
    }
    const Instance in = random_instance(n);
    const SaProblem p = {n, k, 1.0, in.w.data(), in.P.data()};
    SaSettings s = make_settings(n, 25600, sweeps);
    s.chains = chains;
    std::vector<int> best(k + 1, 0);
    SaResult r{};
    r.best = best.data();
    SaCudaStats stats;
    const auto t0 = std::chrono::steady_clock::now();
    const SaStatus status = backend == "v1" ? sa_cuda_solve(&p, &s, &r, nullptr, &options, &stats)
                                            : sa_cuda_v2_solve(&p, &s, &r, nullptr, &options, &stats);
    const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (status != SA_OK) {
        fprintf(stderr, "solve failed: %s\n", sa_status_message(status));
        return 1;
    }
    /* Global memory the g updates read and write: two rows of lambda*P per accepted swap,
       and g itself when it is in global memory (v1 always; v2 only for a very large n). */
    const double row_bytes = 4.0 * ((n + 3) / 4 * 4);
    const double update_bytes = (double)r.accepts * row_bytes * (stats.g_in_shared ? 2 : 4);
    printf("single backend=%s n=%d k=%d chains=%d sweeps=%d proposals=%lld accepts=%lld "
           "accept_rate=%.4f kernel_s=%.6f wall_s=%.6f msteps_per_s_kernel=%.1f "
           "update_global_gb_per_s=%.1f launches=%d blocks=%d chains_per_block=%d "
           "shared_bytes_per_block=%zu g_in_shared=%d\n",
           backend.c_str(), n, k, chains, s.sweeps, r.proposals, r.accepts,
           (double)r.accepts / (double)r.proposals, stats.t_kernel, wall,
           (double)r.proposals / stats.t_kernel / 1e6, update_bytes / stats.t_kernel / 1e9,
           stats.launches, stats.blocks, stats.chains_per_block, stats.shared_bytes_per_block,
           (int)stats.g_in_shared);
    return 0;
}

/* --decisions: what the accept/reject sequence means for the two kernels' warps. */
static int run_decisions(int n, int k, int chains, int sweeps)
{
    const Instance in = random_instance(n);
    const SaProblem p = {n, k, 1.0, in.w.data(), in.P.data()};
    SaSettings s = make_settings(n, 25600, sweeps);
    s.chains = chains;
    const long long total = (long long)s.sweeps * n; /* proposals per chain */
    s.trace_steps = total;
    std::vector<uint8_t> trace((size_t)chains * (size_t)total);
    std::vector<int> best(k + 1, 0);
    SaResult r{};
    r.best = best.data();
    const SaStatus status = sa_cuda_solve(&p, &s, &r, trace.data());
    if (status != SA_OK) {
        fprintf(stderr, "solve failed: %s\n", sa_status_message(status));
        return 1;
    }

    struct Phase {
        long long proposals = 0, accepts = 0;
        long long warp_steps = 0, update_steps = 0, lanes_available = 0, lanes_updating = 0;
        long long passes = 0, decided = 0;
    };
    const int kPhases = 4;
    Phase phases[kPhases + 1]; /* the last one is the whole run */
    auto phase_of = [&](long long step) { return (int)(step * kPhases / total); };

    /* v1: threads 32w .. 32w+31 are one warp, running chains 32w .. 32w+31 in step. */
    for (int first = 0; first < chains; first += 32) {
        const int lanes = std::min(32, chains - first);
        for (long long step = 0; step < total; step++) {
            int accepted = 0;
            for (int lane = 0; lane < lanes; lane++) accepted += trace[(size_t)(first + lane) * total + step];
            for (Phase *ph : {&phases[phase_of(step)], &phases[kPhases]}) {
                ph->proposals += lanes;
                ph->accepts += accepted;
                ph->warp_steps++;
                if (accepted > 0) {
                    ph->update_steps++;
                    ph->lanes_updating += accepted;
                    ph->lanes_available += 32;
                }
            }
        }
    }
    /* Speculative v2: a pass judges up to 32 proposals, stops at the sweep's end, and
       decides everything up to its first accept (launch boundaries, which can shorten a
       pass, are not counted). */
    for (int c = 0; c < chains; c++) {
        const uint8_t *t = trace.data() + (size_t)c * total;
        for (long long step = 0; step < total;) {
            const long long count = std::min<long long>(32, n - step % n);
            long long advanced = count;
            for (long long x = 0; x < count; x++) {
                if (t[step + x]) {
                    advanced = x + 1;
                    break;
                }
            }
            for (Phase *ph : {&phases[phase_of(step)], &phases[kPhases]}) {
                ph->passes++;
                ph->decided += advanced;
            }
            step += advanced;
        }
    }

    printf("decisions n=%d k=%d chains=%d sweeps=%d\n\n", n, k, chains, s.sweeps);
    printf("| part of the run | accept rate | v1: steps where a warp runs the update | "
           "v1: of its 32 lanes, updating | v2: proposals decided per pass |\n");
    printf("|---|---:|---:|---:|---:|\n");
    const char *names[kPhases + 1] = {"1st quarter", "2nd quarter", "3rd quarter", "4th quarter", "whole run"};
    for (int x = 0; x <= kPhases; x++) {
        const Phase &ph = phases[x];
        printf("| %s | %.1f%% | %.1f%% | %.1f | %.1f |\n", names[x], 100.0 * ph.accepts / ph.proposals,
               100.0 * ph.update_steps / ph.warp_steps,
               ph.update_steps ? 32.0 * ph.lanes_updating / ph.lanes_available : 0.0,
               ph.passes ? (double)ph.decided / ph.passes : 0.0);
    }
    return 0;
}

static int run(int argc, char **argv)
{
    bool quick = false, lane0 = false, decisions = false;
    int repeats = 3;
    int k = 5;
    int sweeps_option = 0;
    long long launch_steps = 0;
    std::string single;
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
        else if (!strcmp(argv[i], "--single") && i + 1 < argc) single = argv[++i];
        else if (!strcmp(argv[i], "--decisions")) decisions = true;
        else if (!strcmp(argv[i], "--sweeps") && i + 1 < argc) sweeps_option = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--launch-steps") && i + 1 < argc) launch_steps = atoll(argv[++i]);
        else {
            fprintf(stderr,
                    "usage: %s [--quick] [--repeats R] [--k K] [--n N,..] [--chains C,..] [--lane0] "
                    "[--per-block C] [--csv FILE]\n"
                    "       %s --single v1|v2|lane0 --n N --chains C [--sweeps S] [--launch-steps X]\n"
                    "       %s --decisions --n N --chains C [--sweeps S]\n",
                    argv[0], argv[0], argv[0]);
            return 2;
        }
    }
    const std::string device = sa_cuda_device_name();
    if (device.empty()) {
        fprintf(stderr, "no CUDA device\n");
        return 1;
    }
    if (!single.empty() || decisions) {
        if (!single.empty() && single != "v1" && single != "v2" && single != "lane0") {
            fprintf(stderr, "--single takes v1, v2 or lane0\n");
            return 2;
        }
        if (size_list.size() != 1 || chain_list.size() != 1 || k < 1 || k >= size_list[0]) {
            fprintf(stderr, "--single and --decisions need one --n, one --chains and 0 < k < n\n");
            return 2;
        }
        return decisions ? run_decisions(size_list[0], k, chain_list[0], sweeps_option)
                         : run_single(single, size_list[0], k, chain_list[0], sweeps_option, launch_steps);
    }
    /* Keep the CPU timings on one core: logical processor 0, a P-core on the hybrid CPUs
       this was measured on under Windows. (Under WSL it is a virtual CPU, and Windows
       decides which core runs it.) */
#ifdef _WIN32
    SetThreadAffinityMask(GetCurrentThread(), 1);
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
#else
    cpu_set_t one;
    CPU_ZERO(&one);
    CPU_SET(0, &one);
    sched_setaffinity(0, sizeof one, &one);
#endif
#ifdef SA_BENCH_HAVE_AVX2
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

        const long long per_chain = (long long)s.sweeps * n;
        /* time(R chains) = setup + R * chain_time: fitted from 8 and 64 chains. */
        const CpuRate scalar = cpu_rate(Kind::Scalar, "scalar", p, s, repeats, per_chain, csv);
        CpuRate cpu = scalar;
        if (have_avx2) cpu = cpu_rate(Kind::Avx2, "avx2", p, s, repeats, per_chain, csv);
        s.chains = 1;
        const Outcome one_cpu = time_solve(cpu_kind, p, s, repeats);

        printf("\n## n = %d  (%d sweeps, %lld proposals per chain)\n\n", n, s.sweeps, per_chain);
        printf("CPU, one thread, many chains: scalar %.1f Msteps/s (setup %.1f ms per solve)",
               scalar.many / 1e6, 1e3 * scalar.setup);
        if (have_avx2) printf(", AVX2 %.1f Msteps/s (setup %.1f ms)", cpu.many / 1e6, 1e3 * cpu.setup);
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
            printf(" %.2fx |\n", best / cpu.many);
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
