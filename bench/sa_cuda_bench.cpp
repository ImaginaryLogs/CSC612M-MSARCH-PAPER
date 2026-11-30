/*
 * sa_cuda_bench.cpp -- standalone timing driver for the GPU simulated annealing, and the
 * target that scripts/profile_nsight.sh runs under Nsight Systems and Nsight Compute
 * (no Python in the profile, so the timeline shows only this program's CUDA work).
 *
 *   sa_cuda_bench [--version 1|2|both] [--n N] [--k K] [--chains R] [--sweeps S]
 *                 [--t0 T0] [--t1 T1] [--seed SEED] [--repeat N] [--scalar]
 *
 * Prints one CSV row per run: version, n, k, chains, sweeps, h2d/kernel/d2h seconds,
 * million proposals per second, accept rate, best energy. --scalar adds the scalar CPU
 * backend's time for the same run (slow for many chains). The instance is random with a
 * fixed seed: w in (0.1, 1], P in [0, 1], like bench/sa_bench.c.
 */
#include "sa_cuda.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

uint64_t rng = 0x243F6A8885A308D3ULL;
float uniform01() {
    rng ^= rng << 13;
    rng ^= rng >> 7;
    rng ^= rng << 17;
    return static_cast<float>((rng >> 40) * (1.0 / 16777216.0));
}

}  // namespace

int main(int argc, char** argv) {
    int n = 1024, k = 5, chains = 4096, sweeps = 100, repeat = 3;
    double t0 = 2.0, t1 = 0.02;
    uint64_t seed = 1;
    std::string version = "both";
    bool with_scalar = false;
    for (int a = 1; a < argc; ++a) {
        const std::string arg = argv[a];
        auto next = [&]() -> const char* {
            if (a + 1 >= argc) {
                std::fprintf(stderr, "missing value after %s\n", arg.c_str());
                std::exit(2);
            }
            return argv[++a];
        };
        if (arg == "--n") n = std::atoi(next());
        else if (arg == "--k") k = std::atoi(next());
        else if (arg == "--chains") chains = std::atoi(next());
        else if (arg == "--sweeps") sweeps = std::atoi(next());
        else if (arg == "--t0") t0 = std::atof(next());
        else if (arg == "--t1") t1 = std::atof(next());
        else if (arg == "--seed") seed = std::strtoull(next(), nullptr, 10);
        else if (arg == "--repeat") repeat = std::atoi(next());
        else if (arg == "--version") version = next();
        else if (arg == "--scalar") with_scalar = true;
        else {
            std::fprintf(stderr, "unknown option %s (see the comment at the top of bench/sa_cuda_bench.cpp)\n",
                         arg.c_str());
            return 2;
        }
    }

    std::vector<float> w(n), P(static_cast<size_t>(n) * n, 0.0f);
    for (int i = 0; i < n; ++i) w[i] = 0.1f + 0.9f * uniform01();
    for (int i = 0; i < n; ++i)
        for (int j = i + 1; j < n; ++j) P[static_cast<size_t>(i) * n + j] = P[static_cast<size_t>(j) * n + i] = uniform01();
    SaProblem problem{n, k, 1.0, w.data(), P.data()};
    SaSettings settings{seed, chains, sweeps, t0, t1, 0};
    std::vector<int> best(k > 0 ? k : 1);

    std::printf("platform,version,n,k,chains,sweeps,t_h2d,t_kernel,t_d2h,mprops_per_s,accept_rate,e_best,device\n");
    std::vector<int> versions;
    if (version == "1" || version == "both") versions.push_back(1);
    if (version == "2" || version == "both") versions.push_back(2);
    for (int v : versions) {
        for (int r = 0; r < repeat; ++r) {
            SaResult res{};
            res.best = best.data();
            const SaStatus st = sa_cuda_solve(&problem, &settings, &res, nullptr,
                                              v == 1 ? SA_CUDA_THREAD_PER_CHAIN : SA_CUDA_WARP_PER_CHAIN);
            if (st != SA_OK) {
                std::fprintf(stderr, "v%d failed: %s %s\n", v, sa_status_message(st), sa_cuda_last_error());
                return 1;
            }
            SaCudaTiming t{};
            sa_cuda_last_timing(&t);
            std::printf("%s,%d,%d,%d,%d,%d,%.6g,%.6g,%.6g,%.4g,%.4f,%.9g,%s\n", v == 1 ? "cuda" : "cuda_warp", v, n,
                        k, chains, sweeps, t.t_h2d, t.t_kernel, t.t_d2h, res.proposals / t.t_kernel / 1e6,
                        static_cast<double>(res.accepts) / static_cast<double>(res.proposals ? res.proposals : 1),
                        res.e_best, t.device);
        }
    }
    if (with_scalar) {
        SaResult res{};
        res.best = best.data();
        const auto start = std::chrono::steady_clock::now();
        const SaStatus st = sa_scalar_solve(&problem, &settings, &res, nullptr);
        const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        if (st != SA_OK) return 1;
        std::printf("scalar,0,%d,%d,%d,%d,0,%.6g,0,%.4g,%.4f,%.9g,cpu\n", n, k, chains, sweeps, secs,
                    res.proposals / secs / 1e6,
                    static_cast<double>(res.accepts) / static_cast<double>(res.proposals ? res.proposals : 1),
                    res.e_best);
    }
    return 0;
}
