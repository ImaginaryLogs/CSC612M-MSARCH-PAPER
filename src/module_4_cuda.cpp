/**
 * @file module_4_cuda.cpp
 * @brief The `module_4_cuda` pybind11 extension: the CUDA backends, platforms "exact_cuda"
 *        (GPU brute force, src/exact_cuda.cu), "cuda" (simulated annealing v1, one thread
 *        per chain, src/sa_cuda.cu) and "cuda_v2" (v2, one warp per chain,
 *        src/sa_cuda_v2.cu).
 *
 * Both annealers go through the same adapter as the CPU ones (src/sa_binding.hpp), so they
 * take the same ModuleConfig, and for the same seed they make the same decisions as
 * "scalar" and "avx2".
 * @see docs/modules/exact-cuda.md, docs/modules/sa-cuda.md
 */
#include "exact_cuda.hpp"
#include "sa_binding.hpp"
#include "sa_cuda.hpp"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <chrono>
#include <stdexcept>
#include <string>

namespace py = pybind11;

namespace {

using FloatArray = py::array_t<float, py::array::c_style | py::array::forcecast>;

combo::Instance instance_from_py(const py::object& instance) {
    combo::Instance inst;
    inst.id = instance.attr("id").cast<std::string>();
    inst.n = instance.attr("n").cast<int>();
    inst.k = instance.attr("k").cast<int>();
    inst.lam = instance.attr("lam").cast<double>();
    FloatArray w(instance.attr("w"));
    FloatArray p(instance.attr("P"));
    if (w.ndim() != 1 || static_cast<int>(w.shape(0)) != inst.n)
        throw std::invalid_argument("instance.w must have shape (n,)");
    if (p.ndim() != 2 || static_cast<int>(p.shape(0)) != inst.n || static_cast<int>(p.shape(1)) != inst.n)
        throw std::invalid_argument("instance.P must have shape (n, n)");
    inst.w.assign(w.data(), w.data() + inst.n);
    inst.P.assign(p.data(), p.data() + static_cast<size_t>(inst.n) * inst.n);
    return inst;
}

/**
 * @brief exact_cuda: `chains`, if above 1, is the number of thread blocks (the default
 *        picks 16 per SM).
 */
py::dict solve_exact(const py::object& instance, const py::object& config) {
    const combo::Instance inst = instance_from_py(instance);
    const int chains = config.attr("chains").cast<int>();
    combo::Result res;
    {
        py::gil_scoped_release release;
        res = combo::solve_exact_cuda(inst, chains > 1 ? chains : 0);
    }
    py::dict out;
    out["best"] = res.best;
    out["e_solver"] = res.e_solver;
    out["ties"] = res.ties;
    out["t_kernel"] = res.t_kernel;
    out["t_h2d"] = res.t_h2d;
    out["t_d2h"] = res.t_d2h;
    out["proposals"] = res.proposals;
    out["accepts"] = res.accepts;
    py::dict extra;
    extra["launches"] = res.launches;
    extra["mem_host_bytes"] = res.mem_host_bytes;
    extra["mem_device_bytes"] = res.mem_device_bytes;
    extra["mem_device_driver_bytes"] = res.mem_device_driver_bytes;
    out["extra"] = extra;
    return out;
}

// The GPU stats of the last annealing solve on this thread. sa_binding calls the core
// through a plain C function pointer, so the stats come back through here.
thread_local SaCudaStats last_stats;

SaStatus solve_v1_core(const SaProblem* problem, const SaSettings* settings, SaResult* result,
                       uint8_t* trace) {
    last_stats = SaCudaStats{};
    return sa_cuda_solve(problem, settings, result, trace, nullptr, &last_stats);
}

SaStatus solve_v2_core(const SaProblem* problem, const SaSettings* settings, SaResult* result,
                       uint8_t* trace) {
    last_stats = SaCudaStats{};
    return sa_cuda_v2_solve(problem, settings, result, trace, nullptr, &last_stats);
}

/**
 * @brief "cuda" (one thread per chain) or "cuda_v2" (one warp per chain). t_kernel, t_h2d
 *        and t_d2h are the GPU times (CUDA events). The whole call, which also builds
 *        lambda*P on the host and allocates GPU memory, is extra["t_solve_wall"].
 *        "cuda_v2" also reports chains_per_block, shared_bytes_per_block and g_in_shared.
 */
py::dict solve_sa(const py::object& instance, const py::object& config, const std::string& platform) {
    const bool v2 = platform == "cuda_v2";
    py::dict out = sa_binding::solve(instance, config, "module_4_cuda", platform,
                                     v2 ? solve_v2_core : solve_v1_core);
    py::dict extra;
    extra["t_solve_wall"] = out["t_kernel"];  // sa_binding times the whole core call
    extra["device"] = sa_cuda_device_name();
    extra["launches"] = last_stats.launches;
    extra["blocks"] = last_stats.blocks;
    extra["mem_host_bytes"] = last_stats.host_bytes;
    extra["mem_device_bytes"] = last_stats.device_bytes;
    extra["mem_device_driver_bytes"] = last_stats.device_driver_bytes;
    if (v2) {
        extra["chains_per_block"] = last_stats.chains_per_block;
        extra["shared_bytes_per_block"] = last_stats.shared_bytes_per_block;
        extra["g_in_shared"] = last_stats.g_in_shared;
    }
    out["t_kernel"] = last_stats.t_kernel;
    out["t_h2d"] = last_stats.t_h2d;
    out["t_d2h"] = last_stats.t_d2h;
    out["extra"] = extra;
    return out;
}

/// Python entry point: dispatches on config.platform.
py::dict solve(py::object instance, py::object config) {
    const std::string platform = config.attr("platform").cast<std::string>();
    if (platform == "exact_cuda") return solve_exact(instance, config);
    if (platform == "cuda" || platform == "cuda_v2") return solve_sa(instance, config, platform);
    throw std::runtime_error("module_4_cuda implements platforms 'exact_cuda', 'cuda' and "
                             "'cuda_v2'; '" + platform + "' is handled by another module");
}

}  // namespace

PYBIND11_MODULE(module_4_cuda, m) {
    m.doc() = "Native CUDA backends: exact_cuda (GPU brute force), cuda (simulated annealing "
              "v1, one thread per chain) and cuda_v2 (v2, one warp per chain).";
    m.def("solve", &solve, py::arg("instance"), py::arg("config"),
          "Solve one Instance under one ModuleConfig; returns a dict matching "
          "RunResultsMessage's solver-facing fields. The annealers need config.T0 and config.T1.");
    m.def("v2_max_n", &sa_cuda_v2_max_n,
          "The largest n \"cuda_v2\" can run on this GPU (a chain's team must fit in shared "
          "memory; its g stays in global memory when it does not), or 0 without a CUDA device.");
    m.def("device_name", &sa_cuda_device_name,
          "Name of the CUDA device the backends run on, or \"\" if there is none.");
}
