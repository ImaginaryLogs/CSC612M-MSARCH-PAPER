/**
 * @file module_4_cuda.cpp
 * @brief The `module_4_cuda` pybind11 extension: the CUDA backends, platforms "exact_cuda"
 *        (GPU brute force, src/exact_cuda.cu) and "cuda" (simulated annealing v1, one
 *        thread per chain, src/sa_cuda.cu).
 *
 * "cuda" goes through the same adapter as the CPU annealers (src/sa_binding.hpp), so it
 * takes the same ModuleConfig, and for the same seed it makes the same decisions as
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
    return out;
}

// The GPU timings of the last "cuda" solve on this thread. sa_binding calls the core
// through a plain C function pointer, so the stats come back through here.
thread_local SaCudaStats last_stats;

SaStatus solve_sa_core(const SaProblem* problem, const SaSettings* settings, SaResult* result,
                       uint8_t* trace) {
    last_stats = SaCudaStats{};
    return sa_cuda_solve(problem, settings, result, trace, nullptr, &last_stats);
}

/**
 * @brief cuda: annealing with one thread per chain. t_kernel, t_h2d and t_d2h are the GPU
 *        times (CUDA events). The whole call, which also builds lambda*P on the host and
 *        allocates GPU memory, is extra["t_solve_wall"].
 */
py::dict solve_sa(const py::object& instance, const py::object& config) {
    py::dict out = sa_binding::solve(instance, config, "module_4_cuda", "cuda", solve_sa_core);
    py::dict extra;
    extra["t_solve_wall"] = out["t_kernel"];  // sa_binding times the whole core call
    extra["device"] = sa_cuda_device_name();
    extra["launches"] = last_stats.launches;
    extra["blocks"] = last_stats.blocks;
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
    if (platform == "cuda") return solve_sa(instance, config);
    throw std::runtime_error("module_4_cuda implements platforms 'exact_cuda' and 'cuda'; '" +
                             platform + "' is handled by another module");
}

}  // namespace

PYBIND11_MODULE(module_4_cuda, m) {
    m.doc() = "Native CUDA backends: exact_cuda (GPU brute force) and cuda (simulated "
              "annealing v1, one thread per chain).";
    m.def("solve", &solve, py::arg("instance"), py::arg("config"),
          "Solve one Instance under one ModuleConfig; returns a dict matching "
          "RunResultsMessage's solver-facing fields. \"cuda\" needs config.T0 and config.T1.");
    m.def("device_name", &sa_cuda_device_name,
          "Name of the CUDA device the backends run on, or \"\" if there is none.");
}
