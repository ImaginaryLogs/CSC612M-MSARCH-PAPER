/**
 * @file module_4_cuda.cpp
 * @brief The `module_4_cuda` pybind11 extension: platform "exact_cuda" (src/exact_cuda.cu).
 *        CUDA simulated annealing (platform "cuda") is meant to join it here.
 * @see docs/modules/exact-cuda.md
 */
#include "exact_cuda.hpp"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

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
 * @brief Python entry point: solves one Instance under one ModuleConfig on the GPU.
 * @param instance A data_collectors.Instance.
 * @param config A module_interface.ModuleConfig with platform "exact_cuda"; `chains`, if
 *        above 1, is the number of thread blocks (the default picks 16 per SM).
 * @return The RunResultsMessage solver fields as a dict.
 */
py::dict solve(py::object instance, py::object config) {
    const std::string platform = config.attr("platform").cast<std::string>();
    if (platform != "exact_cuda")
        throw std::runtime_error("module_4_cuda only implements platform='exact_cuda' so far; '" +
                                 platform + "' is not built");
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

}  // namespace

PYBIND11_MODULE(module_4_cuda, m) {
    m.doc() = "Native CUDA backends: exact_cuda (GPU brute-force search).";
    m.def("solve", &solve, py::arg("instance"), py::arg("config"),
          "Solve one Instance under one ModuleConfig; returns a dict matching "
          "RunResultsMessage's solver-facing fields.");
}
