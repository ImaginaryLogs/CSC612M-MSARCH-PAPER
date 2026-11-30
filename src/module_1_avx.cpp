/**
 * @file module_1_avx.cpp
 * @brief The `module_1_avx` pybind11 extension: platform "exact_avx2", exact_cpu's
 *        brute-force search with the hot loop in assembly (src/exact_avx2.cpp and
 *        src/asm/exact_avx2.asm).
 *
 * The same adapter as module_1: it copies the instance, times solve_exact_avx2() alone as
 * t_kernel, and returns the dict module_interface.run_module() expects.
 * @see docs/modules/exact-avx2.md
 */
#include "exact_avx2.hpp"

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

py::dict solve(py::object instance, py::object config) {
    const std::string platform = config.attr("platform").cast<std::string>();
    if (platform != "exact_avx2")
        throw std::runtime_error("module_1_avx implements platform 'exact_avx2'; '" + platform +
                                 "' is handled by another module");
    const combo::Instance inst = instance_from_py(instance);
    const auto started = std::chrono::steady_clock::now();
    combo::Result res = combo::solve_exact_avx2(inst);
    res.t_kernel = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();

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
    extra["mem_host_bytes"] = res.mem_host_bytes;
    out["extra"] = extra;
    return out;
}

}  // namespace

PYBIND11_MODULE(module_1_avx, m) {
    m.doc() = "Native AVX2 exact search (NASM ymm kernel), platform 'exact_avx2'.";
    m.def("solve", &solve, py::arg("instance"), py::arg("config"),
          "Solve one Instance under one ModuleConfig; returns a dict matching "
          "RunResultsMessage's solver-facing fields. Raises RuntimeError on a CPU without AVX2.");
}
