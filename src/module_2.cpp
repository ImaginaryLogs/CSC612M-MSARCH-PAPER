/**
 * @file module_2.cpp
 * @brief module_2: the scalar simulated-annealing backend (platform "scalar"), exposed to
 *        Python as a pybind11 extension.
 *
 * Only an adapter: sa_binding::solve() unpacks the Python Instance and ModuleConfig and
 * calls the C core in src/sa_scalar.c. With ModuleConfig.record_process it calls
 * sa_scalar_solve_traced() instead, which also returns the per-sweep energy trace.
 * @see docs/modules/module-interface.md
 */
#include "sa_binding.hpp"

namespace py = pybind11;

PYBIND11_MODULE(module_2, m) {
    m.doc() = "Native scalar simulated annealing (float), platform 'scalar'.";
    m.def(
        "solve",
        [](py::object instance, py::object config) {
            return sa_binding::solve(instance, config, "module_2", "scalar", sa_scalar_solve,
                                     sa_scalar_solve_traced);
        },
        py::arg("instance"), py::arg("config"),
        "Solve one Instance under one ModuleConfig; returns a dict matching "
        "RunResultsMessage's solver-facing fields. Needs config.T0 and config.T1.");
}
