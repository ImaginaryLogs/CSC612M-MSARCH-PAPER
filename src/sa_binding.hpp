#pragma once
/**
 * @file sa_binding.hpp
 * @brief The pybind11 adapter shared by the simulated-annealing extensions: module_2
 *        (platform "scalar", src/sa_scalar.c) and module_2_avx (platform "avx2",
 *        src/sa_avx2.c + src/asm/sa_avx2.asm).
 *
 * Both C cores have the same signature, so one adapter unpacks the Python Instance and
 * ModuleConfig, calls whichever core it is given, and packs the answer into the dict that
 * module_interface.run_module() expects.
 * @see docs/modules/module-interface.md
 */

#include "sa_mem.h"
#include "sa_scalar.h"

#include <chrono>
#include <cstdint>
#include <new>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <stdexcept>
#include <string>
#include <vector>

/// @brief The shared pybind11 adapter of the simulated-annealing extensions.
namespace sa_binding {

namespace py = pybind11;

/// A contiguous float32 view of a numpy array (converted if needed).
using FloatArray = py::array_t<float, py::array::c_style | py::array::forcecast>;
/// Signature of an SA core: sa_scalar_solve() or sa_avx2_solve().
using SolveFn = SaStatus (*)(const SaProblem *, const SaSettings *, SaResult *, uint8_t *);
// The same, also filling a chains x sweeps x 2 energy trace (sa_scalar_solve_traced).
using TracedSolveFn = SaStatus (*)(const SaProblem *, const SaSettings *, SaResult *, uint8_t *,
                                   float *);

/**
 * @brief Turns a failure status from a C core into the Python exception that fits it.
 * SA_ERR_NO_MEMORY -> MemoryError, SA_ERR_UNSUPPORTED_CPU -> RuntimeError, any other
 * failure -> ValueError; SA_OK returns normally.
 * @param status The core's status.
 * @param platform Platform name for the message.
 */
inline void throw_for_status(SaStatus status, const std::string &platform) {
    switch (status) {
    case SA_OK:
        return;
    case SA_ERR_NO_MEMORY:
        throw std::bad_alloc();
    case SA_ERR_UNSUPPORTED_CPU:  // RuntimeError: nothing the caller passed is wrong
        throw std::runtime_error(platform + " SA: " + sa_status_message(status));
    default:  // bad argument, or values not finite / too large for a float
        throw std::invalid_argument(platform + " SA: " + sa_status_message(status));
    }
}

/**
 * @brief Solves one Instance under one ModuleConfig with an SA core.
 *
 * w and P are borrowed from the numpy arrays, not copied. The GIL is released during the
 * solve, and t_kernel times only the core call.
 * @param instance  A data_collectors.Instance.
 * @param config    A module_interface.ModuleConfig; T0 and T1 are required.
 * @param module    Extension name, for error messages.
 * @param platform  Platform this extension implements; config.platform must match.
 * @param solve_fn  The SA core.
 * @param traced_fn The same core with an energy trace, run instead when
 *                  config.record_process is set; nullptr (e.g. AVX2) refuses that flag.
 * @return The RunResultsMessage solver fields as a dict, plus "trace" (with trace_steps),
 *         "energy_trace" (with record_process) and extra["mem_host_bytes"], the most heap
 *         memory the C core held during the call (include/sa_mem.h; 0 for the CUDA cores,
 *         whose binding reports its own memory).
 * @throws std::runtime_error on a platform mismatch; std::invalid_argument on bad shapes,
 *         missing temperatures, or a status the core rejects.
 */
inline py::dict solve(py::object instance, py::object config, const std::string &module,
                      const std::string &platform, SolveFn solve_fn,
                      TracedSolveFn traced_fn = nullptr) {
    const std::string requested = config.attr("platform").cast<std::string>();
    if (requested != platform) {
        throw std::runtime_error(module + " only implements platform='" + platform + "'; '" +
                                 requested + "' is handled by another module");
    }

    // The problem. w and P are borrowed from the numpy arrays, not copied.
    const int n = instance.attr("n").cast<int>();
    const int k = instance.attr("k").cast<int>();
    FloatArray w(instance.attr("w"));
    FloatArray p(instance.attr("P"));
    if (w.ndim() != 1 || static_cast<int>(w.shape(0)) != n) {
        throw std::invalid_argument("instance.w must have shape (n,)");
    }
    if (p.ndim() != 2 || static_cast<int>(p.shape(0)) != n || static_cast<int>(p.shape(1)) != n) {
        throw std::invalid_argument("instance.P must have shape (n, n)");
    }
    SaProblem problem;
    problem.n = n;
    problem.k = k;
    problem.lambda = instance.attr("lam").cast<double>();
    problem.w = w.data();
    problem.P = p.data();

    // The settings. The temperatures are required: these backends have no default schedule.
    py::object t0 = config.attr("T0");
    py::object t1 = config.attr("T1");
    if (t0.is_none() || t1.is_none()) {
        throw std::invalid_argument(
            "platform '" + platform + "' needs ModuleConfig.T0 and ModuleConfig.T1 (start and "
            "end temperature, in energy units, T0 >= T1 > 0)");
    }
    SaSettings settings;
    settings.seed = config.attr("seed").cast<uint64_t>();
    settings.chains = config.attr("chains").cast<int>();
    settings.sweeps = config.attr("sweeps").cast<int>();
    settings.t0 = t0.cast<double>();
    settings.t1 = t1.cast<double>();
    settings.trace_steps = config.attr("trace_steps").cast<int>();

    const bool record_process =
        py::hasattr(config, "record_process") && config.attr("record_process").cast<bool>();
    if (record_process && traced_fn == nullptr) {
        throw std::invalid_argument(
            "platform '" + platform + "' cannot record its energy trace (record_process); use "
            "platform 'scalar', which makes the same decisions for the same seed");
    }
    std::vector<float> energy_trace;
    if (record_process && settings.chains > 0 && settings.sweeps > 0) {
        energy_trace.resize(static_cast<size_t>(settings.chains) *
                            static_cast<size_t>(settings.sweeps) * 2);
    }

    // Output buffers owned here and filled by the C core.
    std::vector<int> best(static_cast<size_t>(k > 0 ? k : 1));
    SaResult result{};
    result.best = best.data();

    std::vector<uint8_t> trace;
    if (settings.trace_steps > 0 && settings.chains > 0) {
        trace.resize(static_cast<size_t>(settings.chains) * static_cast<size_t>(settings.trace_steps));
    }

    SaStatus status;
    size_t held_before = 0, heap_peak = 0;
    const auto start = std::chrono::steady_clock::now();
    {
        py::gil_scoped_release unlocked;  // a long run should not freeze other Python threads
        uint8_t *trace_ptr = trace.empty() ? nullptr : trace.data();
        held_before = sa_mem_current_bytes();
        sa_mem_reset_peak();
        status = energy_trace.empty()
                     ? solve_fn(&problem, &settings, &result, trace_ptr)
                     : traced_fn(&problem, &settings, &result, trace_ptr, energy_trace.data());
        heap_peak = sa_mem_peak_bytes() - held_before;  // per thread, so on this one
    }
    const auto stop = std::chrono::steady_clock::now();
    throw_for_status(status, platform);

    py::dict out;
    out["best"] = std::vector<int>(best.begin(), best.begin() + k);
    out["e_solver"] = result.e_best;
    out["ties"] = 0;  // annealing has no tie count, unlike exhaustive search
    out["t_kernel"] = std::chrono::duration<double>(stop - start).count();
    out["t_h2d"] = 0.0;  // no device transfer on the CPU
    out["t_d2h"] = 0.0;
    out["proposals"] = static_cast<long long>(result.proposals);
    out["accepts"] = static_cast<long long>(result.accepts);
    py::dict extra;
    extra["mem_host_bytes"] = heap_peak;
    out["extra"] = extra;
    if (!trace.empty()) {
        // One row per chain, one column per traced step: 1 = accepted, 0 = rejected.
        out["trace"] = py::array_t<uint8_t>(
            {static_cast<py::ssize_t>(settings.chains), static_cast<py::ssize_t>(settings.trace_steps)},
            trace.data());
    }
    if (!energy_trace.empty()) {
        // [chain][sweep][0 = current energy, 1 = best so far], at the end of each sweep.
        out["energy_trace"] = py::array_t<float>(
            {static_cast<py::ssize_t>(settings.chains), static_cast<py::ssize_t>(settings.sweeps),
             static_cast<py::ssize_t>(2)},
            energy_trace.data());
    }
    return out;
}

}  // namespace sa_binding
