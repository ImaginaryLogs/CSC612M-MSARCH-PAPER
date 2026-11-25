/**
 * @file decoder.cpp
 * @brief Decoder: picks the best valid sample and counts shots. See decoder.hpp.
 */
#include "qaoa/decoder.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace qaoa {

std::vector<uint8_t> Decoder::bits_of(const std::string& s) {
    std::vector<uint8_t> bits(s.size());
    for (std::size_t i = 0; i < s.size(); ++i) {
        if (s[i] != '0' && s[i] != '1') throw std::runtime_error("bad bitstring from sampler: " + s);
        bits[i] = static_cast<uint8_t>(s[i] == '1');
    }
    return bits;
}

Decoded Decoder::decode(const Counts& counts, const Qubo& qubo) const {
    Decoded out;
    double energy_sum = 0.0;
    struct Valid { std::vector<uint8_t> bits; double e; std::size_t count; };
    std::vector<Valid> valid;

    for (const auto& [s, count] : counts) {
        if (static_cast<int>(s.size()) != qubo.n)
            throw std::runtime_error("sampled bitstring length does not match the QUBO size");
        out.stats.shots += count;
        ++out.stats.distinct;
        auto bits = bits_of(s);
        if (!qubo.satisfies_count(bits)) continue;
        const double e = qubo.energy(bits);
        out.stats.valid_shots += count;
        energy_sum += e * count;
        valid.push_back({std::move(bits), e, count});
    }
    if (valid.empty()) {
        out.stats.mean_valid_energy = std::numeric_limits<double>::quiet_NaN();
        out.energy = std::numeric_limits<double>::quiet_NaN();
        return out;
    }
    out.stats.mean_valid_energy = energy_sum / out.stats.valid_shots;

    // Lowest energy; ties broken by bit pattern so the answer is deterministic.
    auto best = std::min_element(valid.begin(), valid.end(), [](const Valid& x, const Valid& y) {
        return x.e != y.e ? x.e < y.e : x.bits < y.bits;
    });
    const double eps = tol_ * std::max(1.0, std::abs(best->e));
    for (const auto& v : valid) {
        if (std::abs(v.e - best->e) <= eps) {
            out.stats.best_shots += v.count;
            if (&v != &*best) ++out.ties;
        }
    }
    out.found = true;
    out.bits = best->bits;
    out.energy = best->e;
    for (int i = 0; i < qubo.n; ++i)
        if (best->bits[i]) out.selection.push_back(qubo.var_map.empty() ? i : qubo.var_map[i]);
    std::sort(out.selection.begin(), out.selection.end());
    return out;
}

}  // namespace qaoa
