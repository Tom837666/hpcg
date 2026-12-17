// Compare complete plan + N-call intervals using the original SpMV kernels.
#include "experiment.hpp"
#include "team.hpp"
#include <chrono>
#include <iomanip>
#include <iostream>
#include <limits>

namespace {
using namespace study;
using Clock = std::chrono::steady_clock;

struct Operands {
    std::array<std::vector<double>, 3> x;
    std::array<std::vector<long double>, 3> gold;
    std::vector<double> y;

    explicit Operands(const Matrix& a) : y(a.rows) {
        for (int b = 0; b < 3; ++b) {
            x[b].resize(a.cols);
            gold[b].resize(a.rows);
            for (int j = 0; j < a.cols; ++j)
                x[b][j] = ((37LL * j + 17 + 97 * b) % 1031 - 515) / 517.;
            for (int i = 0; i < a.rows; ++i)
                for (int k = a.ptr[i]; k < a.ptr[i + 1]; ++k)
                    gold[b][i] += static_cast<long double>(a.val[k]) * x[b][a.col[k]];
        }
    }

    void reset() { std::fill(y.begin(), y.end(), std::numeric_limits<double>::quiet_NaN()); }

    long double check(int b) const {
        long double worst = 0;
        for (std::size_t i = 0; i < y.size(); ++i) {
            const long double d = std::abs(y[i] - gold[b][i]);
            const long double scaled = d / (1 + std::abs(gold[b][i]));
            if (!std::isfinite(scaled) || scaled > 1.e-10L)
                throw std::runtime_error("invalid product at row " + std::to_string(i));
            worst = std::max(worst, scaled);
        }
        return worst;
    }
};

void measure(const Matrix& a, const std::string& label, int percent, unsigned seed,
             int offset, const Placement& placement) {
    a.validate();
    const int matches = hits(a);
    const int available = shared_rows(build(a, Variant::scan, 1));
    if (percent >= 0 && 100LL * available != 1LL * percent * a.rows)
        throw std::runtime_error("controlled coverage mismatch");
    if ((matches >= 34) != spmv::worth_inspecting(a))
        throw std::runtime_error("unexpected adaptive rule");
    Operands data(a);
    for (int ci = 0; ci < 3; ++ci) {
        const int calls = counts[(ci + offset) % 3];
        check_team(placement, false);
        for (int m = 0; m < 5; ++m) {
            auto p = build(a, static_cast<Variant>(m), calls);
            for (int b = 0; b < 3; ++b) {
                data.reset();
                spmv::multiply(a, data.x[b].data(), data.y.data(), p);
                data.check(b);
            }
        }
        for (int trial = 0; trial < repetitions; ++trial) {
            for (int slot = 0; slot < 5; ++slot) {
                const int m = slot_method(trial, slot, offset + ci);
                data.reset();
                auto start = Clock::now();
                auto p = build(a, static_cast<Variant>(m), calls);
                for (int j = 0; j < calls; ++j)
                    spmv::multiply(a, data.x[j % 3].data(), data.y.data(), p);
                const double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
                const auto error = data.check((calls - 1) % 3);
                if (!(ms > 0) || !std::isfinite(ms)) throw std::runtime_error("invalid time");
                std::cout << label << ',' << percent << ',' << seed << ',' << a.rows << ','
                          << a.ptr.back() << ',' << calls << ',' << trial + 1 << ','
                          << slot + 1 << ',' << names[m] << ',' << matches << ','
                          << available << ',' << !p.runs.empty() << ',' << shared_rows(p) << ','
                          << error << ',' << ms << '\n';
            }
        }
        check_team(placement, false);
    }
    std::cout.flush();
    std::cerr << "PASS " << label << " coverage=" << percent << " seed=" << seed
              << " matches=" << matches << "/67\n";
}
} // namespace

int main(int argc, char* argv[]) try {
    using namespace study;
    if (argc != 3 || (std::string(argv[1]) != "quick" && std::string(argv[1]) != "full"))
        throw std::invalid_argument("expected quick/full and auto or six CPU IDs");
    const bool quick = std::string(argv[1]) == "quick";
    const auto cpus = parse_cpus(argv[2]);
    omp_set_dynamic(0);
    omp_set_num_threads(threads);
    check_team(cpus, true);
    std::cout << std::setprecision(15)
              << "matrix,percent,seed,rows,nnz,calls,trial,slot,method,hits,available,scanned,"
                 "shared_rows,max_scaled_error,total_ms\n";
    if (quick) {
        int z = 0;
        for (int pct : {0, 40, 100}) {
            measure(controlled(pct, 101, 20), "controlled", pct, 101, z, cpus);
            ++z;
        }
        measure(stencil(20), "stencil20", -1, 0, z, cpus);
    } else {
        int z = 0;
        for (int s = 0; s < int(seeds.size()); ++s) {
            for (int j = 0; j < int(shares.size()); ++j) {
                const int pct = shares[(3 * s + j) % shares.size()];
                measure(controlled(pct, seeds[s], 500), "controlled", pct, seeds[s], z, cpus);
                ++z;
            }
            // Fixed external inputs have no random seed. Interleave them with
            // the new synthetic seeds rather than measuring them all last.
            if (s == 0) measure(stencil(64), "stencil27", -1, 0, z++, cpus);
            if (s == 2) measure(load_mtx("inputs/email-EuAll.mtx"), "email-EuAll", -1, 0, z++, cpus);
            if (s == 4) measure(load_mtx("inputs/mac_econ_fwd500.mtx"), "mac_econ_fwd500", -1, 0, z++, cpus);
        }
    }
    if (!std::cout) throw std::runtime_error("raw CSV write failed");
    return 0;
} catch (const std::exception& e) {
    std::cerr << "ERROR " << e.what() << '\n';
    return 1;
}
