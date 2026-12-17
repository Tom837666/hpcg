// Fixed COO values, column stream and x. Only the row boundaries change.
#include "split_rows.hpp"
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

namespace {
constexpr int rows = 4096, nnz = 1 << 20, trials = 20, batch = 3;
using Clock = std::chrono::steady_clock;

Matrix matrix(int percent) {
    Matrix a{rows, nnz, {0}, {}, {}};
    const int heavy = percent == 0 ? nnz / rows : nnz * percent / 100;
    const int rest = nnz - heavy;
    for (int i = 1; i <= rows; ++i) {
        // Move the same number of entries into the middle row on every run.
        const int past = i > rows/2;
        a.ptr.push_back(past*heavy + int(std::int64_t(i-past)*rest/(rows-1)));
    }
    a.col.resize(nnz);
    a.val.resize(nnz);
    std::iota(a.col.begin(), a.col.end(), 0);
    for (int i = 0; i < nnz; ++i) a.val[i] = (i%19 - 9)/16.;
    a.validate();
    return a;
}

double median(std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    return (samples[trials/2-1] + samples[trials/2]) / 2;
}

void measure(int nt, int percent) {
    const auto a = matrix(percent);
    const auto whole = spmv::plan(a, nt, spmv::Method::nnz);
    spmv::SplitRows split(a, nt);
    std::vector<double> x(nnz), y(rows), gold(rows);
    for (int j = 0; j < nnz; ++j) x[j] = (j%23 - 11)/16.;
    // Exact dyadic products and short enough sums for a bit-exact oracle.
    for (int i = 0; i < rows; ++i)
        for (int j = a.ptr[i]; j < a.ptr[i+1]; ++j)
            gold[i] += a.val[j]*x[a.col[j]];
    int peak_whole = 0, peak_split = 0;
    const auto& cuts = split.cuts();
    for (int t = 0; t < nt; ++t) {
        peak_whole = std::max(peak_whole, a.ptr[whole.cuts[t+1]] - a.ptr[whole.cuts[t]]);
        peak_split = std::max(peak_split, cuts[t+1].offset - cuts[t].offset);
    }
    auto execute = [&](int method) {
        if (method == 0) spmv::multiply(a, x.data(), y.data(), whole);
        else split.multiply(x.data(), y.data());
    };
    std::vector<double> times[2];
    for (int method : {0, 1}) {
        for (int warm = 0; warm < 3; ++warm) execute(method);
        if (gold != y) throw std::runtime_error("warm-up validation failed");
    }
    for (int trial = 0; trial < trials; ++trial) {
        for (int j : {0, 1}) {
            const int method = (trial + j) % 2;
            std::fill(y.begin(), y.end(), std::numeric_limits<double>::quiet_NaN());
            const auto start = Clock::now();
            for (int k = 0; k < batch; ++k) execute(method);
            const auto elapsed = Clock::now() - start;
            if (gold != y) throw std::runtime_error("timed product differs from reference");
            const auto ms = std::chrono::duration<double, std::milli>(elapsed).count() / batch;
            if (!(ms > 0)) throw std::runtime_error("timer resolution is insufficient");
            times[method].push_back(ms);
        }
        std::cout << nt << ',' << percent << ',' << a.ptr[rows/2+1] - a.ptr[rows/2] << ','
                  << peak_whole << ',' << peak_split << ',' << trial+1 << ',' << batch << ','
                  << times[0].back() << ',' << times[1].back() << '\n';
    }
    const double base = median(times[0]), split_ms = median(times[1]);
    std::cerr << std::fixed << std::setprecision(4)
              << (percent == 0 ? "uniform" : std::to_string(percent)+"%")
              << "   whole " << base << " ms   split " << split_ms
              << " ms   ratio " << base/split_ms << "x\n";
}
} // namespace

int main(int argc, char** argv) try {
    if (argc != 2) throw std::invalid_argument("usage: long_rows <threads>");
    const std::string arg = argv[1];
    int nt = 0;
    const auto parsed = std::from_chars(arg.data(), arg.data()+arg.size(), nt);
    if (parsed.ec != std::errc{} || parsed.ptr != arg.data()+arg.size() ||
        nt <= 0 || nt > omp_get_num_procs())
        throw std::invalid_argument("choose a positive team size within the available CPUs");
    omp_set_dynamic(0);
    int actual = 0;
    #pragma omp parallel num_threads(nt)
    {
        #pragma omp single
        actual = omp_get_num_threads();
    }
    if (actual != nt) throw std::runtime_error("OpenMP team size mismatch");
    std::cout << std::setprecision(12)
              << "threads,heavy_percent,largest_row,whole_max_nnz,split_max_nnz,"
                 "trial,batch,whole_ms,split_ms\n";
    for (int p : {0, 10, 25, 50, 90}) measure(nt, p);
    return 0;
} catch (const std::exception& e) {
    std::cerr << "ERROR " << e.what() << '\n';
    return 1;
}
