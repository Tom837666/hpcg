// Hold row lengths, values, reduction order and mathematical products fixed.
// Change the column labels and apply the same permutation to the input vector.
#include "kernels.hpp"
#include "locality.hpp"
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
constexpr int width = 12, window = 256, trials = 16, batch = 3;
constexpr const char* labels[] = {"local", "permuted"};
constexpr const char* methods[] = {"rows", "avx2"};

int positive(const std::string& text) {
    int n = 0;
    const auto result = std::from_chars(text.data(), text.data()+text.size(), n);
    if (result.ec != std::errc{} || result.ptr != text.data()+text.size() || n < 1)
        throw std::invalid_argument("expected a positive integer");
    return n;
}

void measure(int n, int nt, int seed) {
    if (n < 2048 || n > 1048576 || n % 4)
        throw std::invalid_argument("use a multiple of four from 2048 to 1048576");
    auto a = synthetic(n, width, "uniform");
    std::vector<double> x(n), y(n);
    for (int j = 0; j < n; ++j) x[j] = (j+1.)/n - .5;
    auto other = locality::relabel(a, x, seed);
    std::vector<long double> gold(n);
    for (int row = 0; row < n; ++row) {
        for (int k = a.ptr[row]; k < a.ptr[row+1]; ++k) {
            if (x[a.col[k]] != other.x[other.columns[k]])
                throw std::runtime_error("permutation changed an input operand");
            gold[row] += static_cast<long double>(a.val[k]) * x[a.col[k]];
        }
    }

    // Swap all prebuilt buffers outside the timer. Never permute or re-plan
    // inside a timed batch. Each layout is matched with its own pair of plans.
    int active = 0;
    auto select = [&](int layout) {
        if (active != layout) {
            a.col.swap(other.columns);
            x.swap(other.x);
            active = layout;
        }
    };
    std::array<locality::Footprint, 2> footprints;
    std::vector<spmv::Plan> plans;
    std::array<std::vector<double>, 2> originals;
    for (int layout : {0, 1}) {
        select(layout);
        a.validate();
        footprints[layout] = locality::footprint(a, window);
        for (int method : {0, 1}) {
            plans.push_back(spmv::plan(a, nt, method == 0 ? spmv::Method::rows : spmv::Method::avx2));
            std::fill(y.begin(), y.end(), std::numeric_limits<double>::quiet_NaN());
            for (int warm = 0; warm < 3; ++warm)
                spmv::multiply(a, x.data(), y.data(), plans.back());
            for (int r = 0; r < n; ++r)
                if (!std::isfinite(y[r]) || std::abs(y[r]-gold[r]) > 1e-10L*(1+std::abs(gold[r])))
                    throw std::runtime_error("mismatch with long double reference");
            if (layout == 0) originals[method] = y;
            else if (std::memcmp(y.data(), originals[method].data(), y.size()*sizeof(double)))
                throw std::runtime_error("relabeling changed output bits");
        }
    }

    for (int trial = 0; trial < trials; ++trial) {
        for (int slot = 0; slot < 4; ++slot) {
            const int which = (trial/2 + (trial%2 ? 3-slot : slot)) % 4;
            const int layout = which / 2, method = which % 2;
            select(layout);
            std::fill(y.begin(), y.end(), std::numeric_limits<double>::quiet_NaN());
            const auto start = Clock::now();
            for (int b = 0; b < batch; ++b)
                spmv::multiply(a, x.data(), y.data(), plans[which]);
            const auto elapsed = Clock::now() - start;
            if (std::memcmp(y.data(), originals[method].data(), y.size()*sizeof(double)))
                throw std::runtime_error("inconsistent timed multiply");
            const double ms = std::chrono::duration<double, std::milli>(elapsed).count() / batch;
            if (!(ms > 0)) throw std::runtime_error("timer resolution is insufficient");
            const auto f = footprints[layout];
            std::cout << n << ',' << a.ptr.back() << ',' << nt << ',' << seed << ','
                      << methods[method] << ',' << labels[layout] << ',' << window << ','
                      << f.windows << ',' << f.blocks << ',' << trial+1 << ',' << slot+1
                      << ',' << batch << ',' << ms << '\n';
        }
    }
}
} // namespace

int main(int argc, char** argv) try {
    if (argc < 4) throw std::invalid_argument("usage: locality <threads> <seed> <rows>...");
    const int nt = positive(argv[1]), seed = positive(argv[2]);
    if (nt > omp_get_num_procs()) throw std::invalid_argument("requested more threads than CPUs");
    omp_set_dynamic(0);
    int actual = 0;
    #pragma omp parallel num_threads(nt)
    {
        #pragma omp single
        actual = omp_get_num_threads();
    }
    if (actual != nt) throw std::runtime_error("OpenMP team size mismatch");
    std::cout << std::setprecision(12)
              << "rows,nnz,threads,seed,method,layout,window_rows,windows,blocks,trial,slot,batch,ms\n";
    for (int i = 3; i < argc; ++i) measure(positive(argv[i]), nt, seed);
    return 0;
} catch (const std::exception& e) {
    std::cerr << "ERROR " << e.what() << '\n';
    return 1;
}
