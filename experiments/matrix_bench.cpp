// Benchmark a user-provided Matrix Market matrix with the original kernels
// and the optional split-row kernel. The Python driver supplies a clean cwd.
#include "split_rows.hpp"
#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
using spmv::Method;
constexpr std::array<Method, 5> methods = {
    Method::rows, Method::nnz, Method::avx2, Method::nnz_avx2, Method::adaptive};
constexpr std::array<const char*, 6> names = {
    "rows", "nnz", "avx2", "nnz_avx2", "adaptive", "split"};
constexpr int count = static_cast<int>(names.size());
constexpr int trials = 2 * count, batch = 3;

std::vector<double> input_vector(int columns, const std::string& source) {
    std::vector<double> x(columns);
    if (source == "generated") {
        for (int j = 0; j < columns; ++j) x[j] = ((j*37LL+17)%1031 - 515)/517.;
    } else if (source == "provided") {
        std::ifstream in("x.txt");
        if (!in) throw std::runtime_error("cannot open input vector");
        std::string token;
        std::istringstream field;
        for (double& value : x) {
            if (!(in >> token)) throw std::runtime_error("vector has too few values");
            field.clear();
            field.str(token);
            if (!(field >> value) || !field.eof() || !std::isfinite(value))
                throw std::runtime_error("expected one finite number per vector token");
        }
        std::string extra;
        if ((in >> extra) || in.bad()) throw std::runtime_error("trailing vector data or read error");
    } else throw std::invalid_argument("unknown vector mode");
    return x;
}

std::vector<long double> reference(const Matrix& a, const std::vector<double>& x) {
    std::vector<long double> gold(a.rows);
    for (int i = 0; i < a.rows; ++i) {
        for (int k = a.ptr[i]; k < a.ptr[i+1]; ++k)
            gold[i] += static_cast<long double>(a.val[k]) * x[a.col[k]];
        if (!std::isfinite(gold[i])) throw std::runtime_error("reference overflow");
    }
    return gold;
}

double validate(const std::vector<double>& y, const std::vector<long double>& gold,
                const char* method) {
    long double maximum = 0;
    for (std::size_t i = 0; i < y.size(); ++i) {
        const auto diff = std::abs(gold[i] - y[i]);
        if (!std::isfinite(y[i]) || diff > 1e-10L*(1 + std::abs(gold[i])))
            throw std::runtime_error(std::string(method) + " validation failed at row " +
                                     std::to_string(i+1));
        maximum = std::max(maximum, diff);
    }
    return static_cast<double>(maximum);
}

void save_product(const std::vector<double>& y) {
    std::ofstream out("product.csv");
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out << "row,y\n" << std::setprecision(std::numeric_limits<double>::max_digits10);
    for (std::size_t i = 0; i < y.size(); ++i) out << i+1 << ',' << y[i] << '\n';
    out.close();
}

int threads(const std::string& s) {
    int nt = 0;
    const auto parsed = std::from_chars(s.data(), s.data()+s.size(), nt);
    if (parsed.ec != std::errc{} || parsed.ptr != s.data()+s.size() ||
        nt < 1 || nt > omp_get_num_procs()) throw std::invalid_argument("invalid CPU team size");
    int actual = 0;
    #pragma omp parallel num_threads(nt)
    {
        #pragma omp single
        actual = omp_get_num_threads();
    }
    if (actual != nt) throw std::runtime_error("OpenMP team size mismatch");
    return nt;
}

void measure(const Matrix& a, const std::vector<double>& x, const std::vector<long double>& gold,
             int nt, bool save_first) {
    std::vector<spmv::Plan> plans;
    for (auto m : methods) plans.push_back(spmv::plan(a, nt, m));
    spmv::SplitRows split(a, nt);
    std::vector<double> y(a.rows);
    auto execute = [&](int i) {
        if (i == count-1) split.multiply(x.data(), y.data());
        else spmv::multiply(a, x.data(), y.data(), plans[i]);
    };
    const auto reset = [&] { std::fill(y.begin(), y.end(), std::numeric_limits<double>::quiet_NaN()); };
    for (int i = 0; i < count; ++i) {
        reset();
        for (int warm = 0; warm < 3; ++warm) execute(i);
        validate(y, gold, names[i]);
        if (save_first && i != count-1 && methods[i] == Method::adaptive) save_product(y);
    }

    // Each variant occupies every position twice, once in each direction.
    for (int trial = 0; trial < trials; ++trial) {
        for (int j = 0; j < count; ++j) {
            const int i = (trial/2 + (trial%2 ? count-1-j : j)) % count;
            reset();
            const auto start = Clock::now();
            for (int b = 0; b < batch; ++b) execute(i);
            const auto elapsed = Clock::now() - start;
            const auto ms = std::chrono::duration<double, std::milli>(elapsed).count() / batch;
            const double error = validate(y, gold, names[i]);
            if (!(ms > 0)) throw std::runtime_error("timer resolution is insufficient");
            std::cout << a.rows << ',' << a.cols << ',' << a.ptr.back() << ',' << nt << ','
                      << names[i] << ',' << trial+1 << ',' << batch << ',' << ms << ',' << error << '\n';
        }
    }
}
} // namespace

int main(int argc, char** argv) try {
    if (argc < 3) throw std::invalid_argument("usage: matrix_bench generated|provided threads...");
    omp_set_dynamic(0);
    const Matrix a = matrix_detail::read_mtx(std::cin, "matrix");
    if (a.rows < 1 || a.cols < 1) throw std::invalid_argument("expected positive matrix dimensions");
    const auto x = input_vector(a.cols, argv[1]);
    const auto gold = reference(a, x);
    std::cout << "rows,cols,nnz,threads,method,trial,batch,ms,max_abs_error\n"
              << std::setprecision(12);
    for (int i = 2; i < argc; ++i) measure(a, x, gold, threads(argv[i]), i == 2);
    return 0;
} catch (const std::exception& e) {
    std::cerr << "ERROR " << e.what() << '\n';
    return 1;
}
