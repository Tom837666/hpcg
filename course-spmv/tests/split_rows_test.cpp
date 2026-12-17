#include "split_rows.hpp"
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void require(bool ok, const std::string& reason) {
    if (!ok) throw std::runtime_error(reason);
}

// Repetitions in the column indices are intentional. The dyadic inputs
// below keep short dot products exactly representable in binary64.
Matrix make(const std::vector<int>& lengths) {
    Matrix a{static_cast<int>(lengths.size()), 31, {0}, {}, {}};
    for (int n : lengths) {
        for (int j = 0; j < n; ++j) {
            a.col.push_back((7*j + n) % a.cols);
            a.val.push_back((j % 11 - 5) / 8.);
        }
        a.ptr.push_back(static_cast<int>(a.col.size()));
    }
    return a;
}

void check(const Matrix& a, int nt) {
    a.validate();
    spmv::SplitRows plan(a, nt);
    const auto& cuts = plan.cuts();
    const auto work = std::int64_t(a.rows) + a.ptr.back();
    require(cuts.size() == static_cast<std::size_t>(nt+1), "cut count");
    for (int i = 0; i <= nt; ++i) {
        const auto c = cuts[i];
        require(c.work() == work*i/nt, "position in work stream");
        require(0 <= c.row && c.row <= a.rows, "invalid row");
        require(c.offset >= a.ptr[c.row] &&
                c.offset <= a.ptr[std::min(a.rows, c.row+1)], "invalid CSR offset");
        if (i) require(c.row >= cuts[i-1].row && c.offset >= cuts[i-1].offset, "cut order");
    }

    std::vector<double> x(a.cols), y(a.rows+2, 97.);
    for (int input = 0; input < 2; ++input) {
        for (int j = 0; j < a.cols; ++j) x[j] = ((j*11+input*3)%19 - 9)/16.;
        std::fill(y.begin()+1, y.end()-1, std::numeric_limits<double>::quiet_NaN());
        plan.multiply(x.data(), y.data()+1);
        require(y.front() == 97. && y.back() == 97., "write outside y");
        for (int r = 0; r < a.rows; ++r) {
            long double gold = 0;
            for (int k = a.ptr[r]; k < a.ptr[r+1]; ++k)
                gold += static_cast<long double>(a.val[k]) * x[a.col[k]];
            if (!std::isfinite(y[r+1]) || std::abs(gold-y[r+1]) > 1e-10L*(1+std::abs(gold)))
                throw std::runtime_error("wrong value at row " + std::to_string(r) +
                                         " with " + std::to_string(nt) + " blocks");
        }
    }
}

void check_inputs(const std::string& directory) {
    for (const auto* name : {"mac_econ_fwd500", "email-EuAll"}) {
        const auto m = load_mtx(directory + "/" + name + ".mtx");
        for (int nt : {1, 2, 4, 6, 12}) check(m, nt);
    }
    std::cout << "PASS: two SuiteSparse matrices, five team sizes and two vectors\n";
}
} // namespace

int main(int argc, char** argv) try {
    if (argc > 2) throw std::invalid_argument("usage: split_rows_test [data_dir]");
    omp_set_dynamic(0);
    const auto empty = make({});
    for (int bad : {-2, 0}) {
        try {
            spmv::SplitRows invalid(empty, bad);
            throw std::runtime_error("invalid thread count accepted");
        } catch (const std::invalid_argument&) {}
    }
    try {
        const Matrix invalid;
        spmv::SplitRows missing_offsets(invalid, 2);
        throw std::runtime_error("missing offsets accepted");
    } catch (const std::invalid_argument&) {}
    int matrices = 0;
    for (int nt : {1, 2, 3, 6, 12}) {
        int count = 0;
        // All 364 vectors of length 0..5 over {0, 1, 2}. They exercise cuts
        // on row starts, inside rows, before markers and repeated empty cuts.
        for (int rows = 0, combinations = 1; rows <= 5; ++rows, combinations *= 3) {
            for (int code = 0; code < combinations; ++code) {
                std::vector<int> lengths(rows);
                int q = code;
                for (auto& n : lengths) { n = q%3; q /= 3; }
                check(make(lengths), nt);
                ++count;
            }
        }
        check(make({0, 0, 100003, 0, 0, 1, 0}), nt);
        check(make({121, 0, 0, 3321, 157, 905, 0, 5, 22001}), nt);
        check(make(std::vector<int>(4003, 0)), nt);
        check(stencil(12), nt);
        check(synthetic(1024, 24, "clustered"), nt);
        matrices = count + 5;
    }
    std::cout << "PASS: " << matrices << " matrices x 5 block counts x 2 vectors = "
              << matrices*10 << " products\n";
    if (argc == 2) check_inputs(argv[1]);
    return 0;
} catch (const std::exception& e) {
    std::cerr << "FAIL: " << e.what() << '\n';
    return 1;
}
