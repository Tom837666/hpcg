#include "locality.hpp"
#include <iostream>
#include <set>
#include <stdexcept>

namespace {
void require(bool ok, const char* error) {
    if (!ok) throw std::runtime_error(error);
}

void check_blocks(const Matrix& a) {
    for (int span : {1, 2, 3, 7, 16, 256}) {
        const auto measured = locality::footprint(a, span);
        std::set<std::pair<int, int>> pairs;
        for (int r = 0; r < a.rows; ++r)
            for (int k = a.ptr[r]; k < a.ptr[r+1]; ++k)
                pairs.emplace(r/span, a.col[k]/8);
        require(measured.windows == (a.rows+span-1)/span, "missing row window");
        require(measured.blocks == static_cast<std::int64_t>(pairs.size()), "block count mismatch");
    }
}

void check(Matrix a) {
    a.validate();
    std::vector<double> x(a.cols);
    std::iota(x.begin(), x.end(), 101.);
    check_blocks(a);
    for (unsigned seed : {7u, 19u, 23u, 2026u}) {
        const auto changed = locality::relabel(a, x, seed);
        const auto repeated = locality::relabel(a, x, seed);
        require(changed.x == repeated.x && changed.columns == repeated.columns, "nondeterministic relabel");
        auto sorted = changed.x;
        std::sort(sorted.begin(), sorted.end());
        require(sorted == x && changed.columns.size() == a.col.size(), "not a bijection");
        Matrix alternate = a;
        alternate.col = changed.columns;
        alternate.validate();
        check_blocks(alternate);
        for (std::size_t k = 0; k < a.col.size(); ++k)
            require(x[a.col[k]] == changed.x[alternate.col[k]], "changed inner product");
    }
}
} // namespace

int main() try {
    // Rows 0 and 1 share block 0. Row 2 revisits block 1 in a new window.
    const Matrix m{3, 17, {0, 3, 5, 6}, {0, 7, 8, 0, 16, 9}, {1, 2, 3, 4, 5, 6}};
    const auto f = locality::footprint(m, 2);
    require(f.windows == 2 && f.blocks == 4, "hand-checked windows");
    try {
        locality::footprint(m, 0);
        throw std::runtime_error("accepted a zero-length window");
    } catch (const std::invalid_argument&) {}
    try {
        locality::relabel(m, std::vector<double>(3), 1);
        throw std::runtime_error("accepted a short input");
    } catch (const std::invalid_argument&) {}
    check(m);
    check(Matrix{0, 0, {0}, {}, {}});
    check(Matrix{3, 1, {0, 0, 2, 2}, {0, 0}, {2, -2}});
    check(synthetic(516, 12, "shuffled"));
    check(stencil(5));
    std::cout << "PASS: permutation, operands, window boundaries, duplicate columns and empty rows\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "FAIL: " << e.what() << '\n';
    return 1;
}
