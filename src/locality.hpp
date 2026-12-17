#pragma once
#include "matrix.hpp"
#include <algorithm>
#include <cstdint>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace locality {
// A is validated CSR. Preserve every coefficient, row boundary and inner-loop
// position. Relabel the columns and x with the same bijection.
struct Layout {
    std::vector<int> columns;
    std::vector<double> x;
};

inline Layout relabel(const Matrix& a, const std::vector<double>& x, std::uint32_t seed) {
    if (x.size() != static_cast<std::size_t>(a.cols))
        throw std::invalid_argument("vector size must equal column count");
    std::vector<int> permutation(a.cols);
    std::iota(permutation.begin(), permutation.end(), 0);
    std::mt19937 rng(seed);
    for (int i = a.cols-1; i > 0; --i)
        std::swap(permutation[i], permutation[matrix_detail::draw(rng, i+1)]);
    Layout other{std::vector<int>(a.col.size()), std::vector<double>(x.size())};
    for (int j = 0; j < a.cols; ++j) other.x[permutation[j]] = x[j];
    for (std::size_t k = 0; k < a.col.size(); ++k) other.columns[k] = permutation[a.col[k]];
    return other;
}

// Static footprint only. x[0..7] is logical block 0, x[8..15] is block 1,
// etc. A block is counted once per row window, including a short last window.
// This does not model physical alignment, cache state or hardware misses.
struct Footprint {
    std::int64_t windows = 0;
    std::int64_t blocks = 0;
};

inline Footprint footprint(const Matrix& a, int window_rows) {
    if (window_rows < 1) throw std::invalid_argument("expected a positive row window");
    std::vector<int> last((static_cast<std::size_t>(a.cols) + 7) / 8, -1);
    Footprint f;
    for (int i = 0; i < a.rows; ++i) {
        const int window = i / window_rows;
        if (i % window_rows == 0) ++f.windows;
        for (int k = a.ptr[i]; k < a.ptr[i+1]; ++k) {
            const int block = a.col[k] / 8;
            if (last[block] != window) {
                last[block] = window;
                ++f.blocks;
            }
        }
    }
    return f;
}
} // namespace locality
