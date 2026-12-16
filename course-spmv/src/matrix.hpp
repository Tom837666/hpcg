#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <locale>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

// Zero-based CSR. Empty rows are legal. A row's length uses the same 32-bit
// indexing as its offsets, including for the 930-entry row in email-EuAll.
struct Matrix {
    int rows = 0, cols = 0;
    std::vector<int> ptr, col;
    std::vector<double> val;

    void validate() const {
        if (rows < 0 || cols < 0 || ptr.size() != static_cast<std::size_t>(rows) + 1 ||
            ptr.front() != 0 || !std::is_sorted(ptr.begin(), ptr.end()) ||
            static_cast<std::size_t>(ptr.back()) != col.size() || col.size() != val.size())
            throw std::invalid_argument("invalid CSR shape, offsets or array lengths");
        for (std::size_t p = 0; p < col.size(); ++p) {
            if (col[p] < 0 || col[p] >= cols || !std::isfinite(val[p]))
                throw std::invalid_argument("invalid CSR column index or nonfinite value");
        }
    }
};

namespace matrix_detail {
// Accept arbitrary coordinate order, including column-major files. Reject
// symmetric headers explicitly, since their missing half needs expansion.
inline Matrix read_mtx(std::istream& input, const std::string& source) {
    std::string line, banner, object, format, field, symmetry, extra;
    std::istringstream fields;
    fields.imbue(std::locale::classic());
    std::size_t line_no = 1;
    const auto fail = [&](const char* message) {
        return std::runtime_error(source + ":" + std::to_string(line_no) + ": " + message);
    };
    if (!std::getline(input, line)) throw fail("missing Matrix Market header");
    fields.str(line);
    if (!(fields >> banner >> object >> format >> field >> symmetry) || (fields >> extra) ||
        banner != "%%MatrixMarket" || object != "matrix" || format != "coordinate" ||
        (field != "real" && field != "integer" && field != "pattern") || symmetry != "general")
        throw fail("expected a general real, integer or pattern coordinate matrix");

    const auto next_line = [&]() {
        while (std::getline(input, line)) {
            ++line_no;
            const auto start = line.find_first_not_of(" \t\r");
            if (start == std::string::npos || line[start] == '%') continue;
            fields.clear();
            fields.str(line);
            return true;
        }
        if (input.bad()) throw fail("I/O error");
        return false;
    };

    Matrix a;
    int nnz = 0;
    if (!next_line() || !(fields >> a.rows >> a.cols >> nnz) || (fields >> extra) ||
        a.rows < 0 || a.cols < 0 || nnz < 0)
        throw fail("invalid matrix dimensions or entry count");

    struct Entry { int row, col; double value; };
    std::vector<Entry> entries;
    entries.reserve(nnz);
    a.ptr.resize(static_cast<std::size_t>(a.rows) + 1, 0);
    for (int p = 0; p < nnz; ++p) {
        Entry e{0, 0, 1.0};  // A pattern entry denotes a unit-weight edge.
        if (!next_line() || !(fields >> e.row >> e.col) ||
            (field != "pattern" && !(fields >> e.value)) || (fields >> extra) ||
            e.row < 1 || e.row > a.rows || e.col < 1 || e.col > a.cols ||
            !std::isfinite(e.value))
            throw fail("missing or invalid 1-based matrix entry");
        ++a.ptr[e.row]; // one-based row already indexes the next CSR offset
        entries.push_back(e);
    }
    if (next_line()) throw fail("more entries than declared");
    std::partial_sum(a.ptr.begin(), a.ptr.end(), a.ptr.begin());
    a.col.resize(nnz);
    a.val.resize(nnz);
    auto next = a.ptr;
    for (const auto& e : entries) {
        const int p = next[e.row - 1]++;
        a.col[p] = e.col - 1;
        a.val[p] = e.value;
    }
    a.validate();
    return a;
}

// Rejection sampling avoids modulo bias and makes the shuffle independent
// of the C++ library's choices for std::uniform_int_distribution.
inline int draw(std::mt19937& rng, int bound) {
    const auto b = static_cast<std::uint32_t>(bound);
    const auto threshold = static_cast<std::uint32_t>(-b) % b;
    std::uint32_t u;
    do { u = static_cast<std::uint32_t>(rng()); } while (u < threshold);
    return static_cast<int>(u % b);
}
} // namespace matrix_detail

inline Matrix load_mtx(const std::string& path) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error("cannot open matrix " + path);
    return matrix_detail::read_mtx(input, path);
}

inline Matrix synthetic(int n, int k, const std::string& pattern) {
    if (pattern != "uniform" && pattern != "clustered" && pattern != "shuffled")
        throw std::invalid_argument("unknown synthetic matrix pattern: " + pattern);
    if (n <= 0 || k <= 0 || n % 4 || k % 4 ||
        std::int64_t(n) * k > std::numeric_limits<int>::max())
        throw std::invalid_argument("n and k must be positive multiples of four and n*k must fit int");
    const auto longest = pattern == "uniform" ? std::int64_t(k) : 13LL * (k / 4);
    if (longest > n) throw std::invalid_argument("more nonzeros per row than columns");

    std::vector<int> lengths(n, k);
    if (pattern != "uniform") {
        // 1/4 * (13k/4) + 3/4 * (k/4) = k. Only row order changes in shuffled.
        std::fill_n(lengths.begin(), n / 4, static_cast<int>(longest));
        std::fill(lengths.begin() + n / 4, lengths.end(), k / 4);
        if (pattern == "shuffled") {
            std::mt19937 order_rng(20261216u);
            for (int i = n - 1; i > 0; --i)
                std::swap(lengths[i], lengths[matrix_detail::draw(order_rng, i + 1)]);
        }
    }
    Matrix a;
    a.rows = a.cols = n;
    a.ptr.resize(n + 1);
    std::partial_sum(lengths.begin(), lengths.end(), a.ptr.begin() + 1);
    a.col.resize(n * k);
    a.val.resize(n * k);
    // Per-row circular window near the diagonal. A coprime step visits each
    // offset once, so no row contains duplicate columns. The two streams keep
    // column selection and numerical values independent of the row shuffle.
    const int width = std::min(n, std::max(2048, static_cast<int>(longest)));
    std::mt19937 col_rng(20261217u), val_rng(20261218u);
    for (int i = 0; i < n; ++i) {
        const int start = (i + n - width / 2) % n;
        int offset = matrix_detail::draw(col_rng, width);
        int step;
        do { step = 1 + matrix_detail::draw(col_rng, width - 1); }
        while (std::gcd(step, width) != 1);
        for (int p = a.ptr[i]; p < a.ptr[i + 1]; ++p) {
            a.col[p] = (start + offset) % n;
            offset = (offset + step) % width;
            // Half-bin shift excludes both zero and the endpoints of (-1,1).
            a.val[p] = (static_cast<double>(val_rng()) + 0.5) / 2147483648.0 - 1.0;
        }
    }
    a.validate();
    return a;
}

// 27-point structured grid. Each axis has 3*side-2 valid index pairs.
// Lexicographic order with x fastest, diagonal 26 and neighbours -1.
inline Matrix stencil(int side) {
    const std::int64_t width = 3LL * side - 2;
    const int limit = std::numeric_limits<int>::max();
    if (side <= 0 || width > limit / width / width)
        throw std::invalid_argument("stencil dimensions exceed CSR range or are nonpositive");
    Matrix a;
    a.rows = a.cols = side * side * side;
    a.ptr.reserve(a.rows + 1);
    a.col.reserve(width * width * width);
    a.val.reserve(width * width * width);
    a.ptr.push_back(0);
    for (int i = 0; i < a.rows; ++i) {
        const int x = i % side, y = i / side % side, z = i / (side * side);
        for (int k = std::max(0, z - 1); k <= std::min(side - 1, z + 1); ++k)
            for (int j = std::max(0, y - 1); j <= std::min(side - 1, y + 1); ++j)
                for (int h = std::max(0, x - 1); h <= std::min(side - 1, x + 1); ++h) {
                    const int col = (k * side + j) * side + h;
                    a.col.push_back(col);
                    a.val.push_back(i == col ? 26.0 : -1.0);
                }
        a.ptr.push_back(static_cast<int>(a.val.size()));
    }
    a.validate();
    return a;
}
