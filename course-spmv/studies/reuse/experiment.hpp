#pragma once

#include "kernels.hpp"
#include <array>
#include <numeric>
#include <random>
#include <string>

namespace study {
using spmv::Method;
using spmv::Plan;
constexpr int threads = 6;
constexpr int width = 64;
constexpr int degree = 12;
constexpr int repetitions = 10;
constexpr std::array<unsigned, 5> seeds{313, 419, 547, 617, 733};
constexpr std::array<int, 8> shares{0, 10, 20, 30, 40, 50, 70, 100};
constexpr std::array<int, 3> counts{1, 10, 50};
enum class Variant { rows, current, repeat, scan, candidate };
constexpr std::array<const char*, 5> names{"rows", "current", "repeat", "scan", "candidate"};

// Divide each thread's rows into equal blocks. Vary the coefficients only.
// Blocks of opposite sign cannot accidentally coalesce at their boundary.
inline Matrix controlled(int percent, unsigned seed, int blocks) {
    if (percent < 0 || percent > 100 || (blocks != 20 && blocks != 500) ||
        percent * blocks % 100)
        throw std::invalid_argument("invalid controlled shape");
    const int n = threads * width * blocks;
    Matrix a;
    a.rows = a.cols = n;
    a.ptr.resize(n + 1);
    a.val.resize(n * degree);
    a.col.resize(n * degree);
    std::mt19937 rng(seed);
    const int shifts[degree] = {0, 1, 2, 3, 6, 7, 8, 9, 10, 11, 14, 15};
    for (int t = 0; t < threads; ++t) {
        std::vector<int> rank(blocks);
        std::iota(rank.begin(), rank.end(), 0);
        for (int i = blocks - 1; i > 0; --i)
            std::swap(rank[i], rank[matrix_detail::draw(rng, i + 1)]);
        for (int b = 0; b < blocks; ++b) {
            const int id = t * blocks + b;
            const bool shared = rank[b] < percent * blocks / 100;
            for (int j = 0; j < width; ++j) {
                const int row = id * width + j;
                a.ptr[row] = row * degree;
                for (int k = 0; k < degree; ++k) {
                    a.col[row * degree + k] = (id + shifts[k]) % (threads * blocks) * width + j;
                    const int weight = 3 + 2 * k + (shared ? 0 : j % 2);
                    a.val[row * degree + k] = (id % 2 ? -weight : weight) / 64.0;
                }
            }
        }
    }
    a.ptr[n] = n * degree;
    return a;
}

inline int hits(const Matrix& a) {
    if (a.rows < 16) return 0;
    int matches = 0;
    for (int k = 0; k < 67; ++k)
        matches += spmv::translates(a, int((2LL * k + 1) * (a.rows - 1) / 134));
    return matches;
}

// Only these three call horizons are under test. A hit permits inspection,
// never reuse without an exact row-by-row check by find_runs().
inline bool inspect(int calls, int matches) {
    switch (calls) {
        case 1:  return false;
        case 10: return matches >= 23;
        case 50: return matches >= 14;
        default: throw std::invalid_argument("unregistered call count");
    }
}

inline Plan build(const Matrix& a, Variant v, int calls) {
    if (v == Variant::current || v == Variant::repeat)
        return spmv::plan(a, threads, Method::adaptive);
    Plan p = spmv::plan(a, threads, Method::rows);
    if (v == Variant::rows) return p;

    // Preserve the imbalance and gather rules. Include the extra plan
    // construction in the timer when the synthetic or real input is skewed.
    if (p.imbalance > 1.15) p = spmv::plan(a, threads, Method::nnz);
    p.vectorize = a.ptr.back() >= 16LL * a.rows;
    if (v == Variant::scan || (calls != 1 && inspect(calls, hits(a)))) {
        spmv::find_runs(a, p);
        p.vectorize = true;
    }
    return p;
}

inline int shared_rows(const Plan& p) {
    int total = 0;
    for (const auto& part : p.runs)
        for (const auto& r : part)
            if (r.shared) total += (r.end - r.begin) / 4 * 4;  // exclude scalar tails
    return total;
}

// Five forward rotations and five reverse rotations. Each method occupies
// each position twice, and each pair occurs in both relative orders.
inline int slot_method(int trial, int slot, int offset) {
    return (trial / 2 + (trial % 2 ? 4 - slot : slot) + offset) % 5;
}
} // namespace study
