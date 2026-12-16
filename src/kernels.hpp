#pragma once
#include "matrix.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <immintrin.h>
#include <stdexcept>
#include <vector>
#include <omp.h>

namespace spmv {
enum class Method { rows, nnz, avx2, nnz_avx2, adaptive };
struct Plan {
    int threads;
    double imbalance;
    bool balance, vectorize;
    std::vector<int> cuts;
};

// Same static rows as the default block assignment in libgomp.
inline int row_cut(int i, int n, int nt) {
    return i * (n / nt) + std::min(i, n % nt);
}

// Inspect just the T row boundaries. Only pay for binary searches on skewed data.
inline Plan plan(const Matrix &a, int nt, Method method) {
    if (nt < 1) throw std::invalid_argument("threads must be positive");
    Plan p{nt, 1., false, false, std::vector<int>(nt + 1)};
    const int nnz = a.ptr.back();
    int largest = 0;
    for (int i = 1; i <= nt; ++i) {
        p.cuts[i] = row_cut(i, a.rows, nt);
        largest = std::max(largest, a.ptr[p.cuts[i]] - a.ptr[p.cuts[i - 1]]);
    }
    if (nnz) p.imbalance = double(largest) * nt / nnz;
    p.balance = method == Method::nnz || method == Method::nnz_avx2 ||
                (method == Method::adaptive && p.imbalance > 1.15);
    // Keep gather off for short rows, where reduction and tails are expensive.
    p.vectorize = method == Method::avx2 || method == Method::nnz_avx2 ||
                  (method == Method::adaptive && nnz >= 16LL * a.rows);
    if (p.balance && nnz) {
        for (int i = 1; i < nt; ++i) {
            const auto target = (std::int64_t(i) * nnz + nt - 1) / nt;
            p.cuts[i] = int(std::lower_bound(a.ptr.begin(), a.ptr.end(), target) - a.ptr.begin());
        }
    }
    return p;
}

template<bool Simd>
inline double dot(const Matrix &a, const double *x, int k, int end) {
    double sum = 0;
    if constexpr (Simd) {
        if (end - k >= 4) {
            __m256d v = _mm256_setzero_pd();
            for (; end - k >= 4; k += 4) {
                const auto index = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a.col.data()+k));
                const auto gathered = _mm256_i32gather_pd(x, index, 8);
                v = _mm256_fmadd_pd(_mm256_loadu_pd(a.val.data()+k), gathered, v);
            }
            const auto pair = _mm_add_pd(_mm256_castpd256_pd128(v), _mm256_extractf128_pd(v, 1));
            sum = _mm_cvtsd_f64(pair) + _mm_cvtsd_f64(_mm_unpackhi_pd(pair,pair));
        }
    }
    for (; k < end; ++k) sum += a.val[k] * x[a.col[k]];
    return sum;
}

template<bool Simd>
inline void run(const Matrix &a, const double *x, double *y, const Plan &p) {
    // Schedule blocks, not thread IDs. Even a reduced runtime team covers all rows.
    #pragma omp parallel for num_threads(p.threads) schedule(static,1)
    for (int part = 0; part < p.threads; ++part) {
        for (int i = p.cuts[part]; i < p.cuts[part+1]; ++i)
            y[i] = dot<Simd>(a, x, a.ptr[i], a.ptr[i+1]);
    }
}

inline void multiply(const Matrix &a, const double *x, double *y, const Plan &p) {
    if (p.vectorize) run<true>(a,x,y,p);
    else run<false>(a,x,y,p);
}
} // namespace spmv
