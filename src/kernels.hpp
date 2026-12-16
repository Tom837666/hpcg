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
struct Run { int begin, end; bool shared; };
struct Plan {
    int threads;
    double imbalance;
    bool balance, vectorize;
    std::vector<int> cuts;
    std::vector<std::vector<Run>> runs;
};

// Same static rows as the default block assignment in libgomp.
inline int row_cut(int i, int n, int nt) {
    return i * (n / nt) + std::min(i, n % nt);
}

// Translation equivalence is exact. Sampling never authorizes reuse on its own.
inline bool translates(const Matrix &a, int i) {
    const int first=a.ptr[i], next=a.ptr[i+1], last=a.ptr[i+2];
    if (next-first != last-next || first==next) return false;
    for (int p=first,q=next; p<next; ++p,++q)
        if (a.col[q] != a.col[p]+1 || a.val[q] != a.val[p]) return false;
    return true;
}

inline bool worth_inspecting(const Matrix &a) {
    if (a.rows < 16) return false;
    int matches=0;
    // Midpoints of 67 strata avoid synchronizing with powers of two.
    for (int j=0;j<67;++j) matches += translates(a,int((2LL*j+1)*(a.rows-1)/134));
    return matches >= 34;
}

inline void find_runs(const Matrix &a, Plan &p) {
    p.runs.resize(p.threads);
    for (int t=0;t<p.threads;++t) {
        int start=p.cuts[t], stop=p.cuts[t+1], uncovered=start;
        while (start < stop) {
            int end=start+1;
            while (end<stop && translates(a,end-1)) ++end;
            if (end-start >= 4) {
                if (uncovered<start) p.runs[t].push_back({uncovered,start,false});
                p.runs[t].push_back({start,end,true});
                uncovered=end;
            }
            start=end;
        }
        if (uncovered<stop) p.runs[t].push_back({uncovered,stop,false});
    }
}

// Inspect just the T row boundaries. Only pay for binary searches on skewed data.
inline Plan plan(const Matrix &a, int nt, Method method) {
    if (nt < 1) throw std::invalid_argument("threads must be positive");
    Plan p{nt, 1., false, false, std::vector<int>(nt + 1), {}};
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
    if (method==Method::adaptive && worth_inspecting(a)) {
        find_runs(a,p);
        p.vectorize=true;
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

// Each lane is a different output row. Adjacent rows use translated x
// addresses, so contiguous loads replace gathers and there is no horizontal sum.
template<int Blocks>
inline void panel(const Matrix &a, const double *x, double *y, int base, int i) {
    __m256d sums[Blocks];
    for (int b=0;b<Blocks;++b) sums[b]=_mm256_setzero_pd();
    for (int k=a.ptr[base];k<a.ptr[base+1];++k) {
        const auto w=_mm256_set1_pd(a.val[k]);
        const double *input=x+a.col[k]+(i-base);
        for (int b=0;b<Blocks;++b)
            sums[b]=_mm256_fmadd_pd(w,_mm256_loadu_pd(input+4*b),sums[b]);
    }
    for (int b=0;b<Blocks;++b) _mm256_storeu_pd(y+i+4*b,sums[b]);
}

inline void apply_runs(const Matrix &a, const double *x, double *y, const Plan &p) {
    #pragma omp parallel for num_threads(p.threads) schedule(static,1)
    for (int t=0;t<p.threads;++t) {
        for (const auto &r:p.runs[t]) {
            int i=r.begin;
            if (r.shared) {
                for (; r.end-i>=16; i+=16) panel<4>(a,x,y,r.begin,i);
                for (; r.end-i>=4; i+=4) panel<1>(a,x,y,r.begin,i);
            }
            for (; i<r.end;++i) y[i]=dot<false>(a,x,a.ptr[i],a.ptr[i+1]);
        }
    }
}

// Rebuild the plan whenever values, indices or thread count change.
inline void multiply(const Matrix &a, const double *x, double *y, const Plan &p) {
    if (!p.runs.empty()) apply_runs(a,x,y,p);
    else if (p.vectorize) run<true>(a,x,y,p);
    else run<false>(a,x,y,p);
}
} // namespace spmv
