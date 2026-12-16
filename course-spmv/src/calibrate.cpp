// Empirical double-precision Roofline calibration. Decimal GB/s and GFLOP/s.
// Triad counts useful bytes, excluding traffic such as write allocation.
// Neither number is a hardware counter reading or a theoretical peak.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>

#include <omp.h>
#if defined(__AVX__) && defined(__FMA__)
#include <immintrin.h>
#endif

namespace {
using Clock = std::chrono::steady_clock;
using Seconds = std::chrono::duration<double>;
constexpr int elements = 1 << 23;  // Three 64 MiB vectors.
constexpr int repeats = 7;
constexpr int iterations = 4'000'000;
constexpr int groups = 12;
constexpr int lanes = groups * 4;
constexpr double scale = 1.0 - 0x1p-23;
constexpr double offset = 0x1p-22;  // Fixed point of the recurrence is 2.

struct alignas(64) Result {
    double values[lanes];
};

double initial(int seed, int lane) {
    return 0.25 + (lane + seed) * 0x1p-10;
}

// Each chain is loop-carried, with 12 independent vector chains in parallel.
// Check all 48 final lanes outside the timed section to keep the work live.
void arithmetic(int seed, Result& result) {
    for (int k = 0; k < lanes; ++k) result.values[k] = initial(seed, k);
#if defined(__AVX__) && defined(__FMA__)
    __m256d accum[groups];
    for (int g = 0; g < groups; ++g)
        accum[g] = _mm256_load_pd(result.values + 4 * g);
    const __m256d a = _mm256_set1_pd(scale);
    const __m256d b = _mm256_set1_pd(offset);
    for (int step = 0; step < iterations; ++step) {
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 12
#endif
        for (int g = 0; g < groups; ++g)
            accum[g] = _mm256_fmadd_pd(accum[g], a, b);
    }
    for (int g = 0; g < groups; ++g)
        _mm256_store_pd(result.values + 4 * g, accum[g]);
#else
    // Portable fallback. Report measured multiply/add throughput on this host.
    for (int step = 0; step < iterations; ++step) {
#pragma omp simd
        for (int k = 0; k < lanes; ++k)
            result.values[k] = result.values[k] * scale + offset;
    }
#endif
}

bool calibrate(int threads) {
    std::vector<double> x(elements), y(elements), z(elements);
    std::vector<Result> results(threads);
    const double decay = std::pow(scale, iterations);
#pragma omp parallel for schedule(static) num_threads(threads)
    for (int i = 0; i < elements; ++i) {
        x[i] = i % 251;
        y[i] = i % 127 + 1;
    }

    for (int trial = 0; trial <= repeats; ++trial) {
        // Vary inputs across trials. All triad operands are exactly dyadic.
        const double alpha = 1.0 + 0.125 * trial;
        int memory_team = 0;
        const auto t0 = Clock::now();
#pragma omp parallel num_threads(threads)
        {
            if (omp_get_thread_num() == 0) memory_team = omp_get_num_threads();
#pragma omp for simd schedule(static)
            for (int i = 0; i < elements; ++i) z[i] = x[i] + alpha * y[i];
        }
        const double memory_time = Seconds(Clock::now() - t0).count();
        for (int i = 0; i < elements; ++i)
            if (z[i] != x[i] + alpha * y[i]) return false;

        int compute_team = 0;
        const auto t1 = Clock::now();
#pragma omp parallel num_threads(threads)
        {
            const int tid = omp_get_thread_num();
            if (tid == 0) compute_team = omp_get_num_threads();
            arithmetic(trial * threads + tid, results[tid]);
        }
        const double compute_time = Seconds(Clock::now() - t1).count();
        if (memory_team != threads || compute_team != threads ||
            memory_time <= 0 || compute_time <= 0) return false;
        for (int t = 0; t < threads; ++t) {
            for (int k = 0; k < lanes; ++k) {
                const double start = initial(trial * threads + t, k);
                const double expected = 2.0 + (start - 2.0) * decay;
                if (!(std::abs(results[t].values[k] - expected) < 5e-9))
                    return false;
            }
        }
        if (trial == 0) continue;  // One warm-up per team size.
        const double bytes = 3.0 * sizeof(double) * elements;
        const double flops = 2.0 * lanes * iterations * threads;
        std::printf("%d,%d,%.6f,%.6f\n", threads, trial,
                    bytes / memory_time / 1e9, flops / compute_time / 1e9);
    }
    return true;
}
}  // namespace

int main() {
    omp_set_dynamic(0);
    std::puts("threads,trial,bandwidth_GBs,compute_GFLOPs");
    for (int threads : {1, 2, 4, 6, 12}) {
        if (!calibrate(threads)) {
            std::fprintf(stderr, "Calibration validation failed at %d threads\n",
                         threads);
            return 1;
        }
    }
    return 0;
}
