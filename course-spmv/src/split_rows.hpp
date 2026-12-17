#pragma once

#include "kernels.hpp"
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace spmv {

// A cut is a cursor in the stream [entries of row 0, end marker 0, ...].
// Each marker has one owner, even for an empty row. The entry immediately
// after an interior cut is at the absolute CSR position "offset".
struct SplitCut {
    int row;
    int offset;
    std::int64_t work() const { return std::int64_t(row) + offset; }
};

// Construct once for a validated, immutable matrix that outlives the plan.
// The reusable scratch belongs to this object. Use one plan per concurrent
// invocation. Input and output buffers must not overlap.
class SplitRows {
    const Matrix& a_;
    int threads_;
    std::vector<SplitCut> cuts_;
    std::vector<double> partial_;

    // Find the largest row whose start (row + ptr[row]) is <= work.
    // For the end sentinel the answer is (rows, nnz).
    SplitCut locate(std::int64_t work) const {
        int lo = 0, hi = a_.rows;
        while (lo < hi) {
            const int next = lo + (hi - lo) / 2 + 1;
            if (std::int64_t(a_.ptr[next]) + next <= work) lo = next;
            else hi = next - 1;
        }
        return {lo, static_cast<int>(work - lo)};
    }

public:
    SplitRows(const Matrix& a, int threads) : a_(a), threads_(threads) {
        if (threads < 1) throw std::invalid_argument("threads must be positive");
        if (a.rows < 0 || a.ptr.size() != static_cast<std::size_t>(a.rows) + 1 ||
            a.ptr.front() != 0 || a.ptr.back() < 0)
            throw std::invalid_argument("invalid CSR offsets");
        const auto work = std::int64_t(a.rows) + a.ptr.back();
        cuts_.reserve(static_cast<std::size_t>(threads) + 1);
        cuts_.push_back({0, 0});
        for (int t = 1; t < threads; ++t)
            cuts_.push_back(locate(work * t / threads));
        cuts_.push_back({a.rows, a.ptr.back()});
        partial_.resize(threads);
    }
    SplitRows(Matrix&&, int) = delete;

    const std::vector<SplitCut>& cuts() const { return cuts_; }

    void multiply(const double* x, double* y) {
        // The block that owns a marker writes that row, including zero for
        // empty rows. A block can end with at most one unfinished dot product.
        #pragma omp parallel for num_threads(threads_) schedule(static,1)
        for (int t = 0; t < threads_; ++t) {
            const auto begin = cuts_[t], end = cuts_[t+1];
            int pos = begin.offset;
            for (int row = begin.row; row < end.row; ++row) {
                const int stop = a_.ptr[row+1];
                y[row] = dot<false>(a_, x, pos, stop);
                pos = stop;
            }
            partial_[t] = dot<false>(a_, x, pos, end.offset);
        }

        // The implicit OpenMP barrier makes every suffix and partial visible.
        // Fold fragments in block order, even when many cuts hit the same row.
        for (int t = 0; t < threads_ - 1; ++t) {
            const auto end = cuts_[t+1];
            if (end.offset > a_.ptr[end.row] && end.offset > cuts_[t].offset)
                y[end.row] += partial_[t];
        }
    }
};
} // namespace spmv
