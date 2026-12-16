#include "kernels.hpp"
#include <iostream>
#include <limits>
#include <numeric>
#include <random>

using namespace spmv;
static void check(Matrix a) {
    a.validate();
    std::vector<double> x(a.cols), got(a.rows);
    for (int i = 0; i < a.cols; ++i) x[i] = (i % 13 - 4) / 7.0;
    for (int nt : {1,2,6}) for (auto method : {Method::rows, Method::nnz, Method::avx2,
                                               Method::nnz_avx2, Method::adaptive}) {
        auto p = plan(a,nt,method);
        if (p.cuts.front()!=0 || p.cuts.back()!=a.rows ||
            !std::is_sorted(p.cuts.begin(),p.cuts.end())) throw std::runtime_error("bad partition");
        std::fill(got.begin(), got.end(), std::numeric_limits<double>::quiet_NaN());
        multiply(a,x.data(),got.data(),p);
        for (int i=0; i<a.rows; ++i) {
            long double truth=0;
            for (int j=a.ptr[i]; j<a.ptr[i+1]; ++j) truth += (long double)a.val[j]*x[a.col[j]];
            if (!std::isfinite(got[i]) || std::abs(truth-got[i]) > 1e-10L*(1+std::abs(truth)))
                throw std::runtime_error("incorrect output");
        }
    }
}
int main() {
    omp_set_dynamic(0);
    check({3,2,{0,0,0,0},{},{}});
    check({3,3,{0,1,1,3},{2,1,2},{-2.,3.,1.}});
    std::mt19937 rng(95);
    for (int r=1; r<=30; ++r) {
        Matrix a{r,1000,{0},{},{}};
        for (int i=0; i<r; ++i) {
            int width = i==0 ? 931 : (i%4 == 1 ? 0 : int(rng()%45));
            for (int j=0; j<width; ++j) {
                a.col.push_back(j); a.val.push_back(int(rng()%101)/33.0-1);
            }
            a.ptr.push_back(int(a.col.size()));
        }
        check(a);
    }
    std::cout << "PASS: 32 matrices x 3 thread counts x 5 kernels = 480 comparisons\n";
}
