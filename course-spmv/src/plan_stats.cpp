// Inspect the actual partition and vector lanes selected by kernels.hpp.
// This is a separate executable. No instrumentation enters the timing loop.
#include "kernels.hpp"
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>

using namespace spmv;

namespace {
void require(bool ok, const char *message) {
    if (!ok) throw std::logic_error(message);
}

struct Loads {
    std::string sizes;
    int maximum = 0;
    double rho = 1;
};

Loads loads(const Matrix& a, const Plan& p) {
    require(p.threads>0 && p.cuts.size()==static_cast<std::size_t>(p.threads)+1, "partition count");
    require(p.cuts.front()==0 && p.cuts.back()==a.rows, "partition endpoints");
    int total = 0;
    Loads result;
    std::ostringstream sizes;
    for (int t=0; t<p.threads; ++t) {
        require(p.cuts[t] <= p.cuts[t+1] && p.cuts[t+1] <= a.rows, "invalid partition");
        int count = a.ptr[p.cuts[t+1]]-a.ptr[p.cuts[t]];
        result.maximum = std::max(count,result.maximum);
        total += count;
        if (t) sizes << '|';
        sizes << count;
    }
    require(total==a.ptr.back(), "work was lost or double counted");
    if (total) result.rho = double(result.maximum)*p.threads/total;
    result.sizes = sizes.str();
    return result;
}

void inspect(const Matrix& a,const std::string& name) {
    a.validate();
    for (int nt: {1,2,4,6,12}) {
        const auto before = loads(a,plan(a,nt,Method::rows));
        const auto p = plan(a,nt,Method::adaptive);
        const auto after = loads(a,p);
        require(p.imbalance==before.rho,"inconsistent initial imbalance");

        int rows16=0, rows4=0, scalar=0, gathers=0;
        long long shared_nnz=0;
        if (p.runs.empty()) {
            // Count rows with at least one full four-wide gather. Some rows also use scalar tails.
            for (int i=0;i<a.rows;++i) {
                if (p.vectorize && a.ptr[i+1]-a.ptr[i]>=4) ++gathers;
                else ++scalar;
            }
        } else {
            require(p.runs.size()==static_cast<std::size_t>(nt), "run list count");
            for (int t=0;t<nt;++t) {
                int cursor=p.cuts[t];
                for (const auto& r:p.runs[t]) {
                    require(r.begin==cursor && r.end>cursor && r.end<=p.cuts[t+1],"run boundaries");
                    const int length=r.end-r.begin;
                    if (r.shared) {
                        require(length>=4, "short shared run");
                        for (int row=r.begin;row+1<r.end;++row)
                            require(translates(a,row),"row reuse cannot be justified");
                        const int n16=length/16*16, n4=(length-n16)/4*4;
                        rows16+=n16;
                        rows4+=n4;
                        scalar+=length-n16-n4;
                        shared_nnz+=a.ptr[r.begin+n16+n4]-a.ptr[r.begin];
                    } else scalar+=length;
                    cursor=r.end;
                }
                require(cursor==p.cuts[t+1],"incomplete run coverage");
            }
        }
        require(scalar+gathers+rows16+rows4==a.rows, "not all rows are accounted for");
        require(shared_nnz>=0 && shared_nnz<=a.ptr.back(),"invalid reuse count");
        std::cout << name << ',' << nt << ',' << a.rows << ',' << a.ptr.back() << ','
                  << before.sizes << ',' << after.sizes << ',' << before.rho << ',' << after.rho << ','
                  << p.balance << ',' << rows16 << ',' << rows4 << ',' << gathers << ',' << scalar << ','
                  << shared_nnz << '\n';
    }
}
} // namespace

int main(int argc,char** argv) try {
    if (argc>2) throw std::invalid_argument("usage: plan_stats [matrix-directory]");
    std::cout << std::setprecision(12)
              << "matrix,threads,rows,nnz,equal_row_nnz,adaptive_nnz,initial_rho,adaptive_rho,"
                 "repartitioned,panel16_rows,panel4_rows,gather_rows,scalar_only_rows,shared_nnz\n";
    for (int k:{4,12,24})
        for (std::string shape:{"uniform","shuffled","clustered"})
            inspect(synthetic(240000,k,shape),shape+"_"+std::to_string(k));
    inspect(stencil(64),"stencil27");
    if (argc==2) {
        for (std::string m:{"mac_econ_fwd500","email-EuAll"})
            inspect(load_mtx(std::string(argv[1])+"/"+m+".mtx"),m);
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << "ERROR " << e.what() << '\n';
    return 1;
}
