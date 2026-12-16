#include "kernels.hpp"
#include <chrono>
#include <iostream>
#include <iomanip>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#ifdef WITH_HPCG
#include "ComputeSPMV_ref.hpp"
#endif

using Clock = std::chrono::steady_clock;
using namespace spmv;
using std::string;

struct Variant {
    string name;
    Plan config;
    double setup_us;
    double error;
};

static void measure(const Matrix &a, string name, bool is_stencil, bool quick) {
    a.validate();
    std::vector<double> x(a.cols), y(a.rows);
    std::vector<long double> gold(a.rows);
    for (int j=0; j<a.cols; ++j) x[j] = ((j*37LL+17)%1031 - 515) / 517.;
    for (int i=0; i<a.rows; ++i)
        for (int k=a.ptr[i]; k<a.ptr[i+1]; ++k)
            gold[i] += static_cast<long double>(a.val[k])*x[a.col[k]];

#ifdef WITH_HPCG
    // Borrow contiguous CSR storage. The HPCG reference kernel itself stays unchanged.
    SparseMatrix ref{};
    std::vector<int*> idx;
    std::vector<double*> val;
    std::vector<char> sizes;
    Vector xv{a.cols,x.data(),nullptr}, yv{a.rows,y.data(),nullptr};
    if (is_stencil) {
        for (int i=0; i<a.rows; ++i) {
            if (a.ptr[i+1]-a.ptr[i] > 27) throw std::runtime_error("not a 27-point stencil");
            sizes.push_back(static_cast<char>(a.ptr[i+1]-a.ptr[i]));
            idx.push_back(const_cast<int*>(a.col.data()+a.ptr[i]));
            val.push_back(const_cast<double*>(a.val.data()+a.ptr[i]));
        }
        ref.localNumberOfRows = a.rows;
        ref.localNumberOfColumns = a.cols;
        ref.matrixValues = val.data();
        ref.mtxIndL = idx.data();
        ref.nonzerosInRow = sizes.data();
    }
#else
    (void)is_stencil;
#endif
    for (int nt : {1,2,4,6,12}) {
        if (quick && nt!=1 && nt!=6) continue;
        omp_set_num_threads(nt);
        int actual = 0;
        #pragma omp parallel
        {
            #pragma omp single
            actual = omp_get_num_threads();
        }
        if (actual!=nt) throw std::runtime_error("OpenMP team size mismatch");
        std::vector<Variant> variants;
        auto add = [&](const char *label, Method m) {
            auto chosen = plan(a,nt,m);
            const int tries=chosen.runs.empty()?200:5;
            const auto start=Clock::now();
            for (int rep=0; rep<tries; ++rep) chosen=plan(a,nt,m);
            double us=std::chrono::duration<double,std::micro>(Clock::now()-start).count()/tries;
            variants.push_back({label,std::move(chosen),us,0.});
        };
        add("rows",Method::rows);
        add("nnz",Method::nnz);
        add("avx2",Method::avx2);
        add("nnz_avx2",Method::nnz_avx2);
        add("adaptive",Method::adaptive);
#ifdef WITH_HPCG
        if (is_stencil) variants.push_back({"hpcg",plan(a,nt,Method::rows),0.,0.});
#endif
        auto execute=[&](const Variant &v){
#ifdef WITH_HPCG
            if (v.name=="hpcg") {
                if (ComputeSPMV_ref(ref,xv,yv)) throw std::runtime_error("reference call failed");
                return;
            }
#endif
            multiply(a,x.data(),y.data(),v.config);
        };
        for (auto &v:variants) {
            std::fill(y.begin(),y.end(),std::numeric_limits<double>::quiet_NaN());
            for (int j=0;j<3;++j) execute(v);
            for (int i=0;i<a.rows;++i) {
                const double err=double(std::abs(y[i]-gold[i]));
                if (!std::isfinite(y[i]) || err > 1.e-10L*(1+std::abs(gold[i])))
                    throw std::runtime_error("validation failed: "+name+" "+v.name);
                v.error=std::max(v.error,err);
            }
        }
        // Rotate and reverse to avoid giving the last method a persistent time slot.
        const int count=int(variants.size());
        const int batch=quick?1:3, repeats=quick?3:20;
        for (int trial=0; trial<repeats; ++trial) {
            for (int j=0;j<count;++j) {
                auto &v=variants[((trial/2)+(trial%2 ? count-1-j:j))%count];
                const auto begin=Clock::now();
                for (int b=0; b<batch; ++b) execute(v);
                const double ms=std::chrono::duration<double,std::milli>(Clock::now()-begin).count()/batch;
                if (!(ms>0)) throw std::runtime_error("invalid time");
                const auto &p=v.config;
                std::cout<<name<<','<<a.rows<<','<<a.cols<<','<<a.val.size()<<','<<nt<<','
                   <<v.name<<','<<trial+1<<','<<batch<<','<<ms<<','<<v.setup_us<<','
                   <<p.imbalance<<','<<p.balance<<','<<p.vectorize<<','<<(!p.runs.empty())<<','<<v.error<<'\n';
            }
        }
    }
    std::cerr << "PASS " << name << " (nnz=" << a.val.size() << ")\n";
}

int main(int argc, char**argv) try {
    omp_set_dynamic(0);
    const bool quick = argc==2 && string(argv[1])=="--quick";
    if (argc!=2) throw std::runtime_error("use --quick or a data directory");
    std::cout<<std::setprecision(12)
             <<"matrix,rows,cols,nnz,threads,method,trial,batch,ms,plan_us,rho,balanced,simd,shared_rows,max_abs_error\n";
    for (int k:{4,12,24}) for (string shape:{"uniform","shuffled","clustered"}) {
        measure(synthetic(quick?12000:240000,k,shape),shape+"_"+std::to_string(k),false,quick);
    }
    measure(stencil(quick?20:64),"stencil27",true,quick);
    if(!quick)
        for (string m:{"mac_econ_fwd500","email-EuAll"})
            measure(load_mtx(string(argv[1])+"/"+m+".mtx"),m,false,false);
    return 0;
} catch(const std::exception &e) {
    std::cerr<<"ERROR "<<e.what()<<'\n';
    return 1;
}
