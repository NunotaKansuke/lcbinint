// Single-thread binary kernel comparison. No Python, trajectory or I/O in timers.
#include "lcbinint/magnification/finite_source_magnifier.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

#ifdef LCBININT_TRACE_LIBM
void record_math(bool);
void report_math();
#endif

namespace {
using namespace lcbinint::magnification;
struct Track {
    const char* name;
    double s,q,rho,y,half_width,c;
};
struct Row {
    double mu;
    std::array<double,5> jac{};
    int method,work;
    bool converged,success,checked;
};
void evaluate(const Track& t, bool gradient, std::vector<Row>& rows) {
    FiniteSourceSettings settings;
    settings.binary_integration_chart=lcbinint::BinaryIntegrationChart::angular;
    settings.finite_source_tol=settings.finite_source_reltol=1.e-4;
    settings.limb_darkening_c=t.c;
    FiniteSourceMagnifier engine(settings);
    PointSourceMagnifier point;
    for(int i=-128;i<=128;++i) {
        const lcbinint::SourcePosition source{i*(t.half_width/128.),t.y};
        FiniteSourceResult value;
        Row r{};
        if(gradient) {
            const auto g=engine.algebraic_boundary_binary_jacobian(
                t.s,t.q,source,t.rho,{1.e-4,1.e-4},&value,nullptr,true,&point);
            r.jac=g.jacobian;
            r.success=g.success;
            r.checked=g.grad_reliable || g.angular_gradient_errors.has_value();
        } else {
            double mu; int count;
            value=engine.angular_binary_value(t.s,t.q,source,t.rho,point,1.e-4,1.e-4,mu,count);
            r.success=true;
        }
        r.mu=value.magnification;
        r.method=int(value.decision.method);
        r.work=value.decision.estimated_evaluations;
        r.converged=value.converged;
        rows[i+128]=r;
    }
}
}

int main(int argc,char** argv) {
    const Track tracks[]={
        {"wing",1.2,.01,.001,.4,1.,.5},
        {"planet",1.25,.001,.001,.01,.2,0.},
        {"close",.65,.3,.004,.02,.3,.5},
        {"resonant",1.,.1,.01,.04,.35,0.},
        {"limb",1.,.1,.01,.04,.35,.5},
        {"large",1.1,.5,.07,.02,.25,.9}
    };
    const int repeats=argc>1?std::stoi(argv[1]):5;
    if(repeats<1 || repeats%2==0)throw std::invalid_argument("use a positive odd repeat count");
    std::ofstream out;
    if(argc>2) {
        out.exceptions(std::ios::failbit|std::ios::badbit);
        out.open(argv[2]);
        out<<std::setprecision(17);
    }
#ifndef LCBININT_TRACE_LIBM
    std::cout<<"case,gradient,median_ms,boundary_epochs,work\n";
#endif
    std::vector<Row> rows(257);
    for(const auto& track:tracks)for(bool gradient:{false,true}) {
        std::vector<double> times;
        for(int j=0;j<=repeats;++j) {
#ifdef LCBININT_TRACE_LIBM
            record_math(j==1);
#endif
            const auto start=std::chrono::steady_clock::now();
            evaluate(track,gradient,rows);
            const auto end=std::chrono::steady_clock::now();
#ifdef LCBININT_TRACE_LIBM
            record_math(false);
#endif
            if(j)times.push_back(std::chrono::duration<double,std::milli>(end-start).count());
        }
        int boundary=0,work=0;
        for(const auto& row:rows) {
            if(!(row.mu>0 && std::isfinite(row.mu) && row.success && row.converged) ||
               !std::all_of(row.jac.begin(),row.jac.end(),[](double x){return std::isfinite(x);}))
                throw std::runtime_error(track.name);
            boundary+=row.method==int(FiniteSourceMethod::algebraic_boundary);
            work+=row.work;
            if(out.is_open()) {
                out<<row.mu;
                for(double v:row.jac)out<<' '<<v;
                out<<' '<<row.method<<' '<<row.work<<' '<<row.checked<<'\n';
            }
        }
#ifndef LCBININT_TRACE_LIBM
        std::sort(times.begin(),times.end());
        std::cout<<track.name<<','<<gradient<<','<<times[repeats/2]<<','<<boundary<<','<<work<<std::endl;
#endif
    }
#ifdef LCBININT_TRACE_LIBM
    report_math();
#endif
}
