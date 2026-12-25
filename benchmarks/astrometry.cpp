// Build separately for each library to keep their polynomial solvers isolated.
// The timed region receives the same precomputed source coordinates in both
// binaries. Geometry setup, trajectory evaluation and CSV output are excluded.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

#ifdef BENCH_VBM
#include "VBMicrolensingLibrary.h"
#else
#include "lcbinint/magnification/astrometry.hpp"
#endif

namespace {
using Geometry = std::array<double, 8>;
struct Case {
    const char* name;
    double u0, rho, span, limb;
};

constexpr double tol = 1e-4;

template<int L, int N, int D=3>
void measure(const Case& event, bool dump) {
    constexpr int n = L == 2 ? 129 : 41;
    constexpr double q = .1, q2 = .02, s = 1.1;
    const double bx = .67 * std::cos(1.3), by = .67 * std::sin(1.3);
    std::array<Geometry, n> geometry;
    for (int j = 0; j < n; ++j) {
        const double t = event.span * (2. * j / (n-1) - 1.);
        const double x = event.u0 * std::sin(.56) - t * std::cos(.56);
        const double y = -event.u0 * std::cos(.56) - t * std::sin(.56);
        if constexpr (L == 2)
            geometry[j] = {x,y,event.rho,q,s};
        else
            geometry[j] = {x+s*q/(1+q),y,event.rho,q/(1+q+q2),q2/(1+q+q2),s,bx,by};
    }

#ifdef BENCH_VBM
    VBMicrolensing vbm;
    vbm.astrometry = true;
#ifdef VBM_METHOD
    vbm.SetMethod(VBMicrolensing::Method::VBM_METHOD);
#endif
    vbm.a1 = event.limb;
    vbm.Tol = vbm.RelTol = tol;
    if constexpr (L == 3) {
        double lens[] = {0.,0.,1.,s,0.,q,bx,by,q2};
        vbm.SetLensGeometry(3,lens);
    }
#endif
    std::array<std::array<double,D*(N+1)>,n> output;
    auto run = [&] {
#ifndef BENCH_VBM
        lcbinint::astrometry::ImageSeeds seeds;
#endif
        for (int j = 0; j < n; ++j) {
            const auto& x = geometry[j];
#ifdef BENCH_VBM
            const double mag = L == 2 ? vbm.BinaryMag2(s,q,x[0],x[1],x[2])
                                      : vbm.MultiMag2(x[0],x[1],x[2]);
            output[j] = {mag,vbm.astrox1,vbm.astrox2};
#else
            lcbinint::astrometry::Work work;
            work.seeds=&seeds;
            const auto r = lcbinint::astrometry::evaluate<N,L,D>(x.data(),event.limb,tol,work,false);
            output[j] = r.v;
#endif
        }
    };
    run();
    std::array<double,9> samples;
    for (auto& sample : samples) {
        auto start = std::chrono::steady_clock::now();
        run();
        sample = std::chrono::duration<double,std::micro>(
            std::chrono::steady_clock::now()-start).count()/n;
        for (const auto& row : output)
            for (const auto value : row)
                if (!std::isfinite(value)) throw std::runtime_error("nonfinite astrometric result");
    }
    std::sort(samples.begin(),samples.end());
    if (dump) {
        for (int j = 0; j < n; ++j)
            std::printf("%d,%s,%d,%d,%.15g,%.15g,%.15g\n", L,event.name,N,j,
                        output[j][0],output[j][1],output[j][2]);
    } else {
        std::printf("%d,%s,%d,%d,%.4f\n", L,event.name,N,n,samples[4]);
    }
}
}

int main(int argc, char** argv) {
    const bool dump = argc > 1 && std::strcmp(argv[1],"--values")==0;
#ifndef BENCH_VBM
    const bool binary = argc > 1 && std::strcmp(argv[1],"--binary")==0;
    const bool triple = argc > 1 && std::strcmp(argv[1],"--triple")==0;
    const bool covariance = argc > 1 && std::strcmp(argv[1],"--covariance")==0;
#endif
    std::puts(dump ? "lenses,case,partials,epoch,flux,x,y" : "lenses,case,partials,epochs,us_per_epoch");
    for (const Case& event : {Case{"smooth",.45,.002,1.,0.},
                              Case{"peak",.045,.01,.27,0.},
                              Case{"limb",.045,.01,.27,.45}}) {
#ifndef BENCH_VBM
        if (binary || triple) {
            if (binary) {
                measure<2,0>(event,false);
                measure<2,5>(event,false);
            } else {
                measure<3,0>(event,false);
                measure<3,8>(event,false);
            }
            continue;
        }
        if (covariance) {
            measure<2,0,6>(event,false);
            measure<2,5,6>(event,false);
            continue;
        }
#endif
        measure<2,0>(event,dump);
        measure<3,0>(event,dump);
#ifndef BENCH_VBM
        measure<2,5>(event,dump);
        measure<3,8>(event,dump);
#endif
    }
}
