#pragma once
#include "d14_structure.hpp"
#include "lens_frame.hpp"
#include "../../../../third_party/skowron_gould/SkowronGould.h"
#include <complex>

namespace lcbinint::algebraic_boundary {

// These approximate off-axis roots guide quadrature only. Their number or
// absence is not a certificate about the real image topology.
inline std::vector<std::complex<double>> radial_quadrature_poles(
        const PrimaryFrame& frame,double left,double right) {
    const auto coeff=re_detail::d14_expanded_from_struct(
        re_detail::d14_struct_build(frame.a,frame.m0,frame.X,frame.Y,frame.rho));
    if(coeff.size()<2 || coeff.size()>15 || !(right>left))return {};
    std::array<::complex,15> polynomial{},roots{};
    for(size_t i=0;i<coeff.size();++i) {
        polynomial[i].re=static_cast<double>(coeff[i]);
        if(!std::isfinite(polynomial[i].re))return {};
    }
    const int degree=static_cast<int>(coeff.size())-1;
    if(!polynomial[degree].re)return {};
    cmplx_roots_gen(roots.data(),polynomial.data(),degree,true,false);
    std::vector<std::complex<double>> near;
    for(int i=0;i<degree;++i) {
        if(!(roots[i].im>0))continue;
        const std::complex<double> v{roots[i].re,roots[i].im};
        const auto radius=std::sqrt(v);
        if(!(radius.real()>left && radius.real()<right &&
             radius.imag()>1e-7*radius.real() && radius.imag()<.25*(right-left)))continue;
        // Reject roundoff-split multiple real roots with unresolved imaginary
        // part using the polynomial's local backward-error sensitivity.
        std::complex<double> p=polynomial[degree].re,dp=0;
        double scale=std::abs(p);
        for(int k=degree-1;k>=0;--k) {
            dp=dp*v+p;
            p=p*v+polynomial[k].re;
            scale=scale*std::abs(v)+std::abs(polynomial[k].re);
        }
        const double uncertainty=(std::abs(p)+32*std::numeric_limits<double>::epsilon()*scale);
        if(uncertainty<.01*std::abs(dp)*v.imag())near.push_back(radius);
    }
    return near;
}
}
