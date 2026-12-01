#pragma once
#include "parameter_tangents.hpp"
#include "phi.hpp"
#include "fused_k.hpp"

namespace lcbinint::algebraic_boundary::tangent::fused_gradient {

// theta_plus - theta_minus = 2 atan2(2 sqrt(v), 1+m*m-v).
// Differentiate in the regular pair coordinates, applying the radial
// integration Jacobian before dividing by the half-gap at a fold.
inline bool mapped_pair_width_gradient(double entry,double exit,double jac,
    const QuarticCoeffs& polynomial,const QuarticParamJac& derivatives,
    std::array<double,5>& gradient) {
    const std::array<double,5> zero{};
    for(bool reciprocal:{false,true}) {
        const auto chart=reciprocal?arc_pair_jac_reciprocal(entry,exit,zero,zero):
                                    arc_pair_jac(entry,exit,zero,zero);
        if(!chart.ok)continue;
        const RootPair pair{chart.m,chart.v};
        if(std::abs(pair.delta_theta()-(exit-entry))>2e-9*(1+exit-entry))continue;
        const auto pc=reciprocal?boundary_quartic_reciprocal(polynomial):polynomial;
        const auto dp=reciprocal?boundary_quartic_reciprocal_dp(derivatives):derivatives;
        const auto tangents=root_pair_tangents(pair,pc.p,dp.dp);
        const double m2=pair.m*pair.m,center=1+m2-pair.v;
        const double denominator=std::sqrt(pair.v)*(center*center+4*pair.v);
        if(!(denominator>0) || !std::isfinite(denominator))continue;
        bool valid=true;
        for(int j=0;j<5;++j) {
            const auto& t=tangents[j];
            gradient[j]=2*jac*((1+m2+pair.v)*t.dv_dR-4*pair.m*pair.v*t.dm_dR)/denominator;
            valid=valid && t.ok && std::isfinite(gradient[j]);
        }
        if(valid)return true;
    }
    return false;
}

}
