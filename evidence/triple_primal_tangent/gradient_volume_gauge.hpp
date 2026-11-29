#pragma once
#include "gradient_hermite.hpp"
#include "radial_panel.hpp"
namespace lcbinint::algebraic_boundary::triple::shape_gradient_detail {
struct VolumeGaugeResult {double flux=0;std::array<double,8> gradient{};std::size_t evaluations=0;bool completed=false;};
// Reynolds transport with a normal velocity V=-(1-phi)*phi_p*grad(phi)/D,
// D=|grad(phi)|^2+lambda*phi. On phi=0 this has the exact boundary velocity;
// in the interior D regularizes stationary points. Consequently
// d integral sqrt(phi) = integral sqrt(phi)*[div(V)+phi_p*(G+lambda)/(2D)].
// Unlike phi_p/(2sqrt(phi)), this density vanishes at a regular physical limb.
inline std::array<double,8> volume_gauge_multiplier(const PolarMixedJet& q,double R,double lambda) {
    const double iR=1/R,iR2=iR*iR,G=q.r*q.r+q.t*q.t*iR2,D=G+lambda*q.phi;
    const double dr=2*q.r*q.rr+2*q.t*q.rt*iR2-2*q.t*q.t*iR2*iR+lambda*q.r;
    const double dt=2*q.r*q.rt+2*q.t*q.tt*iR2+lambda*q.t;
    const double lap=q.rr+q.r*iR+q.tt*iR2;
    const double A=(1-q.phi)/D,C=(3*G+lambda)/(2*D)+A*((dr*q.r+dt*q.t*iR2)/D-lap);
    std::array<double,8> out;
    for(int j=0;j<8;++j)out[j]=C*q.p[j]-A*(q.r*q.rp[j]+q.t*q.tp[j]*iR2);
    return out;
}
inline VolumeGaugeResult volume_gauge(const RadialPanel<false>& panel,const Geometry& p) {
    VolumeGaugeResult out;const auto& map=panel.radial_map();const bool weighted=panel.weighted_radial();
    const auto& radial=radial_rule(panel.level(),weighted);
    const auto& limb=weighted?linear_radial_rule(panel.level()):radial;
    const double lambda=1/(p.rho*p.rho);
    for(std::size_t k=0;k<radial.x.size();++k) {
        const auto& seed=panel.retained_radii()[int(k+1)<<(8-panel.level())];if(!seed)return out;
        const double x=radial.x[k],shape=(1-x)*(1+x),R=seed->radius();
        const auto mapped=weighted?FoldRadialMap{map.a,map.b,false,false}(x):map(x);
        const double wR=limb.w[k]*mapped[1]*(weighted?1/shape:1);
        MixedRay ray(R,p);const bool full=seed->topology.roots.empty();
        const int level=std::max(seed->level(),3),n=1<<level;const auto& angular=angular_rule_extended(level);
        for(const auto& arc:seed->topology.arcs) {
            const double half=(arc.hi-arc.lo)*.5,mid=(arc.hi+arc.lo)*.5;
            for(int j=1;j<n;++j) {
                const double t=angular.x[j-1],a_shape=full?1:(1-t)*(1+t);
                const auto q=ray.sample(mid+half*t);++out.evaluations;
                if(!(q.phi>0 && q.roundoff<tangent_phi_roundoff*q.phi))return out;
                const double weight=wR*(full?angular.w[j-1]:angular.norm_w[j-1])*R*half*std::sqrt(q.phi/a_shape);
                const auto multiplier=volume_gauge_multiplier(q,R,lambda);
                out.flux+=weight;
                for(int m=0;m<8;++m){if(!std::isfinite(multiplier[m]))return out;out.gradient[m]+=weight*multiplier[m];}
            }
        }
    }
    out.completed=true;return out;
}
}
