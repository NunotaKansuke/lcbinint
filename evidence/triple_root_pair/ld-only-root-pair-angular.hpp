#pragma once
#include "root_pair.hpp"
#include "radius_terms.hpp"
#include "gradient_angular_chart.hpp"
namespace lcbinint::algebraic_boundary::triple::shape_gradient_detail {
template<int N> struct PairIntegral {double flux=0;std::array<double,N> gradient{};};
// Existing topology is retained. An arithmetic/chart failure declines only
// this arc, leaving the incumbent endpoint transport available to the caller.
template<int N,class Ray,class Work> std::optional<PairIntegral<N>> paired_arc(
        const Ray& ray,double R,const Geometry& p,double lo,double hi,int level,
        const std::array<double,N>& motion,Work& work,
        std::optional<root_pair_detail::Coefficients<N>>* cache=nullptr,double value_gate=5e-6,
        const root_pair_detail::RadialCache<N>* radial=nullptr,
        std::optional<AngularChart>* retained=nullptr) {
    std::optional<AngularChart> discovered;
    auto& chart=retained?*retained:discovered;
    chart=complex_arc_geometry(ray,R,p,lo,hi,true,work);
    root_pair_detail::Arc<N> arc;
    if(!arc.initialize(R,p,lo,hi,motion,cache,!chart,radial))return std::nullopt;
    const double half=std::sqrt(arc.pair.square.value);
    // The polynomial is rounded separately from the physical equation.
    // Accept its corrected endpoints only when their displacement is small
    // in the original physical boundary, rather than trusting its residual.
    for(double t:{arc.pair.mean.value-half,arc.pair.mean.value+half}) {
        const double theta=2*std::atan(t)+arc.center;
        double error=0;const auto q=ray.template sample<false>(theta,error);
        if(!(std::abs(q.phi)+error<1e-7*std::abs(q.dtheta)*(hi-lo)))return std::nullopt;
    }
    for(double x:{-.7,0.,.7}) {
        root_pair_detail::Jet<N> value;if(!arc.density(x,value))return std::nullopt;
        const double t=arc.pair.mean.value+half*x,theta=2*std::atan(t)+arc.center;
        double error=0;const auto q=ray.template sample<false>(theta,error);
        if(!(q.phi>0 && error<1e-6*q.phi))return std::nullopt;
        const double expected=R*std::sqrt(q.phi)*2*half/((1+t*t)*std::sqrt((1-x)*(1+x)));
        if(std::abs(value.value-expected)>2e-7*std::abs(expected))return std::nullopt;
    }
    PairIntegral<N> out;
    auto add=[&](double x,double weight) {
        root_pair_detail::Jet<N> value;if(!arc.density(x,value))return false;
        ++work.evaluations;out.flux+=weight*value.value;
        for(int k=0;k<N;++k)out.gradient[k]+=weight*value.dp[k];return true;
    };
    if(chart) {
        if(!chart->valid)return std::nullopt;
        for(const auto& node:chart->nodes) {
            const double t=std::tan((node.theta-arc.center)*.5);
            const double x=(t-arc.pair.mean.value)/half,shape=(1-x)*(1+x);
            if(!(shape>0) || !add(x,node.jac*node.weight*(1+t*t)/(2*half)*std::sqrt(shape)))return std::nullopt;
        }
    } else {
        // The nested angular frontier is selected by the value only.
        // Upgrades insert new nodes; all prior values and RHS stay retained.
        if(level>6)return std::nullopt;
        struct Node {double value;std::array<double,N> derivative;};
        std::array<Node,63> samples;PairIntegral<N> previous;
        const auto sum=[&](int ell) {
            PairIntegral<N> result;const auto& rule=angular_rule_extended(ell);
            for(int k=1;k<(1<<ell);++k) {
                const auto& node=samples[(k<<(6-ell))-1];const double weight=rule.norm_w[k-1];
                result.flux+=weight*node.value;
                for(int j=0;j<N;++j)result.gradient[j]+=weight*node.derivative[j];
            }
            return result;
        };
        for(int ell=3;ell<=6;++ell) {
            const auto& rule=angular_rule_extended(ell);
            for(int k=1;k<(1<<ell);++k)if(ell==3 || (k&1)) {
                root_pair_detail::Jet<N> value;
                if(!arc.density(rule.x[k-1],value))return std::nullopt;
                ++work.evaluations;samples[(k<<(6-ell))-1]={value.value,value.dp};
            }
            auto high=sum(ell);const auto low=ell==3?sum(2):previous;
            if(2*std::abs(high.flux-low.flux)<=value_gate*std::abs(high.flux) &&
               (ell>3 || arc.disk_resolved(2))){out=high;break;}
            previous=high;if(ell==6)return std::nullopt;
        }
    }
    if(!std::isfinite(out.flux))return std::nullopt;
    for(double d:out.gradient)if(!std::isfinite(d))return std::nullopt;
    return out;
}
} // namespace lcbinint::algebraic_boundary::triple::shape_gradient_detail
