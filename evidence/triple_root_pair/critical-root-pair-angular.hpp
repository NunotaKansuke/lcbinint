#pragma once
#include "root_pair.hpp"
#include "critical_pair.hpp"
#include "radius_terms.hpp"
#include "gradient_angular_chart.hpp"
namespace lcbinint::algebraic_boundary::triple::shape_gradient_detail {
template<int N> struct PairIntegral {double flux=0;std::array<double,N> gradient{};};
struct PairBoundary {
    root_pair_detail::Arc<8> arc;
    double lo=0,hi=0,left_radial=0,right_radial=0,left_slope=0,right_slope=0,flux=0;
    std::array<double,8> gradient{},left_motion{},right_motion{};
};
template<class Ray> std::optional<PairBoundary> paired_boundary(const Ray& ray,double R,const Geometry& p,
        double lo,double hi,const std::array<double,8>& motion,bool with_limb,
        std::optional<root_pair_detail::Coefficients<8>>& coefficients,
        const root_pair_detail::RadialCache<8>* radial) {
    PairBoundary out;
    if(!out.arc.initialize(R,p,lo,hi,motion,&coefficients,false,radial))return std::nullopt;
    const auto& pair=out.arc.pair;const double m=pair.mean.value,v=pair.square.value,h=out.arc.half_width;
    const double tl=m-h,th=m+h;
    out.lo=2*std::atan(tl)+out.arc.center;out.hi=2*std::atan(th)+out.arc.center;
    double error=0;const auto left=ray.template sample<false>(out.lo,error);
    if(!(left.dtheta>0 && std::abs(left.phi)+error<1e-7*left.dtheta*(hi-lo)))return std::nullopt;
    const auto right=ray.template sample<false>(out.hi,error);
    if(!(right.dtheta<0 && std::abs(right.phi)+error<-1e-7*right.dtheta*(hi-lo)))return std::nullopt;
    out.left_radial=-left.dR/left.dtheta;out.right_radial=-right.dR/right.dtheta;
    out.left_slope=left.dtheta;out.right_slope=right.dtheta;
    const double D=1+m*m-v,width=2*std::atan2(2*h,D),den=D*D+4*v;
    out.flux=R*width;
    for(int j=0;j<8;++j) {
        const double dm=pair.mean.dp[j],dv=pair.square.dp[j];
        const double width_p=2*((1+m*m+v)*dv-4*v*m*dm)/(h*den);
        out.gradient[j]=motion[j]*width+R*width_p;
        if(!std::isfinite(out.gradient[j]))return std::nullopt;
        if(with_limb) {
            out.left_motion[j]=2*(dm-dv/(2*h))/(1+tl*tl)-out.left_radial*motion[j];
            out.right_motion[j]=2*(dm+dv/(2*h))/(1+th*th)-out.right_radial*motion[j];
            if(!std::isfinite(out.left_motion[j]) || !std::isfinite(out.right_motion[j]))return std::nullopt;
        }
    }
    return out;
}
// Existing topology is retained. An arithmetic/chart failure declines only
// this arc, leaving the incumbent endpoint transport available to the caller.
template<int N,class Ray,class Work> std::optional<PairIntegral<N>> paired_arc(
        const Ray& ray,double R,const Geometry& p,double lo,double hi,int level,
        const std::array<double,N>& motion,Work& work,
        std::optional<root_pair_detail::Coefficients<N>>* cache=nullptr,double value_gate=5e-6,
        const root_pair_detail::RadialCache<N>* radial=nullptr,
        std::optional<AngularChart>* retained=nullptr,
        const root_pair_detail::Arc<N>* prepared=nullptr) {
    std::optional<AngularChart> discovered;
    auto& chart=retained?*retained:discovered;
    chart=complex_arc_geometry(ray,R,p,lo,hi,true,work,16,12,false);
    std::optional<root_pair_detail::Arc<N>> owned;
    if(!prepared){owned.emplace();if(!owned->initialize(R,p,lo,hi,motion,cache,!chart,radial,!chart))return std::nullopt;prepared=&*owned;}
    const auto& arc=*prepared;
    if(chart) {
        if(!chart->valid)return std::nullopt;
        std::optional<root_pair_detail::Coefficients<N>> local_coefficients;
        if(!cache){local_coefficients.emplace(R,p,motion,radial);}
        auto& coefficients=cache?**cache:*local_coefficients;
        PairIntegral<N> result;const auto& rule=gauss_rule(8);
        for(std::size_t j=0;j<chart->minima.size();++j) {
            auto& minimum=chart->minima[j];
            auto model=root_pair_detail::complex_model(arc,R,p,minimum.center,minimum.scale,minimum.phi,minimum.error,coefficients,work);
            if(!model)return std::nullopt;
            const double lower=j?(chart->minima[j-1].center+minimum.center)*.5:lo;
            const double upper=j+1<chart->minima.size()?(minimum.center+chart->minima[j+1].center)*.5:hi;
            const double tl=std::tan((lower-arc.center)*.5),th=std::tan((upper-arc.center)*.5);
            const double m=model->pair.mean.value,h=model->half_width;
            const double ulo=std::asinh((tl-m)/h),uhi=std::asinh((th-m)/h);
            if(!(uhi>ulo) || !std::isfinite(uhi-ulo) || uhi-ulo>64)return std::nullopt;
            const int cells=std::max(1,int(std::ceil(uhi-ulo)));
            for(int cell=0;cell<cells;++cell) {
                const FoldRadialMap map{ulo+(uhi-ulo)*cell/cells,ulo+(uhi-ulo)*(cell+1)/cells,
                    j==0&&cell==0,j+1==chart->minima.size()&&cell+1==cells};
                for(std::size_t k=0;k<rule.x.size();++k) {
                    const auto u=map(rule.x[k]);const double delta=h*std::sinh(u[0]),c=std::cosh(u[0]);
                    root_pair_detail::Jet<N> value;
                    if(!model->critical_density(delta,-model->pair.square.value*c*c,value))return std::nullopt;
                    ++work.evaluations;const double weight=rule.w[k]*u[1];result.flux+=weight*value.value;
                    for(int i=0;i<N;++i)result.gradient[i]+=weight*value.dp[i];
                }
            }
        }
        return result;
    }
    const double half=std::sqrt(arc.pair.square.value);
    // The polynomial is rounded separately from the physical equation.
    // Accept its corrected endpoints only when their displacement is small
    // in the original physical boundary, rather than trusting its residual.
    // Prepared pairs retain their physical endpoint guards.
    if(owned)for(double t:{arc.pair.mean.value-half,arc.pair.mean.value+half}) {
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
    {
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
