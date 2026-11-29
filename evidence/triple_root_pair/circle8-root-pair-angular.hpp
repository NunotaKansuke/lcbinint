#pragma once
#include "root_pair.hpp"
#include "critical_pair.hpp"
#include "radius_terms.hpp"
#include "gradient_angular_chart.hpp"
namespace lcbinint::algebraic_boundary::triple::shape_gradient_detail {
template<int N> struct PairIntegral {double flux=0;std::array<double,N> gradient{};};
// Re-express the same critical pair in a new frozen half-angle chart.
// This carries its eight RHS and deflated quartic without another root solve.
template<int N> bool move_pair(const root_pair_detail::Arc<N>& original,double basis,
        double R,const Geometry& p,const std::array<double,N>& motion,
        std::optional<root_pair_detail::Coefficients<N>>* coefficients,
        const root_pair_detail::RadialCache<N>* radial,root_pair_detail::Arc<N>& out) {
    using J=root_pair_detail::Jet<N>;const double pi=std::acos(-1.);
    const double angle=std::remainder(basis-original.center,2*pi);
    if(std::abs(angle)<1e-14){out=original;out.center=basis;return true;}
    if(!out.configure(R,p,basis,motion,coefficients,radial))return false;
    const double kappa=std::tan(angle*.5),f=1+kappa*kappa;
    const J a=J(1)+J(kappa)*original.pair.mean;
    const J den=a*a-J(kappa*kappa)*original.pair.square,inverse=root_pair_detail::inverse(den);
    out.pair.mean=((original.pair.mean-J(kappa))*a-J(kappa)*original.pair.square)*inverse;
    out.pair.square=original.pair.square*J(f*f)*inverse*inverse;
    const J prefactor=den*J(1/(f*f*f));
    std::array<double,5> power{};power[0]=1;for(int j=1;j<5;++j)power[j]=power[j-1]*kappa;
    for(int i=0;i<5;++i) {
        J q;
        for(int j=0;j<5;++j) {
            double weight=0;for(int a=std::max(0,i-(4-j));a<=std::min(i,j);++a)
                weight+=root_pair_detail::binomial(j,a)*root_pair_detail::binomial(4-j,i-a)*power[j-a]*power[i-a]*((i-a)%2?-1:1);
            q.value+=weight*original.pair.quotient[j].value;
            for(int k=0;k<N;++k)q.dp[k]+=weight*original.pair.quotient[j].dp[k];
        }
        out.pair.quotient[i]=q*prefactor;
    }
    out.half_width=std::sqrt(std::abs(out.pair.square.value));out.pair.valid=true;
    return out.half_width>0 && std::isfinite(out.half_width);
}
// Only critical geometry selects this route. Ordinary arcs retain their
// incumbent kernel. A local failure retains the discovered minima for the
// incumbent repair, including its existing quadrature and precision policy.
template<int N,class Ray,class Work> std::optional<PairIntegral<N>> critical_arc(
        const Ray& ray,double R,const Geometry& p,double lo,double hi,bool physical_ends,
        const std::array<double,N>& motion,Work& work,
        std::optional<root_pair_detail::Coefficients<N>>& coefficients,
        std::unique_ptr<root_pair_detail::RadialCache<N>>* shared_radial,
        std::optional<AngularChart>& retained,int quadrature_order=8) {
    retained=complex_arc_geometry(ray,R,p,lo,hi,physical_ends,work,16,12,false);
    if(!retained || !retained->valid)return std::nullopt;
    if(shared_radial && !*shared_radial)*shared_radial=std::make_unique<root_pair_detail::RadialCache<N>>(p);
    const auto* radial=shared_radial?shared_radial->get():nullptr;
    PairIntegral<N> result;const double pi=std::acos(-1.);const auto& rule=gauss_rule(quadrature_order);
    for(std::size_t j=0;j<retained->minima.size();++j) {
        auto& minimum=retained->minima[j];root_pair_detail::Arc<N> canonical;
        if(!canonical.configure(R,p,minimum.center,motion,&coefficients,radial))return std::nullopt;
        auto model=root_pair_detail::complex_model(canonical,R,p,minimum.center,minimum.scale,minimum.phi,minimum.error,*coefficients,work);
        if(!model)return std::nullopt;
        const double lower=j?(retained->minima[j-1].center+minimum.center)*.5:lo;
        const double upper=j+1<retained->minima.size()?(minimum.center+retained->minima[j+1].center)*.5:hi;
        const int pieces=std::max(1,int(std::ceil((upper-lower)/(pi*.5))));
        for(int piece=0;piece<pieces;++piece) {
            const double a=lower+(upper-lower)*piece/pieces,b=lower+(upper-lower)*(piece+1)/pieces;
            const double c=minimum.center+2*pi*std::round(((a+b)*.5-minimum.center)/(2*pi));
            double basis=c;
            if(std::max(std::abs(a-c),std::abs(b-c))>pi*.75)basis=(std::min(a,c)+std::max(b,c))*.5;
            root_pair_detail::Arc<N> active;
            if(!move_pair<N>(*model,basis,R,p,motion,&coefficients,radial,active))return std::nullopt;
            const double tl=std::tan((a-basis)*.5),th=std::tan((b-basis)*.5);
            const double m=active.pair.mean.value,h=active.half_width;
            const double ulo=std::asinh((tl-m)/h),uhi=std::asinh((th-m)/h);
            if(!(uhi>ulo) || !std::isfinite(uhi-ulo) || uhi-ulo>64)return std::nullopt;
            const int cells=std::max(1,int(std::ceil(uhi-ulo)));
            for(int cell=0;cell<cells;++cell) {
                const FoldRadialMap map{ulo+(uhi-ulo)*cell/cells,ulo+(uhi-ulo)*(cell+1)/cells,
                    physical_ends&&j==0&&piece==0&&cell==0,
                    physical_ends&&j+1==retained->minima.size()&&piece+1==pieces&&cell+1==cells};
                for(std::size_t k=0;k<rule.x.size();++k) {
                    const auto u=map(rule.x[k]);const double delta=h*std::sinh(u[0]);
                    root_pair_detail::Jet<N> value;
                    if(!active.critical_density(delta,delta*delta-active.pair.square.value,value))return std::nullopt;
                    ++work.evaluations;const double weight=rule.w[k]*u[1];result.flux+=weight*value.value;
                    for(int i=0;i<N;++i)result.gradient[i]+=weight*value.dp[i];
                }
            }
        }
    }
    return result;
}
} // namespace lcbinint::algebraic_boundary::triple::shape_gradient_detail
