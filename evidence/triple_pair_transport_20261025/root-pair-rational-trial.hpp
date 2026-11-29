#pragma once
#include "../root_pair.hpp"
#include "geometry.hpp"
#include <optional>
#include <vector>
#include <algorithm>
namespace lcbinint::algebraic_boundary::triple::pair_detail {
using Pair=::lcbinint::algebraic_boundary::RootPair;
struct Equations {double E,O,Em,Ev,Om,Ov;};
// Exact symmetric arithmetic: f(m +/- sqrt(v)) = e +/- sqrt(v)*o.
// ev/ov differentiate with respect to v at fixed m. Products and quotients
// retain both endpoints without subtracting their almost equal values.
struct Value {double e=0,o=0,ev=0,ov=0;};
inline Value operator+(Value a,Value b){return {a.e+b.e,a.o+b.o,a.ev+b.ev,a.ov+b.ov};}
inline Value operator-(Value a,Value b){return {a.e-b.e,a.o-b.o,a.ev-b.ev,a.ov-b.ov};}
inline Value operator*(double a,Value b){return {a*b.e,a*b.o,a*b.ev,a*b.ov};}
struct Algebra {
    double v;
    Value mul(Value a,Value b) const {
        return {a.e*b.e+v*a.o*b.o,a.e*b.o+a.o*b.e,
            a.ev*b.e+a.e*b.ev+a.o*b.o+v*(a.ov*b.o+a.o*b.ov),
            a.ev*b.o+a.e*b.ov+a.ov*b.e+a.o*b.ev};
    }
    Value square(Value a) const {
        return {a.e*a.e+v*a.o*a.o,2*a.e*a.o,
            2*a.e*a.ev+a.o*a.o+2*v*a.o*a.ov,2*(a.ev*a.o+a.e*a.ov)};
    }
    Value inverse(Value a) const {
        const double den=a.e*a.e-v*a.o*a.o,inv=1/den;
        const double relative=(2*a.e*a.ev-a.o*a.o-2*v*a.o*a.ov)*inv;
        return {a.e*inv,-a.o*inv,(a.ev-a.e*relative)*inv,(-a.ov+a.o*relative)*inv};
    }
};
class Ray {
    double radius_,radial_;
    const Geometry& p_;
public:
    Ray(double R,const Geometry& p):radius_(R),radial_(R-(1-p.m1-p.m2)/R),p_(p){}
    Equations equations(Pair pair,bool chart) const {
        const Algebra a{pair.v};const double m=pair.m,sign=chart?-1:1;
        const Value one{1},t{m,1},t2{m*m+pair.v,2*m,1};
        const auto inverse=a.inverse(one+t2);
        const auto ur=sign*a.mul(one-t2,inverse),ui=(2*sign)*a.mul(t,inverse);
        const auto zr=radius_*ur,zi=radius_*ui;
        auto gr=radial_*ur-Value{p_.X},gi=radial_*ui-Value{p_.Y};
        const double lx[2]={p_.a,p_.bx},ly[2]={0,p_.by},mass[2]={p_.m1,p_.m2};
        for(int j=0;j<2;++j) {
            const auto dr=zr-Value{lx[j]},di=zi-Value{ly[j]};
            const auto inv=a.inverse(a.square(dr)+a.square(di));
            gr=gr-mass[j]*a.mul(dr,inv);gi=gi-mass[j]*a.mul(di,inv);
        }
        const auto f=Value{p_.rho*p_.rho}-a.square(gr)-a.square(gi);
        // These identities hold for every analytic rational f, not only a
        // quartic: E_m=O+2v O_v and O_m=2 E_v. No Taylor truncation.
        return {f.e,f.o,f.o+2*pair.v*f.ov,f.ev,2*f.ev,f.ov};
    }
};
inline bool correct(Pair& pair,const Ray& ray,bool chart) {
    for(int iteration=0;iteration<10;++iteration) {
        const auto f=ray.equations(pair,chart);
        const double det=f.Em*f.Ov-f.Ev*f.Om;
        if(det==0 || !std::isfinite(det))return false;
        const double dm=(f.Ev*f.O-f.Ov*f.E)/det;
        const double dv=(f.Om*f.E-f.Em*f.O)/det;
        if(!std::isfinite(dm) || !std::isfinite(dv) || std::abs(dm)>1 || std::abs(dv)>4)return false;
        const double next_m=pair.m+dm,next_v=pair.v+dv;
        if(next_m==pair.m && next_v==pair.v)break;
        pair.m=next_m;pair.v=next_v;
        if(std::abs(pair.m)>4 || std::abs(pair.v)>4)return false;
        if(pair.v>0 && std::abs(dm)+std::abs(dv)/(2*std::sqrt(pair.v))<
            16*std::numeric_limits<double>::epsilon()*(1+std::abs(pair.m)))break;
    }
    return pair.v>0 && std::isfinite(pair.m) && std::isfinite(pair.v);
}
struct Seed {double coordinate=0;bool chart=false,paired=false;};
template<class Roots> std::vector<Seed> seeds(double R,const Geometry& p,const Roots& roots) {
    std::vector<Seed> out;
    const double pi=std::acos(-1.);
    for(auto root:roots) {
        double t=std::tan((root.lo+(root.hi-root.lo)*.5)*.5);const bool chart=std::abs(t)>1;
        out.push_back({chart?-1/t:t,chart,false});
    }
    const Ray ray(R,p);
    for(std::size_t pass=0;pass<roots.size()/2;++pass) {
        std::size_t first=roots.size(),second=roots.size();double best=.5,delta=0;
        for(std::size_t i=0;i<roots.size();++i)if(!out[i].paired) {
            const auto j=(i+1)%roots.size();if(out[j].paired)continue;
            const double a=roots[i].lo+(roots[i].hi-roots[i].lo)*.5;
            const double b=roots[j].lo+(roots[j].hi-roots[j].lo)*.5;
            const double gap=std::remainder(b-a,2*pi);
            if(std::abs(gap)<best){best=std::abs(gap);first=i;second=j;delta=gap;}
        }
        if(first==roots.size())break;
        // Mark a proposed pair once; a refused proposal keeps scalar seeds.
        const double a=roots[first].lo+(roots[first].hi-roots[first].lo)*.5;
        const bool chart=std::abs(std::tan((a+delta*.5)*.5))>1;
        auto project=[&](double angle){double t=std::tan(angle*.5);return chart?-1/t:t;};
        const double x=project(a),y=project(a+delta);
        Pair pair{(x+y)*.5,(x-y)*(x-y)*.25};
        if(!(std::abs(x)<4 && std::abs(y)<4) || !correct(pair,ray,chart))break;
        const double half=std::sqrt(pair.v),lo=pair.m-half,hi=pair.m+half;
        if(!(std::abs(lo)<4 && std::abs(hi)<4))break;
        out[first]={x<y?lo:hi,chart,true};out[second]={x<y?hi:lo,chart,true};
    }
    return out;
}
}
