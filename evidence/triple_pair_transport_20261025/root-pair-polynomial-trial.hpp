#pragma once
#include "../root_pair.hpp"
#include "geometry.hpp"
#include <optional>
#include <vector>
#include <algorithm>
namespace lcbinint::algebraic_boundary::triple::pair_detail {
using Pair=::lcbinint::algebraic_boundary::RootPair;
struct Equations {double E,O,Em,Ev,Om,Ov;};
// Exact degree-six extension of the binary symmetric pair equations.
// Coefficients d[k] are P^(k)(m)/k!, not finite-difference derivatives.
inline Equations equations(const std::array<double,7>& p,Pair pair) {
    std::array<double,7> d{};
    for(int j=6;j>=0;--j) {
        for(int k=6-j;k>0;--k)d[k]=d[k]*pair.m+d[k-1];
        d[0]=d[0]*pair.m+p[j];
    }
    const double v=pair.v;
    const double E=d[0]+v*(d[2]+v*(d[4]+v*d[6]));
    const double O=d[1]+v*(d[3]+v*d[5]);
    const double Em=d[1]+v*(3*d[3]+v*5*d[5]);
    const double Ev=d[2]+v*(2*d[4]+v*3*d[6]);
    return {E,O,Em,Ev,2*Ev,d[3]+2*v*d[5]};
}
inline bool correct(Pair& pair,const std::array<double,7>& p) {
    for(int iteration=0;iteration<10;++iteration) {
        const auto f=equations(p,pair);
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
    std::optional<std::array<double,7>> coefficients;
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
        if(!coefficients) {
            coefficients=boundary_from_radius(R,p).coefficients;
            double scale=0;for(double c:*coefficients)scale=std::max(scale,std::abs(c));
            if(!(scale>0 && std::isfinite(scale)))break;
            for(auto& c:*coefficients)c/=scale;
        }
        auto pc=*coefficients;
        if(chart)for(int k=0;k<7;++k)pc[k]=k%2?-(*coefficients)[6-k]:(*coefficients)[6-k];
        if(!(std::abs(x)<4 && std::abs(y)<4) || !correct(pair,pc))break;
        const double half=std::sqrt(pair.v),lo=pair.m-half,hi=pair.m+half;
        if(!(std::abs(lo)<4 && std::abs(hi)<4))break;
        out[first]={x<y?lo:hi,chart,true};out[second]={x<y?hi:lo,chart,true};
    }
    return out;
}
}
