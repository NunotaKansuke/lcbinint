#pragma once
#include "lcbinint/types.hpp"
#include <array>
#include <algorithm>
#include <cmath>
#include <limits>

namespace lcbinint::magnification::detail {
namespace source_disk {
constexpr double padding=512.0*std::numeric_limits<double>::epsilon();
struct Ball {
    Complex center{};
    double radius=0.0;
    double upper() const {return std::abs(center)+radius;}
};
inline Ball operator+(Ball a,Ball b) {
    const auto c=a.center+b.center;
    return {c,a.radius+b.radius+padding*(1.0+std::abs(a.center)+std::abs(b.center))};
}
inline Ball operator-(Ball a,Ball b) {return a+Ball{-b.center,b.radius};}
inline Ball operator*(Ball a,Ball b) {
    const auto c=a.center*b.center;
    const double bound=a.upper()*b.upper();
    return {c,std::abs(a.center)*b.radius+std::abs(b.center)*a.radius+
        a.radius*b.radius+padding*(1.0+bound)};
}
// Q=(z-y)HN-DN+a*m2*D^2, D=z(z-a), N=conj(y)D+z-a*m2,
// H=N-aD. For |dy|<=R, bound Q(y+dy)-Q(y) on an image disk.
inline double perturbation(double a,double m2,Complex y,Complex z,double radius,double R) {
    const Ball Z{z,radius}, A{a}, Y{y}, YC{std::conj(y)};
    const auto D=Z*(Z-A), N=YC*D+Z-Ball{a*m2}, H=N-A*D;
    const auto T=Z-Y, E=D*(H+N), F=D*D;
    return R*((T*E-F).upper()+(H*N).upper())+
        R*R*((T*F).upper()+E.upper())+R*R*R*F.upper();
}
}

// Five disjoint Rouche disks retain all five elimination roots over the
// source disk. A physical fold/cusp would require a multiple root, so no
// caustic can enter this disk. Unknown or ill-conditioned cases refuse.
inline bool binary_source_disk_regular(double a,double m2,Complex y,
    const std::array<Complex,6>& coefficients,const std::array<Complex,5>& roots,double R)
{
    using namespace source_disk;
    if(!(R>0.0 && m2>0.0) || !std::isfinite(R+a+m2+std::abs(y)))return false;
    const double leading=std::abs(coefficients[5]);
    if(!(leading>0.0 && std::isfinite(leading)))return false;
    std::array<Complex,6> reconstructed{};std::array<double,6> envelope{};
    reconstructed[0]=coefficients[5];envelope[0]=leading;
    int degree=0;
    for(auto root:roots) {
        const double size=std::abs(root);if(!std::isfinite(size))return false;
        for(int j=degree+1;j>=0;--j) {
            reconstructed[j]=(j>0?reconstructed[j-1]:Complex{})-
                (j<=degree?root*reconstructed[j]:Complex{});
            envelope[j]=(j>0?envelope[j-1]:0.0)+(j<=degree?size*envelope[j]:0.0);
        }
        ++degree;
    }
    // Also cover cancellation during formation of the nominal coefficients.
    const double scale=1.0+std::abs(a)+std::abs(y);
    const double formation=64.0*padding*std::pow(scale,5);
    std::array<double,6> errors{};
    for(int j=0;j<6;++j)errors[j]=std::abs(coefficients[j]-reconstructed[j])+
        formation+padding*(std::abs(coefficients[j])+envelope[j]);
    for(int i=0;i<5;++i) {
        std::array<double,4> gaps{};int n=0;double derivative=leading,limit=INFINITY;
        for(int j=0;j<5;++j)if(i!=j) {
            const double gap=std::abs(roots[i]-roots[j]);gaps[n++]=gap;
            derivative*=gap;limit=std::min(limit,0.45*gap);
        }
        if(!(derivative>0.0 && limit>0.0))return false;
        auto error=[&](double radius) {
            const double z=std::abs(roots[i])+radius;double out=errors[5];
            for(int j=4;j>=0;--j)out=out*z+errors[j];
            return out+perturbation(a,m2,y,roots[i],radius,R);
        };
        double radius=std::max(padding*(1.0+std::abs(roots[i])),1.5*error(0.0)/derivative);
        bool proved=false;
        for(int attempt=0;attempt<12 && radius<=limit;++attempt,radius*=1.6) {
            double lower=leading*radius;
            for(double gap:gaps)lower*=gap-radius;
            const double upper=error(radius);
            if(std::isfinite(lower+upper) && lower*(1.0-padding)>upper*(1.0+padding)) {
                proved=true;break;
            }
        }
        if(!proved)return false;
    }
    return true;
}
}
