#pragma once
#include "lcbinint/magnification/point_source_magnifier.hpp"

#include <array>
#include <cmath>
#include <complex>

namespace lcbinint::magnification {

// Integrate the normal variation of the image boundary on the source rim.
// The caller supplies an angular order to permit independent convergence tests.
// These moments alone cannot certify that the rim misses every caustic.
struct UniformLimbMoments {
    std::array<double,5> gradient{}; // COM source x, y, radius, mass ratio, separation
    double area_magnification=0;
    bool finite=false;
};

inline UniformLimbMoments uniform_limb_moments(const PointSourceMagnifier& solver,
    double separation,double ratio,SourcePosition center,double radius,int order) {
    using C=std::complex<double>;
    UniformLimbMoments result;
    const bool small=ratio<1;
    const double q=small?ratio:1/ratio,a=small?-separation:separation;
    const double m=1/(1+q),n=q*m;
    const double dm=small?-m*m:(m/ratio)*(m/ratio);
    const double da=small?-1:1;
    std::array<double,6> sum{};
    for(int i=0;i<order;++i) {
        const double theta=6.2831853071795864769*(i+.5)/order;
        const C e{std::cos(theta),std::sin(theta)};
        const auto images=solver.binary_images(separation,ratio,
            {center.x+radius*e.real(),center.y+radius*e.imag()});
        if(images.size()!=3 && images.size()!=5)return result;
        for(const auto& image:images) {
            const C z{image.position.x,image.position.y};
            const C b=1./std::conj(z),c=1./(std::conj(z)-a);
            const double weight=1/std::abs(image.jacobian_determinant);
            const auto project=[&](C x){return std::real(std::conj(e)*x);};
            // F(z) = z - m/(zbar-a) - n/zbar - a*m in this solver's chart.
            sum[0]+=weight*e.real();
            sum[1]+=weight*e.imag();
            sum[2]+=weight;
            sum[3]+=weight*dm*project(c-b+a);
            sum[4]+=weight*(da*m)*project(1.+c*c);
            // Green's theorem in the same chart. The image parity converts
            // the oriented area to positive area. J z = z + k conj(z).
            sum[5]+=weight*project(z+(m*c*c+n*b*b)*std::conj(z));
        }
    }
    const double scale=1./(order*radius);
    result.area_magnification=sum[5]*scale;
    for(int j=0;j<5;++j)result.gradient[j]=2*scale*sum[j];
    result.gradient[2]-=2*result.area_magnification/radius;
    result.finite=std::isfinite(result.area_magnification);
    for(const auto g:result.gradient)result.finite=result.finite && std::isfinite(g);
    return result;
}
}
