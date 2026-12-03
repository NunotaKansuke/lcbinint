#pragma once
#include "far_field_bound.hpp"
#include "binary_quadrupole.hpp"
#include <array>

namespace lcbinint::magnification::far_field {
using C = std::complex<double>;
inline C reciprocal(C z) { return std::conj(z)/std::norm(z); }

template<std::size_t N> struct Packet {
    double point=0, value=0, bound=0, radius_gradient=0;
    C source_gradient{};
    std::array<double,N> mass_gradient{};
    std::array<C,N> lens_gradient{};
};

// The disk bound separates the physical branches: one major image and one
// negative image per pole. Solve in offsets from the source/owning pole so
// a faint image never loses its displacement to coordinate subtraction.
template<std::size_t N>
bool evaluate(const std::array<C,N>& lens,const std::array<double,N>& mass,
              C source,double rho,double limb,double tol,Packet<N>& result) {
    double distance=INFINITY, separation=INFINITY;
    for(std::size_t j=0;j<N;++j){
        const C q=source-lens[j];
        distance=std::min(distance,projected_distance({q.real(),q.imag()}));
        if(!(distance>4 && mass[j]>0 && std::isfinite(distance)))return false;
        for(std::size_t i=0;i<j;++i){
            const C diff=lens[i]-lens[j];
            separation=std::min(separation,projected_distance({diff.real(),diff.imag()}));
        }
    }
    // Use the local quadratic disk expansion only for small sources.
    if(!(rho>0 && rho<.01*std::min(distance,separation) && limb>=0 && limb<=1))return false;
    result.bound=far_field_excess_bound(distance,separation,rho);
    if(!(result.bound<=tol && std::isfinite(result.bound)))return false;
    const double factor=autodiff::binary_quadrupole_limb_factor(limb);
    const double weight=factor*rho*rho;
    for(std::size_t owner=0;owner<=N;++owner){
        const bool major=owner==N;
        const C origin=major?source:lens[owner], target=source-origin;
        C offset{};
        std::array<C,N> base,u;
        C incident=target;
        for(std::size_t j=0;j<N;++j){
            base[j]=origin-lens[j];
            if(j!=owner)incident+=mass[j]*std::conj(reciprocal(base[j]));
        }
        offset=major?incident:-mass[owner]*std::conj(reciprocal(incident));
        C f1;
        double det=0;
        for(int step=0;;++step){
            C residual=target-offset;
            f1={};
            for(std::size_t j=0;j<N;++j){
                u[j]=reciprocal(base[j]+offset);
                residual+=mass[j]*std::conj(u[j]);
                f1+=mass[j]*u[j]*u[j];
            }
            det=1-std::norm(f1);
            if(!(major?det>0:det<0))return false;
            const C dz=(residual-std::conj(f1*residual))/det;
            if(std::abs(dz)<=2e-14*std::abs(offset) &&
               std::abs(residual)<=2e-14*(1+std::abs(target)))break;
            if(step==7 || !std::isfinite(dz.real()+dz.imag()))return false;
            offset+=dz;
        }
        if(!(std::abs(offset)<(major?1.01:std::min(.5*separation,1.))))return false;
        // Reverse differential of the signed quadrupole image formula, in
        // physical mass and lens coordinates. Accumulate every parameter
        // from this single image solution.
        C f2{},f3{},f4{};
        for(std::size_t j=0;j<N;++j){
            const C cube=mass[j]*u[j]*u[j]*u[j];
            f2-=2.*cube;f3+=6.*cube*u[j];f4-=24.*cube*u[j]*u[j];
        }
        const C k=std::conj(f1),k2=k*k,k3=k2*k;
        const double h=6.-6.*det+det*det, f2sq=std::norm(f2);
        const double num=h*f2sq-6.*(f2*f2*k3).real()-2.*det*(f3*k2).real();
        const double inv=1./std::abs(det), inv2=inv*inv;
        const double scale=.5*inv*inv2*inv2, curvature=scale*num;
        const C w1=(2.*inv/det)*k+weight*scale*(std::conj(-18.*f2*f2*k2-4.*det*f3*k)-
            2.*(f2sq*(2.*det-6.)-2.*(f3*k2).real()-5.*num/det)*k);
        const C w2=weight*scale*(2.*h*std::conj(f2)-12.*f2*k3);
        const C w3=(-2.*weight*scale*det)*k2;
        const C root=w1*f2+w2*f3+w3*f4, src=(root-std::conj(root*k))/det;
        result.point+=inv;result.value+=inv+weight*curvature;
        result.source_gradient+=std::conj(src);
        result.radius_gradient+=2.*factor*rho*curvature;
        for(std::size_t j=0;j<N;++j){
            const C v=u[j],v2=v*v,v3=v2*v;
            result.mass_gradient[j]+=(src*std::conj(v)+v2*(w1+v*(-2.*w2+6.*v*w3))).real();
            result.lens_gradient[j]+=mass[j]*std::conj(std::conj(src)*v2+
                v3*(2.*w1+v*(-6.*w2+24.*v*w3)));
        }
    }
    if(!(result.value>=1 && result.value-1<=result.bound &&
        std::isfinite(result.source_gradient.real()+result.source_gradient.imag()+result.radius_gradient)))return false;
    for(std::size_t j=0;j<N;++j)if(!std::isfinite(result.mass_gradient[j]+
        result.lens_gradient[j].real()+result.lens_gradient[j].imag()))return false;
    return true;
}
}
