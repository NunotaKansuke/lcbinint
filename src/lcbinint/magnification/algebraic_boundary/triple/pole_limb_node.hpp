#pragma once
#include "local_precision.hpp"

namespace lcbinint::algebraic_boundary::triple::shape_gradient_detail {

// Enclose the physical node in lens-relative coordinates. Near the real
// axis, R*cos(theta)-a loses the entire displacement if evaluated globally.
// Keep the promoted endpoint map, and accept this evaluation only when the
// flux and every transported tangent have tight enclosures.
class PoleLimbArc {
    using Q=local_precision::Q;
    using I=interval_detail::Interval<double>;
    using C=coefficient_detail::C<I>;
    I radius_,half_,radial_,radial_derivative_,inv_radius_,inv_rho2_;
    std::array<I,8> mid_motion_,half_motion_;
    double tolerance_;

    static I enclose(Q x) {
        const double v=double(x);
        return {Q(v)>x?std::nextafter(v,-INFINITY):v,Q(v)<x?std::nextafter(v,INFINITY):v};
    }
    static I norm(C z){return physical_detail::square_value(z.re)+physical_detail::square_value(z.im);}
    bool midpoint(I v,double scale,double& result)const {
        if(!v.valid())return false;
        result=.5*v.lo+.5*v.hi;
        const double bound=tolerance_*(std::abs(result)+scale);
        return std::isfinite(result) && std::isfinite(bound) && v.hi-v.lo<=bound;
    }
public:
    PoleLimbArc(double r,const Geometry& p,Q half,const std::array<Q,8>& mid_motion,
                const std::array<Q,8>& half_motion,double gate):radius_(r),half_(enclose(half)),
                tolerance_(std::min(1e-10,1e-4*gate)) {
        inv_radius_=physical_detail::reciprocal_value(radius_);
        const I primary=(I(1)-I(p.m1)-I(p.m2))*inv_radius_;
        radial_=radius_-primary;radial_derivative_=I(1)+primary*inv_radius_;
        inv_rho2_=physical_detail::reciprocal_value(physical_detail::square_value(I(p.rho)));
        for(int j=0;j<8;++j){mid_motion_[j]=enclose(mid_motion[j]);half_motion_[j]=enclose(half_motion[j]);}
    }
    bool node(Q theta,double x,double shape,const Geometry& p,const std::array<double,8>& motion,
              double& flux,std::array<double,8>& tangent)const {
        using physical_detail::real_scale;
        using physical_detail::square_value;
        using physical_detail::reciprocal_value;
        const I t=enclose(theta),t2=square_value(t);
        // Taylor remainders for sin(t)-t and cos(t)-1+t^2/2.
        const double T=std::max(std::abs(t.lo),std::abs(t.hi));
        const double se=(I(T)*t2).hi,ce=square_value(t2).hi;
        const I sn=t+I(-se,se),cm1=-I(.5)*t2+I(-ce,ce);
        const C u{I(1)+cm1,sn};
        C g=real_scale(u,radial_)-C{I(p.X),I(p.Y)},shear{};
        const std::array<double,2> lx{p.a,p.bx},ly{0,p.by},mass{p.m1,p.m2};
        std::array<C,2> inv,shear_term;
        for(int j=0;j<2;++j) {
            const C d{(radius_-I(lx[j]))+radius_*cm1,radius_*sn-I(ly[j])};
            const I d2=norm(d);
            if(!physical_detail::positive_value(d2))return false;
            inv[j]=real_scale(d,reciprocal_value(d2));
            shear_term[j]=real_scale(physical_detail::complex_square(inv[j]),I(mass[j]));
            g=g-real_scale(inv[j],I(mass[j]));shear=shear+shear_term[j];
        }
        const I n=norm(g),phi=I(1)-n*inv_rho2_;
        const I root2=phi*reciprocal_value(I(shape));
        if(!physical_detail::positive_value(root2))return false;
        const I root(interval_detail::down(std::sqrt(root2.lo)),interval_detail::up(std::sqrt(root2.hi)));
        const I area=radius_*half_;
        if(!midpoint(area*root,0,flux))return false;
        const C adj=real_scale(g,I(-2)*inv_rho2_);
        auto derivative=[&](C v){return adj.re*v.re+adj.im*v.im;};
        const C us=coefficient_detail::conj(u)*shear;
        const C az=real_scale(u,radial_)-real_scale(us,radius_);
        const I dr=derivative(real_scale(u,radial_derivative_)+us),dt=derivative({-az.im,az.re});
        const C primary=real_scale(u,inv_radius_);
        const std::array<I,8> dp{-adj.re,-adj.im,I(2)*n*inv_rho2_*reciprocal_value(I(p.rho)),
            derivative(primary-inv[0]),derivative(primary-inv[1]),-derivative(shear_term[0]),
            -derivative(shear_term[1]),derivative({-shear_term[1].im,shear_term[1].re})};
        const I A=area*reciprocal_value(I(2)*root*I(shape)),B=half_*root+A*dr;
        const I Ctheta=A*dt,D=radius_*root+Ctheta*I(x);
        const double scale=p.rho*p.rho/std::max(1.,radius_.hi);
        for(int j=0;j<8;++j) {
            const I total=A*dp[j]+B*I(motion[j])+Ctheta*mid_motion_[j]+D*half_motion_[j];
            if(!midpoint(total,scale,tangent[j]))return false;
        }
        return true;
    }
};
}
