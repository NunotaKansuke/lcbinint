#pragma once
#include "physical_jet.hpp"
#include "../poly_roots.hpp"
namespace lcbinint::algebraic_boundary::triple::shape_gradient_detail {
// Holomorphic extension of the existing physical event jet. Complex roots
// choose quadrature coordinates only; real support/count proofs remain primal.
namespace binary_complex_detail {
using Z=::lcbinint::algebraic_boundary::Cplx<double>;
inline Z operator-(Z z){return {-z.re,-z.im};}
inline Z operator-(double a,Z z){return {a-z.re,-z.im};}
inline Z operator*(double a,Z z){return {a*z.re,a*z.im};}
inline Z operator*(Z z,double a){return a*z;}
inline Z& operator+=(Z& a,Z b){a.re+=b.re;a.im+=b.im;return a;}
inline Z& operator-=(Z& a,Z b){a.re-=b.re;a.im-=b.im;return a;}
inline Z conjugate(Z z){return {z.re,-z.im};}
inline Z reciprocal(Z z){const double n=::lcbinint::algebraic_boundary::cabs2(z);if(n>32*std::numeric_limits<double>::min()&&std::isfinite(n))return ::lcbinint::algebraic_boundary::cdiv_fast(Z(1),z);return ::lcbinint::algebraic_boundary::crecip(z);}
inline Complex pack(Z z){return {z.re,z.im};}
#if defined(__SSE2__)
using TwoDoubles=double __attribute__((vector_size(16)));
using TwoComplex=::lcbinint::algebraic_boundary::Cplx<TwoDoubles>;
inline TwoComplex lanes(Z a,Z b){return {TwoDoubles{a.re,b.re},TwoDoubles{a.im,b.im}};}
inline Z lane(TwoComplex z,int j){return {z.re[j],z.im[j]};}
inline TwoComplex times(TwoComplex z,double factor){return {z.re*factor,z.im*factor};}
inline TwoComplex reciprocal_lanes(TwoComplex z){
 const auto norm=z.re*z.re+z.im*z.im;
 const auto safe=[](double x){return x>32*std::numeric_limits<double>::min() && std::isfinite(x);};
 if(!safe(norm[0]) || !safe(norm[1]))return lanes(reciprocal(lane(z,0)),reciprocal(lane(z,1)));
 const TwoDoubles inv=TwoDoubles{1.,1.}/norm;
 return {z.re*inv,(-z.im)*inv};
}
#endif
template<class T> struct FactorJet {T g,gr,gt,gtt,grt;};

inline Z times(Z z,double factor){return factor*z;}
#if defined(__SSE2__)
inline TwoComplex reciprocal(TwoComplex z){return reciprocal_lanes(z);}
#endif

// At complex radius the two factors are independent analytic functions.
// Both satisfy the same derivative formulas with opposite angular phases.
template<class T> FactorJet<T> factor_jet(T radial,T radialR,T unit,T other_unit,T other_z,
        T source,T phase,const std::array<T,2>& poles,const Geometry& p){
 const auto base=radial*unit,baseR=radialR*unit;
 auto g=base-source;
 T shear{},third{};
 const std::array<double,2> masses{p.m1,p.m2};
 for(int k=0;k<2;++k){
  const auto inverse=reciprocal(other_z-poles[k]);
  const auto deflection=times(inverse,masses[k]),square=deflection*inverse;
  g=g-deflection;shear=shear+square;third=third+square*inverse;
 }
 const auto rs=other_unit*shear,zs=other_z*shear;
 return {g,baseR+rs,phase*(base-zs),
         times(base,-1)-zs+times(other_z,2)*other_z*third,
         phase*(baseR-rs+times(other_z,2)*other_unit*third)};
}

inline physical_detail::Jet<Complex> event(Complex r,Complex t,const Geometry& p,bool chart){
 const Z radius(r.real(),r.imag()),u(t.real(),t.imag()),one(1),i(0,1);
 const Z u2=u*u,inv=reciprocal(one+u2),ri=reciprocal(radius);
 const double sign=chart?-1.:1.,primary=1-p.m1-p.m2;
 const Z w=sign*(one-u2+2.*i*u)*inv,wb=sign*(one-u2-2.*i*u)*inv;
 const Z radial=radius-primary*ri,radialR=one+primary*ri*ri;
 const Z source(p.X,p.Y),lens1(p.a),lens2(p.bx,p.by);
 FactorJet<Z> a,b;
#if defined(__SSE2__)
 const auto both=factor_jet(lanes(radial,radial),lanes(radialR,radialR),lanes(w,wb),lanes(wb,w),
     lanes(radius*wb,radius*w),lanes(source,conjugate(source)),lanes(i,-i),
     {lanes(lens1,lens1),lanes(conjugate(lens2),lens2)},p);
 const auto extract=[&](int j){return FactorJet<Z>{lane(both.g,j),lane(both.gr,j),lane(both.gt,j),
                                                   lane(both.gtt,j),lane(both.grt,j)};};
 a=extract(0);b=extract(1);
#else
 a=factor_jet(radial,radialR,w,wb,radius*wb,source,i,{lens1,conjugate(lens2)},p);
 b=factor_jet(radial,radialR,wb,w,radius*w,conjugate(source),-i,{lens1,lens2},p);
#endif
 const Z ft=-(a.gt*b.g+a.g*b.gt),theta_t=2.*inv;
 physical_detail::Jet<Complex> out;
 out.v=pack(p.rho*p.rho-a.g*b.g);out.r=pack(-(a.gr*b.g+a.g*b.gr));
 out.t=pack(ft*theta_t);
 out.rt=pack(-(a.grt*b.g+a.gr*b.gt+a.gt*b.gr+a.g*b.grt)*theta_t);
 out.tt=pack(-(a.gtt*b.g+2.*a.gt*b.gt+a.g*b.gtt)*theta_t*theta_t-ft*4.*u*inv*inv);
 return out;
}

}
inline physical_detail::Jet<Complex> complex_event(Complex radius,Complex coordinate,const Geometry& p,bool chart) {
 return binary_complex_detail::event(radius,coordinate,p,chart);
}
struct RadialComplexPair {double center,scale;std::array<double,8> center_motion{},scale_motion{};bool material=false;};
// Holomorphic stationary-root transport: F=0, F_t=0 implies R_p=-F_p/F_R.
// Conjugate-looking factors here are independent analytic factors, not a
// conjugation of the complex radius. This is the extension used by the root
// solver above, with the eight canonical real parameters differentiated.
inline bool complex_radial_motion(Complex R,Complex t,const Geometry& p,bool chart,RadialComplexPair& out,Complex radial_derivative){
 const Complex one(1),i(0,1),inv=std::conj(inverse_conjugate(one+t*t)),ri=std::conj(inverse_conjugate(R));const double sign=chart?-1.:1.;
 const Complex w=sign*(one-t*t+2.*i*t)*inv,wb=sign*(one-t*t-2.*i*t)*inv,z=R*w,zb=R*wb;
 const auto inverse=[](Complex v){return std::conj(inverse_conjugate(v));};
 const Complex u1=inverse(zb-Complex(p.a)),v1=inverse(z-Complex(p.a)),u2=inverse(zb-Complex(p.bx,-p.by)),v2=inverse(z-Complex(p.bx,p.by));
 const Complex radial=R-(1-p.m1-p.m2)*ri,g=radial*w-Complex(p.X,p.Y)-p.m1*u1-p.m2*u2,gb=radial*wb-Complex(p.X,-p.Y)-p.m1*v1-p.m2*v2;
 const Complex invfr=inverse(radial_derivative);
 const std::array<Complex,8> fp{g+gb,i*(gb-g),2*p.rho,-((w*ri-u1)*gb+g*(wb*ri-v1)),-((w*ri-u2)*gb+g*(wb*ri-v2)),p.m1*(u1*u1*gb+g*v1*v1),p.m2*(u2*u2*gb+g*v2*v2),-i*p.m2*(u2*u2*gb-g*v2*v2)};
 for(int j=0;j<8;++j){const Complex motion=-fp[j]*invfr;if(!std::isfinite(motion.real())||!std::isfinite(motion.imag()))return false;out.center_motion[j]=motion.real();out.scale_motion[j]=(R.imag()<0?-1:1)*motion.imag();}out.material=true;return true;
}
inline std::optional<RadialComplexPair> radial_complex_pair(double radius,double theta,double lo,double hi,const Geometry&p,bool with_motion=false) {
 const double width=hi-lo,pi=std::acos(-1.);const bool chart=std::abs(std::remainder(theta,2*pi))>pi*.5;
 const double t0=std::tan((theta-(chart?pi:0))*.5);
 Complex R(radius,width*.1),t(t0,0);bool converged=false;
 for(int iteration=0;iteration<32;++iteration) {
  const auto f=complex_event(R,t,p,chart);const auto det=f.r*f.tt-f.t*f.rt;
  // The two Newton right-hand sides share one determinant reciprocal.
  // inverse_conjugate retains scaled division outside the normal range.
  const auto inverse_det=std::conj(inverse_conjugate(det));
  const auto dr=(-f.v*f.tt+f.t*f.t)*inverse_det,dt=(-f.r*f.t+f.rt*f.v)*inverse_det;
  const double dr_size=complex_magnitude(dr),dt_size=complex_magnitude(dt);
  if(!std::isfinite(dr_size+dt_size) || dr_size>4*width || dt_size>4)return std::nullopt;
  R+=dr;t+=dt;
  if(R.real()<lo-width || R.real()>hi+width || std::abs(R.imag())>width)return std::nullopt;
  if(dr_size<1e-12*(1+complex_magnitude(R)) && dt_size<1e-12*(1+complex_magnitude(t))){converged=true;break;}
 }
 if(!converged)return std::nullopt;
 const double scale=std::abs(R.imag());
 if(R.real()<=lo || R.real()>=hi || scale<1e-10*width || scale>.25*width)return std::nullopt;
 const auto f=complex_event(R,t,p,chart);
 if(!(complex_magnitude(f.v)+complex_magnitude(f.t)<=1e-9*p.rho*p.rho))return std::nullopt;
 RadialComplexPair out{R.real(),scale};if(with_motion)complex_radial_motion(R,t,p,chart,out,f.r);return out;
}
}
