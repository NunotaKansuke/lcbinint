#pragma once
#include "physical_jet.hpp"
namespace lcbinint::algebraic_boundary::triple::shape_gradient_detail {
// Holomorphic extension of the existing physical event jet. Complex roots
// choose quadrature coordinates only; real support/count proofs remain primal.
inline physical_detail::Jet<Complex> complex_event(Complex radius,Complex coordinate,const Geometry& p,bool chart) {
 const Complex one(1),i(0,1),inverse=std::conj(inverse_conjugate(one+coordinate*coordinate));
 const double sign=chart?-1.:1.;
 const Complex w=sign*(one-coordinate*coordinate+2.*i*coordinate)*inverse;
 const Complex wb=sign*(one-coordinate*coordinate-2.*i*coordinate)*inverse;
 const Complex z=radius*w,zb=radius*wb,invR=std::conj(inverse_conjugate(radius));
 const Complex radial=radius-(1-p.m1-p.m2)*invR;
 const Complex radialR=one+(1-p.m1-p.m2)*invR*invR;
 Complex g=radial*w-Complex(p.X,p.Y),gb=radial*wb-Complex(p.X,-p.Y);
 Complex shear{},shearb{},third{},thirdb{};
 for(const auto& lens:std::array<std::pair<Complex,double>,2>{{{Complex(p.a),p.m1},{Complex(p.bx,p.by),p.m2}}}) {
  const Complex u=std::conj(inverse_conjugate(zb-std::conj(lens.first))),v=std::conj(inverse_conjugate(z-lens.first));
  g-=lens.second*u;gb-=lens.second*v;
  const Complex su=lens.second*u*u,sv=lens.second*v*v;
  shear+=su;shearb+=sv;third+=su*u;thirdb+=sv*v;
 }
 const Complex gr=radialR*w+wb*shear,grb=radialR*wb+w*shearb;
 const Complex gt=i*(radial*w-zb*shear),gtb=-i*(radial*wb-z*shearb);
 const Complex gtt=-radial*w-zb*shear+2.*zb*zb*third;
 const Complex gttb=-radial*wb-z*shearb+2.*z*z*thirdb;
 const Complex grt=i*(radialR*w-wb*shear+2.*zb*wb*third);
 const Complex grtb=-i*(radialR*wb-w*shearb+2.*z*w*thirdb);
 const Complex ft=-(gt*gb+g*gtb),theta_t=2.*inverse;
 physical_detail::Jet<Complex> out;
 out.v=p.rho*p.rho-g*gb;out.r=-(gr*gb+g*grb);
 out.t=ft*theta_t;
 out.rt=-(grt*gb+gr*gtb+gt*grb+g*grtb)*theta_t;
 out.tt=-(gtt*gb+2.*gt*gtb+g*gttb)*theta_t*theta_t-ft*4.*coordinate*inverse*inverse;
 return out;
}
struct RadialComplexPair {double center,scale;};
inline std::optional<RadialComplexPair> radial_complex_pair(double radius,double theta,double lo,double hi,const Geometry&p) {
 const double width=hi-lo,pi=std::acos(-1.);const bool chart=std::abs(std::remainder(theta,2*pi))>pi*.5;
 const double t0=std::tan((theta-(chart?pi:0))*.5);
 Complex R(radius,width*.1),t(t0,0);bool converged=false;
 for(int iteration=0;iteration<32;++iteration) {
  const auto f=complex_event(R,t,p,chart);const auto det=f.r*f.tt-f.t*f.rt;
  // The two Newton right-hand sides share one determinant reciprocal.
  // inverse_conjugate retains scaled division outside the normal range.
  const auto inverse_det=std::conj(inverse_conjugate(det));
  const auto dr=(-f.v*f.tt+f.t*f.t)*inverse_det,dt=(-f.r*f.t+f.rt*f.v)*inverse_det;
  if(!std::isfinite(std::abs(dr)+std::abs(dt)) || std::abs(dr)>4*width || std::abs(dt)>4)return std::nullopt;
  R+=dr;t+=dt;
  if(R.real()<lo-width || R.real()>hi+width || std::abs(R.imag())>width)return std::nullopt;
  if(std::abs(dr)<1e-12*(1+std::abs(R)) && std::abs(dt)<1e-12*(1+std::abs(t))){converged=true;break;}
 }
 const auto f=complex_event(R,t,p,chart);
 if(!converged || std::abs(f.v)+std::abs(f.t)>1e-9*p.rho*p.rho)return std::nullopt;
 const double scale=std::abs(R.imag());
 if(R.real()<=lo || R.real()>=hi || scale<1e-10*width || scale>.25*width)return std::nullopt;
 return RadialComplexPair{R.real(),scale};
}
}
