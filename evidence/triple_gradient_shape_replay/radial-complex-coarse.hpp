#pragma once
#include "physical_jet.hpp"
namespace lcbinint::algebraic_boundary::triple::shape_gradient_detail {
// Holomorphic extension of the existing physical event jet. Complex roots
// choose quadrature coordinates only; real support/count proofs remain primal.
inline physical_detail::Jet<Complex> complex_event(Complex radius,Complex coordinate,const Geometry& p,bool chart) {
 using namespace physical_detail;using J=Jet<Complex>;using C=coefficient_detail::C<J>;
 const J R(radius,Complex(1),Complex(0)),t(coordinate,Complex(0),Complex(1)),one(1);
 const J t2=square_jet(t),inverse=reciprocal_jet(one+t2),sign(chart?-1:1);
 const C unit{sign*(one-t2)*inverse,sign*J(2)*t*inverse},z=C{R}*unit;
 const J radial=R-(J(1)-J(p.m1)-J(p.m2))*reciprocal_jet(R);
 C g=C{radial}*unit-C{J(p.X),J(p.Y)};
 const std::array<C,2> lens{C{J(p.a)},C{J(p.bx),J(p.by)}};
 const std::array<J,2> mass{J(p.m1),J(p.m2)};
 for(int k=0;k<2;++k){const auto d=coefficient_detail::conj(z-lens[k]);const auto inv=reciprocal_jet(square_jet(d.re)+square_jet(d.im));g=g-C{mass[k]}*coefficient_detail::conj(d)*C{inv};}
 return J(p.rho)*J(p.rho)-square_jet(g.re)-square_jet(g.im);
}
struct RadialComplexPair {double center,scale;};
inline std::optional<RadialComplexPair> radial_complex_pair(double radius,double theta,double lo,double hi,const Geometry&p) {
 const double width=hi-lo,pi=std::acos(-1.);const bool chart=std::abs(std::remainder(theta,2*pi))>pi*.5;
 const double t0=std::tan((theta-(chart?pi:0))*.5);
 Complex R(radius,width*.1),t(t0,0);bool converged=false;
 for(int iteration=0;iteration<32;++iteration) {
  const auto f=complex_event(R,t,p,chart);const auto det=f.r*f.tt-f.t*f.rt;
  const auto dr=(-f.v*f.tt+f.t*f.t)/det,dt=(-f.r*f.t+f.rt*f.v)/det;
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
