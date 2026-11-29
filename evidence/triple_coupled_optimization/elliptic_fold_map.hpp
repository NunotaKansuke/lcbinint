#pragma once
#include <array>
#include <cmath>
#include <limits>
namespace lcbinint::algebraic_boundary::triple {
// Four real branch points are balanced by a Mobius map; Jacobi's amplitude
// removes the remaining symmetric exterior pair. Only one scalar sensitivity
// (the elliptic parameter m) is transported before the canonical pullback.
struct EllipticFoldMap {
 std::array<double,16> ratio{},derivative{};int levels=0;double m=0,K=0,logK_m=0;
 explicit EllipticFoldMap(double parameter):m(parameter){
  double a=1,ap=0,b=std::sqrt(1-m),bp=-.5/b;
  for(int i=0;i<16;++i){const double c=.5*(a-b),cp=.5*(ap-bp),an=.5*(a+b),anp=.5*(ap+bp),bn=std::sqrt(a*b),bnp=.5*(ap*b+a*bp)/bn;
   ratio[i]=c/an;derivative[i]=(cp-ratio[i]*anp)/an;++levels;a=an;ap=anp;b=bn;bp=bnp;if(std::abs(c)<4*std::numeric_limits<double>::epsilon()*a)break;
  }
  K=std::acos(-1.)/(2*a);logK_m=-ap/a;
 }
 struct Point{double v,vm,jacobian,logjacobian_m;};
 Point operator()(double x)const{
  double phi=std::ldexp(std::acos(-1.)*.5*x,levels),dp=0;
  for(int i=levels-1;i>=0;--i){const double s=std::sin(phi),c=std::cos(phi),z=ratio[i]*s;dp=.5*(dp+(derivative[i]*s+ratio[i]*c*dp)/std::sqrt((1-z)*(1+z)));phi=.5*(phi+std::asin(z));}
  const double v=std::sin(phi),c=std::cos(phi),vm=c*dp,cn2=c*c,dn2=1-m*v*v;
  return {v,vm,K*c*std::sqrt(dn2),logK_m-.5*v*v/dn2-v*vm*(1/cn2+m/dn2)};
 }
};
}
