#include "lcbinint/magnification/algebraic_boundary/triple/annular_area_bound.hpp"
#include <iostream>
using namespace lcbinint::algebraic_boundary::triple;
int main(){
 Geometry p{1,0,.001,0,0,1,2,.3};
 for(double center:{(std::sqrt(5.)+1)/2,(std::sqrt(5.)-1)/2}) {
  const double lo=center-.0002,hi=center+.0002,fraction=annular_support_fraction(lo,hi,p);
  if(!(fraction>0 && fraction<.01))throw std::runtime_error("nontrivial annulus bound");
  for(int j=0;j<=10000;++j) {
   const long double r=lo+(hi-lo)*static_cast<long double>(j)/10000;
   const long double a=std::abs(r-1/r),c=(a*a+1-static_cast<long double>(p.rho)*p.rho)/(2*a);
   const long double exact=c>=1?0:c<=-1?1:std::acos(c)/std::acos(-1.L);
   if(exact>fraction)throw std::runtime_error("single lens angular coverage");
  }
 }
 if(annular_support_fraction(-.1,.1,p)!=1)throw std::runtime_error("pole fallback");
 p.rho=10;if(annular_support_fraction(1.5,1.6,p)!=1)throw std::runtime_error("full coverage");
 p.rho=.001;if(annular_support_fraction(3.,3.00001,p)!=0)throw std::runtime_error("empty coverage");
 std::cout<<"PASS annular coverage against analytic single lens\n";
}
