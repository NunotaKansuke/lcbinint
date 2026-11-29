#define LCBININT_TRIPLE_BINARY_COMPLEX_ARITHMETIC
#include "lcbinint/magnification/algebraic_boundary/triple/gradient_radial_chart.hpp"
#include <cassert>
#include <iostream>
using namespace lcbinint::algebraic_boundary::triple;
int main(){Geometry p{.1,.15,.15,.2,.08,1.,-.4,.6};int count=0;double worst=0;for(double r:{.3,.7,.95,1.03,1.3})for(double t:{-.8,-.2,.1,.7})for(bool chart:{false,true}){Complex R(r,.03),T(t,.01);auto f=shape_gradient_detail::complex_event(R,T,p,chart);const double h=1e-6;auto a=shape_gradient_detail::complex_event(R-h,T,p,chart),b=shape_gradient_detail::complex_event(R+h,T,p,chart),c=shape_gradient_detail::complex_event(R,T-h,p,chart),d=shape_gradient_detail::complex_event(R,T+h,p,chart);for(auto pair:{std::pair<Complex,Complex>{f.r,(b.v-a.v)/(2*h)},{f.t,(d.v-c.v)/(2*h)},{f.rt,(b.t-a.t)/(2*h)},{f.tt,(d.t-c.t)/(2*h)}}){const double error=std::abs(pair.first-pair.second)/(1+std::abs(pair.first));worst=std::max(worst,error);++count;}}std::cout<<count<<" binary-complex holomorphic FD components max "<<worst<<'\n';assert(worst<2e-6);}
