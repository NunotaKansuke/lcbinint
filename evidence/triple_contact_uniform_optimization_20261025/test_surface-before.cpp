#include "lcbinint/magnification/algebraic_boundary/triple/radial_events.hpp"
#include <iostream>
#include <random>
#include <cstring>
using namespace lcbinint::algebraic_boundary::triple;
int main(){Geometry p{.1,.15,.15,.2,.08,1.,-.4,.6};
 for(bool reciprocal:{false,true}) {
  auto tensor=surface_detail::make(.25,2.,reciprocal,p);
  auto sub=surface_detail::restrict(tensor,.25,2.,-1,1,.5,1.5,-.5,.5);
  for(int i=0;i<=8;++i)for(int j=0;j<=8;++j){
   double x=i/8.,y=j/8.,R=.5+x,t=-.5+y;
   auto enclosure=surface_detail::evaluate(sub,surface_detail::I(x),surface_detail::I(y));
   auto direct=event_detail::evaluate((__float128)R,(__float128)t,p,reciprocal).v;
   if(direct<(__float128)enclosure.lo || direct>(__float128)enclosure.hi)
    throw std::runtime_error("Bernstein surface does not enclose point polynomial");
  }
 }
 // Check dyadic split coefficients directly in quad, including cancellation
 // and subnormal arithmetic. This tests the bound, not just sampled curves.
 std::mt19937_64 random(18713);
 for(int trial=0;trial<2000;++trial) {
  surface_detail::Tensor parent;parent.nr=8;parent.nt=6;
  const int exponent=trial%7==0?-1074:int(random()%1800)-900;
  for(auto& row:parent.b)for(auto& entry:row) {
   const double value=std::ldexp(double(int(random()%2049)-1024)/1024,exponent);
   entry={std::nextafter(value,-INFINITY),std::nextafter(value,INFINITY)};
  }
  for(double fraction:{.5,.4375})for(int axis:{0,1}) {
   auto children=surface_detail::split(parent,axis,surface_detail::I(fraction));
   const int degree=axis?parent.nt:parent.nr,other=axis?parent.nr:parent.nt;
   for(int side:{0,1})for(int line=0;line<=other;++line)for(int endpoint:{0,1}) {
    std::array<__float128,9> values{};
    for(int j=0;j<=degree;++j) {
     const auto a=axis?parent.b[line][j]:parent.b[j][line];
     values[j]=endpoint?a.hi:a.lo;
    }
    for(int level=0;level<=degree;++level) {
     const int index=side?degree-level:level;
     const auto& child=side?children.second:children.first;
     const auto bound=axis?child.b[line][index]:child.b[index][line];
     const auto exact=values[side?degree-level:0];
     if(exact<(__float128)bound.lo || exact>(__float128)bound.hi)
      throw std::runtime_error("dyadic split lost an endpoint enclosure");
     for(int j=0;j<degree-level;++j)values[j]=(1-(__float128)fraction)*values[j]+(__float128)fraction*values[j+1];
    }
   }
  }
 }
 std::cout<<"PASS: bivariate restriction and 2000 midpoint and 7/16 split enclosure trials\n";
}
