#include "point_enclosure.hpp"
#include <iostream>
#include <chrono>
#include <random>
#include <quadmath.h>
using namespace lcbinint::algebraic_boundary::triple;
using I=interval_detail::Interval<double>;using B=point_enclosure_detail::B;
int main(){
 std::mt19937_64 rng(6372634);std::uniform_real_distribution<double> u(-1,1);
 int checks=0,decided=0;volatile double sink=0;
 for(int i=0;i<16000;++i) {
  const double exponent=std::floor(1000*u(rng)),v=std::ldexp(.5+.5*std::abs(u(rng)),int(exponent));
  const double e=v*std::abs(u(rng))*.9;B b(v,e);const auto inv=coefficient_ball_detail::reciprocal_value(b).interval();
  for(int s:{-1,1}){const __float128 x=__float128(v)+s*__float128(e),q=1/x;if(!(__float128(inv.lo)<=q && q<=__float128(inv.hi)))return 1;++checks;}
 }
 for(int i=0;i<6000;++i) {
  Geometry p{u(rng),u(rng),.01+.4*std::abs(u(rng)),.2,.08,1.,-.4,.6};
  const double R=.2+1.8*std::abs(u(rng)),t=2*u(rng);bool chart=i%2;
  const point_enclosure_detail::Ray ball(B(R),p);const auto v=ball.value(B(t),chart);
  const physical_detail::Ray<__float128> quad(__float128(R),p);const auto q=quad.value(__float128(t),chart);
  if(v && q){auto b=v->interval();if(!(__float128(b.lo)<=*q && *q<=__float128(b.hi))){std::cerr<<"physical mismatch "<<i<<"\n";return 2;}++checks;int s=point_enclosure_detail::sign(v);if(s){++decided;if((s>0)!=(*q>0))return 3;}}
 }
 Geometry p{.1,.15,.15,.2,.08,1.,-.4,.6};const point_enclosure_detail::Ray ball(B(.93),p);const physical_detail::Ray<I> interval(I(.93),p);
 auto begin=std::chrono::steady_clock::now();for(int i=0;i<100000;++i){auto v=ball.value(B(-.5+double(i%100)*.01),false);if(v)sink+=v->value;}auto middle=std::chrono::steady_clock::now();for(int i=0;i<100000;++i){auto v=interval.value(I(-.5+double(i%100)*.01),false);if(v)sink+=v->lo;}auto end=std::chrono::steady_clock::now();
 std::cout<<"PASS checks="<<checks<<" signs="<<decided<<" ball_seconds="<<std::chrono::duration<double>(middle-begin).count()<<" interval_seconds="<<std::chrono::duration<double>(end-middle).count()<<" sink="<<sink<<"\n";
}
