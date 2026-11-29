#include "lcbinint/magnification/algebraic_boundary/triple/root_pair.hpp"
#include "lcbinint/magnification/algebraic_boundary/triple/angular_topology.hpp"
#include <iostream>
using namespace lcbinint::algebraic_boundary::triple;
int main(){Geometry p{.12,.08,.25,.08,.02,1.25,-.6,.4};int count=0;
for(double R:{.7,.85,.9,.95,1.,1.03,1.1,1.2}){auto topology=angular_topology(R,p);if(!topology.completed)continue;for(auto a:topology.arcs){root_pair_detail::Arc<0> b;if(!b.initialize(R,p,a.lo,a.hi))continue;for(double x:{-.99,-.8,0.,.8,.99}){root_pair_detail::Jet<0> d;if(!b.density(x,d))throw std::runtime_error("density");const double h=std::sqrt(b.pair.square.value),t=b.pair.mean.value+h*x,theta=2*std::atan(t)+(b.reciprocal?std::acos(-1.):0);const double direct=R*std::sqrt(evaluate(R,theta,p).phi)*2*h/(1+t*t)/std::sqrt(1-x*x);const double err=std::abs(d.value-direct)/(1+std::abs(direct));if(err>1e-8){std::cerr<<R<<" "<<x<<" "<<d.value<<" "<<direct<<"\n";throw std::runtime_error("physical value");}++count;}}}std::cout<<"PASS "<<count<<" physical density comparisons\n";}
