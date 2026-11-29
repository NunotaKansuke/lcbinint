#include "lcbinint/magnification/algebraic_boundary/triple/radial_events.hpp"
#include <chrono>
#include <iostream>
using namespace lcbinint::algebraic_boundary::triple;
int main(){for(auto xy: {std::array<double,3>{.1,.15,.15},{.1,.15,.3},{.5,.4,.03},{0.,0.,.1}}){Geometry p;p.X=xy[0];p.Y=xy[1];p.rho=xy[2];p.m1=.2;p.m2=.08;p.a=1;p.bx=-.4;p.by=.6;auto begin=std::chrono::steady_clock::now();RadialEventPlan result;for(int i=0;i<300;++i)result=radial_event_plan(p,1000000,1e-5);std::cout<<xy[0]<<' '<<xy[2]<<' '<<std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count()/300<<' '<<result.boxes<<' '<<result.events.size()<<' '<<result.completed<<'\n';}}
