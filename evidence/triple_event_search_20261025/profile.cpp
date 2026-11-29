#include "profile.hpp"
#include "lcbinint/magnification/algebraic_boundary/triple/radial_events.hpp"
#include <iostream>
#include <iomanip>
using namespace lcbinint::algebraic_boundary::triple;
int main(){Geometry p{.1,.15,.15,.2,.08,1.,-.4,.6}; // overwritten by stdin canonical primary-frame geometry
std::cin>>p.X>>p.Y>>p.rho>>p.m1>>p.m2>>p.a>>p.bx>>p.by;
for(int k=0;k<100;++k){auto r=radial_event_plan(p,1000000,1e-5);if(!r.completed)return 1;if(k==0)std::cerr<<r.events.size()<<" events "<<r.boxes<<" boxes\n";}
for(int j=0;j<8;++j)std::cout<<j<<" "<<profile::calls[j]<<" "<<std::setprecision(12)<<profile::seconds[j]<<"\n";}
