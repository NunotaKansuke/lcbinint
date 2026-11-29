#include "lcbinint/magnification/algebraic_boundary/triple/radial_events.hpp"
#include <iostream>
namespace tr=lcbinint::algebraic_boundary::triple;
int main(){tr::Geometry g;std::cin>>g.X>>g.Y>>g.rho>>g.m1>>g.m2>>g.a>>g.bx>>g.by;
for(int i=0;i<20;++i){auto p=tr::radial_event_plan(g,1000000,1e-5);if(!p.completed)return 1;if(i==19)std::cout<<"boxes "<<p.boxes<<" events "<<p.events.size()<<"\n";}
for(int i=0;i<10;++i)std::cout<<i<<" "<<profile::counts[i]<<" "<<profile::times[i]*1000/20<<" ms\n";}
