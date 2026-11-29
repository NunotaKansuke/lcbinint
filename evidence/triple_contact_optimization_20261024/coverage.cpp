#include "lcbinint/magnification/algebraic_boundary/triple/radial_events.hpp"
#include <random>
#include <iostream>
#include <iomanip>
using namespace lcbinint::algebraic_boundary::triple;
int main(){std::mt19937_64 rng(682026);std::uniform_real_distribution<double> u(0,1);std::cout<<std::setprecision(17);for(int i=0;i<96;++i){Geometry p{-.25+.75*u(rng),-.15+.7*u(rng),.04+.35*u(rng),.2,.08,1,-.4,.6};if(i>=32){p.a=.5+u(rng);p.bx=-1+2*u(rng);p.by=.05+u(rng);p.m1=.05+.3*u(rng);p.m2=.01+.2*u(rng);}if(i>=64){p.m1=1e-3;p.m2=1e-4;p.rho=.005+.04*u(rng);}auto plan=radial_event_plan(p,200000);std::cout<<i<<' '<<plan.completed<<' '<<plan.boxes<<' '<<plan.events.size();for(auto e:plan.events)std::cout<<' '<<e.radius<<' '<<((e.reciprocal?acos(-1.):0)+2*atan(e.coordinate));std::cout<<'\n';}}
