#include "triple/integrator.hpp"
#include <iostream>
#include <iomanip>
using namespace lcbinint::algebraic_boundary::triple;
int main(int argc,char**){Geometry p{.1,.15,.15,.2,.08,1.,-.4,.6};
auto plan=radial_event_plan(p,1000000);std::cout<<std::setprecision(17)<<"plan "<<plan.reason<<"\n";
for(auto e:plan.events)std::cout<<e.radius<<" "<<e.coordinate<<" "<<e.radius_lo<<" "<<e.radius_hi<<" "<<e.reciprocal<<"\n";
if(argc>1){auto r=integrate<true>(p,.5,{},&plan);std::cout<<r.reason<<" mu "<<r.magnification<<" err "<<r.error_estimate<<"\n";
for(double x:r.normalized.df0)std::cout<<x<<" ";std::cout<<"\n";for(double x:r.normalized.gradient_error)std::cout<<x<<" ";std::cout<<"\n";}}
