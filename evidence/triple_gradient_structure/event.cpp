#include "lcbinint/magnification/algebraic_boundary/triple/regular_support.hpp"
#include "lcbinint/magnification/algebraic_boundary/triple/local_precision.hpp"
#include <chrono>
#include <iostream>
namespace t=lcbinint::algebraic_boundary::triple;
int main(){for(auto p:{t::Geometry{.5,.4,.03,.2,.08,1,-.4,.6},t::Geometry{.1,.15,.15,.2,.08,1,-.4,.6},t::Geometry{.1,.15,.3,.2,.08,1,-.4,.6}}){t::PreparedRegularSupport prepared;auto plan=prepared.plan(p,1e-3,1000000,false);auto t0=std::chrono::steady_clock::now();for(auto&e:plan.events)if(!t::refine_event_center(e,p))return 1;auto t1=std::chrono::steady_clock::now();std::cout<<p.rho<<" events "<<plan.events.size()<<" event refinement ms "<<std::chrono::duration<double,std::milli>(t1-t0).count()<<"\n";}}
