#include "lcbinint/magnification/algebraic_boundary/triple/regular_support.hpp"
#include "lcbinint/magnification/algebraic_boundary/triple/frame.hpp"
#include <chrono>
namespace tr=lcbinint::algebraic_boundary::triple;
extern "C" void event_cost(double x,double y,double rho,double*out){
 tr::Geometry p{x,y,rho,.2,.08,1.,-.4,.6};
 auto plan=tr::radial_event_plan(p,1000000,0);auto t=std::chrono::steady_clock::now();bool ok=true;
 for(auto&e:plan.events)ok=tr::refine_event_center(e,p)&&ok;
 out[0]=std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count();out[1]=plan.events.size();out[2]=ok;
}
