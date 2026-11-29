#include "lcbinint/magnification/algebraic_boundary/triple/radial_events.hpp"
#include <iostream>
using namespace lcbinint::algebraic_boundary::triple;
void check(bool ok,const char* s){if(!ok)throw std::runtime_error(s);}
int main(){
 Geometry p{.1,.15,.15,.2,.08,1.,-.4,.6};auto plan=radial_event_plan(p,200000);
 check(plan.completed,plan.reason);check(plan.events.size()==12,"event count fixture");
 check(angular_topology(plan.rmin,p).arcs.empty() && angular_topology(plan.rmax,p).arcs.empty(),"exterior domain bounds");
 for(std::size_t j=0;j<plan.events.size();++j){
  const auto e=plan.events[j];const double theta=(e.reciprocal?std::acos(-1.):0)+2*std::atan(e.coordinate);
  const auto f=evaluate<true>(e.radius,theta,p);
  check(std::abs(f.phi)<1e-8 && std::abs(f.dtheta)<1e-7,"independent physical event residual");
  double gap=std::min(e.radius-(j?plan.events[j-1].radius:plan.rmin),
       (j+1<plan.events.size()?plan.events[j+1].radius:plan.rmax)-e.radius);
  auto before=angular_topology(e.radius-.1*gap,p),after=angular_topology(e.radius+.1*gap,p);
  check(before.completed && after.completed,"event side topology");
  check(std::abs(int(before.roots.size())-int(after.roots.size()))==2,"simple fold changes root count by two");
 }
 auto budget=radial_event_plan(p,1);check(!budget.completed,"event budget fails closed");
 std::cout<<"PASS: global interval event coverage, "<<plan.events.size()<<" physical folds; boxes="<<plan.boxes<<"\n";
}
