#include "lcbinint/magnification/algebraic_boundary/triple/event_family.hpp"
#include <iostream>
#include <chrono>
namespace tr=lcbinint::algebraic_boundary::triple;
int main(){
 tr::Geometry p{.1,.15,.15,.2,.08,1.,-.4,.6};
 auto seed=tr::radial_event_plan(p,1000000,1e-5);
 std::cout<<"seed "<<seed.completed<<" "<<seed.events.size()<<"\n";
 for(double h:{.35,.035,.0035,.000035,.00000035,.0000000035}) {
  tr::EventFamily family;auto t=std::chrono::steady_clock::now();
  bool ok=family.build(p,h*p.rho,2048);
  auto cv=family.coverage();double area=0;for(auto b:cv.regions)area+=(b.rhi-b.rlo)*(b.thi-b.tlo);auto result=family.plan(p,1e-5);std::cout<<"regions "<<cv.regions.size()<<" area "<<area/(4*(cv.rmax-cv.rmin))<<" localboxes "<<result.boxes<<" ";
  std::cout<<h<<" "<<ok<<" "<<family.boxes<<" "<<std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count()<<"\n";
 }
}
