#include "lcbinint/magnification/algebraic_boundary/triple/frame.hpp"
#include "lcbinint/magnification/algebraic_boundary/triple/radial_events.hpp"
#include <iostream>
#include <iomanip>
using namespace lcbinint;
using namespace lcbinint::algebraic_boundary::triple;
int main(){
 std::array<Complex,3> z;double x,y,rho;std::cin>>x>>y>>rho;double masses[3];
 for(int i=0;i<3;++i){double a,b;std::cin>>a>>b>>masses[i];z[i]={a,b};}
 auto p=primary_frame(z,Complex(x,y),rho,masses[1],masses[2]).geometry;
 auto plan=radial_event_plan(p,1000000);std::vector<double> cuts{plan.rmin,plan.rmax};
 for(auto e:plan.events)cuts.push_back(e.radius);for(auto l:p.lenses())if(std::abs(l)>plan.rmin&&std::abs(l)<plan.rmax)cuts.push_back(std::abs(l));
 std::sort(cuts.begin(),cuts.end());cuts.erase(std::unique(cuts.begin(),cuts.end()),cuts.end());
 std::cout<<std::setprecision(17)<<"{\"support_completed\":"<<(plan.completed?"true":"false")<<",\"lens_radii\":["<<p.a<<","<<std::hypot(p.bx,p.by)<<"],\"failed_midpoints\":[";
 bool first=true;for(size_t i=1;i<cuts.size();++i){double r=cuts[i-1]+(cuts[i]-cuts[i-1])*.5;auto top=angular_topology(r,p);if(!top.completed){if(!first)std::cout<<",";first=false;std::cout<<"{\"lo\":"<<cuts[i-1]<<",\"hi\":"<<cuts[i]<<",\"mid\":"<<r<<",\"stop\":\""<<top.reason<<"\"}";}}
 std::cout<<"]}\n";
}
