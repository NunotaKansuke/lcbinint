#include "lcbinint/magnification/algebraic_boundary/triple/integrator.hpp"
#include <iostream>
#include <chrono>
namespace tr=lcbinint::algebraic_boundary::triple;
int main(){double x,y,rho;while(std::cin>>x>>y>>rho){tr::Geometry p{x,y,rho,.2,.08,1.,-.4,.6};auto plan=tr::radial_event_plan(p,1000000,1e-5);if(!plan.completed)return 1;for(double u:{0.,.5})for(int i=0;i<4;++i)for(bool enabled:{false,true}){tr::IntegrationOptions o;o.absolute_tolerance=0;o.relative_tolerance=1e-4;o.separate_components=enabled;auto t=std::chrono::steady_clock::now();auto v=tr::integrate(p,u,o,&plan);double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count();if(!v.converged)return 2;std::cout<<x<<" "<<y<<" "<<u<<" "<<enabled<<" "<<v.component_domains<<" "<<ms<<" "<<v.magnification<<" "<<v.error_estimate<<"\n";}}}
