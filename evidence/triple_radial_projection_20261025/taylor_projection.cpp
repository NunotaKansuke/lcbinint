#include "taylor_projection.hpp"
#include "lcbinint/magnification/algebraic_boundary/triple/radial_events.hpp"
#include <chrono>
#include <iostream>
#include <iomanip>
using namespace lcbinint::algebraic_boundary::triple;
int main(){Geometry p;std::cin>>p.X>>p.Y>>p.rho>>p.m1>>p.m2>>p.a>>p.bx>>p.by;auto plan=radial_event_plan(p,1000000,1e-5);if(!plan.completed)return 1;
for(int depth:{0,4,6,8,10}){auto t=std::chrono::steady_clock::now();auto r=projection_trial::taylor_project(p,plan.rmin,plan.rmax,depth);double dt=std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count();int missed=0;for(auto e:plan.events){bool found=false;for(auto b:r.bands)if(e.radius>=b.first&&e.radius<=b.second)found=true;if(!found)++missed;}
std::cout<<std::setprecision(12)<<"{\"depth\":"<<depth<<",\"seconds\":"<<dt<<",\"tested\":"<<r.tested<<",\"excluded\":"<<r.excluded<<",\"covered_fraction\":"<<r.covered/(plan.rmax-plan.rmin)<<",\"remaining_slabs\":"<<r.bands.size()<<",\"missed_events\":"<<missed<<"}\n";if(missed)return 2;}}
