#include "double_bernstein_resultant.hpp"
#include "lcbinint/magnification/algebraic_boundary/triple/radial_events.hpp"
#include <chrono>
#include <iostream>
#include <iomanip>
using namespace lcbinint::algebraic_boundary::triple;
int main(){Geometry p;std::cin>>p.X>>p.Y>>p.rho>>p.m1>>p.m2>>p.a>>p.bx>>p.by;auto plan=radial_event_plan(p,1000000,1e-5);if(!plan.completed)return 1;
auto start=std::chrono::steady_clock::now();auto c=double_bernstein_resultant_trial::bernstein(p,interval_detail::down(plan.rmin*plan.rmin),interval_detail::up(plan.rmax*plan.rmax));std::cerr<<"construction_seconds "<<std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()<<"\n";for(int i=0;i<29;++i)std::cerr<<i<<" "<<std::setprecision(17)<<c[i].lo<<" "<<c[i].hi<<"\n";
for(int depth:{4,6,8,10}){auto t=std::chrono::steady_clock::now();auto r=double_bernstein_resultant_trial::project(p,plan.rmin,plan.rmax,depth);double dt=std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count();int missed=0;for(auto e:plan.events){bool found=false;for(auto b:r.bands)if(e.radius*e.radius>=b.first&&e.radius*e.radius<=b.second)found=true;if(!found)++missed;}
std::cout<<std::setprecision(12)<<"{\"depth\":"<<depth<<",\"seconds\":"<<dt<<",\"tested\":"<<r.tested<<",\"excluded\":"<<r.excluded<<",\"remaining_slabs\":"<<r.bands.size()<<",\"missed_events\":"<<missed<<"}\n";if(missed)return 2;}}
