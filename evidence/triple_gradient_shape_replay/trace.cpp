#include "lcbinint/magnification/algebraic_boundary/triple/regular_support.hpp"
#include "lcbinint/magnification/algebraic_boundary/triple/integrator.hpp"
#include <iostream>
namespace tr=lcbinint::algebraic_boundary::triple;
int main(){tr::Geometry p{.1,.15,.15,.2,.08,1,-.4,.6};tr::PreparedRegularSupport prep;auto plan=prep.plan(p,.001,1000000,false);tr::IntegrationOptions o;o.absolute_tolerance=0;o.relative_tolerance=.001;tr::ValueIntegralTrace tape;auto r=tr::integrate(p,.5,o,&plan,&tape);std::cout.precision(17);
for(auto e:r.support.events){auto old=e;bool quad=false;tr::refine_event_center(e,p,true,&quad);std::cout<<"event "<<old.radius<<" width "<<old.radius_hi-old.radius_lo<<" delta "<<e.radius-old.radius<<" quad "<<quad<<"\n";}
for(auto& e:tape.panels){auto& p=*e.primal;auto m=p.radial_map();std::cout<<"panel "<<m.a<<" "<<m.b<<" radial "<<p.level()<<" angular "<<p.angular_level()<<" weighted "<<p.weighted_radial()<<" folds "<<m.left<<m.right<<"\n";}}
