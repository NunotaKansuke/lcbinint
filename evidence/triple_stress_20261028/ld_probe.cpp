#include <iostream>
#include <iomanip>
#include "lcbinint/magnification/algebraic_boundary/triple/frame.hpp"
#include "lcbinint/magnification/algebraic_boundary/triple/integrator.hpp"
#include "lcbinint/magnification/algebraic_boundary/triple/regular_support.hpp"
#include "lcbinint/model/triple_lens_geometry.hpp"
#include <iostream>
#include <iomanip>
namespace tr=lcbinint::algebraic_boundary::triple;
int main(){double s,q,q2,sep2,ang,rho,x,y,tol;while(std::cin>>s>>q>>q2>>sep2>>ang>>rho>>x>>y>>tol){auto g=lcbinint::model::make_triple_lens_geometry_vbm(s,q,sep2,ang,q2);std::array<tr::Complex,3> ls;for(int j=0;j<3;++j)ls[j]={g.lens_positions[j].x,g.lens_positions[j].y};auto f=tr::primary_frame<true>(ls,{x,y},rho,g.masses[1],g.masses[2]);tr::PreparedRegularSupport prepared;auto plan=prepared.plan(f.geometry,tol,1000000,false);std::cerr<<std::setprecision(17)<<"SUPPORT "<<plan.reason<<" "<<plan.rmin<<" "<<plan.rmax<<"\n";for(auto e:plan.events)std::cerr<<"EVENT "<<e.radius<<" "<<e.radius_lo<<" "<<e.radius_hi<<" "<<e.coordinate<<" "<<e.coordinate_lo<<" "<<e.coordinate_hi<<" "<<e.reciprocal<<"\n";for(size_t i=0;i<plan.events.size();++i)for(size_t j=0;j<i;++j){auto a=plan.events[i],b=plan.events[j];if(std::abs(a.radius-b.radius)<1e-10){tr::event_detail::Box joined{std::min(a.radius_lo,b.radius_lo),std::max(a.radius_hi,b.radius_hi),std::min(a.coordinate_lo,b.coordinate_lo),std::max(a.coordinate_hi,b.coordinate_hi),a.reciprocal};std::cerr<<"JOIN "<<i<<" "<<j<<" "<<tr::event_detail::prove_physical(joined,f.geometry).kind<<" "<<tr::event_detail::prove_quad(joined,f.geometry).kind<<"\n";}}tr::IntegrationOptions o;o.absolute_tolerance=0;o.relative_tolerance=tol;auto r=tr::integrate<true>(f.geometry,.5,o,plan.completed?&plan:nullptr);std::cout<<std::setprecision(17)<<r.magnification<<" "<<r.reason<<" "<<r.gradient_valid<<" "<<r.converged<<"\n";}}
