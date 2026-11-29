#include <iostream>
#include <iomanip>
#include "lcbinint/magnification/algebraic_boundary/triple/frame.hpp"
#include "lcbinint/magnification/algebraic_boundary/triple/integrator.hpp"
#include "lcbinint/magnification/algebraic_boundary/triple/regular_support.hpp"
#include "lcbinint/model/triple_lens_geometry.hpp"
#include <iostream>
#include <iomanip>
namespace tr=lcbinint::algebraic_boundary::triple;
int main(){double s,q,q2,sep2,ang,rho,x,y,tol;while(std::cin>>s>>q>>q2>>sep2>>ang>>rho>>x>>y>>tol){auto g=lcbinint::model::make_triple_lens_geometry_vbm(s,q,sep2,ang,q2);std::array<tr::Complex,3> ls;for(int j=0;j<3;++j)ls[j]={g.lens_positions[j].x,g.lens_positions[j].y};auto f=tr::primary_frame<true>(ls,{x,y},rho,g.masses[1],g.masses[2]);tr::PreparedRegularSupport prepared;auto plan=prepared.plan(f.geometry,tol,1000000,false);tr::IntegrationOptions o;o.absolute_tolerance=0;o.relative_tolerance=tol;auto r=tr::integrate<true>(f.geometry,0.,o,plan.completed?&plan:nullptr);std::cout<<std::setprecision(17)<<r.magnification<<" "<<r.reason<<" "<<r.gradient_valid<<" "<<r.converged<<"\n";}}
