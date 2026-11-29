#include "lcbinint/magnification/algebraic_boundary/triple/shape_transport.hpp"
#include "lcbinint/magnification/algebraic_boundary/triple/frame.hpp"
#include "lcbinint/model/triple_lens_geometry.hpp"
#include <iostream>
namespace tr=lcbinint::algebraic_boundary::triple;
int main(){double s,q,q2,sep2,ang,rho,x,y,tol;while(std::cin>>s>>q>>q2>>sep2>>ang>>rho>>x>>y>>tol){auto g=lcbinint::model::make_triple_lens_geometry_vbm(s,q,sep2,ang,q2);std::array<tr::Complex,3> ls;for(int j=0;j<3;++j)ls[j]={g.lens_positions[j].x,g.lens_positions[j].y};auto p=tr::primary_frame<true>(ls,{x,y},rho,g.masses[1],g.masses[2]).geometry;double r=.50535412764128185;auto t=tr::angular_topology(r,p);tr::shape_gradient_detail::Ray ray(p,r);tr::ShapeGradientResult w;for(auto a:t.arcs){for(double theta:{a.lo,a.hi}){tr::shape_gradient_detail::Endpoint e;bool ok=tr::shape_gradient_detail::spatial_endpoint(ray,r,p,theta,a.hi-a.lo,e,w);std::cout<<ok<<" "<<e.wide<<" "<<e.theta<<" "<<e.slope<<"\n";}}break;}}
