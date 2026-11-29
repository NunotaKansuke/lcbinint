#include "lcbinint/magnification/algebraic_boundary/triple/integrator.hpp"
#include <iostream>
namespace tr=lcbinint::algebraic_boundary::triple;
int main(){tr::Geometry p{.1,.15,.15,.2,.08,1.,-.4,.6};auto plan=tr::radial_event_plan(p,1000000,1e-5);for(auto e:plan.events){auto loc=tr::domain_detail::event_disk(e);auto z=tr::regular_support_detail::solve_image(loc.first,{p.X,p.Y},p);auto b=tr::regular_support_detail::image_ball(z,p);std::cout<<z<<" ball "<<bool(b);if(b){int n=0;for(auto e:plan.events){auto q=tr::domain_detail::event_disk(e);n+=std::abs(q.first-b->z)+q.second<b->r;}std::cout<<" "<<b->r<<" events "<<n;}std::cout<<"\n";}}
