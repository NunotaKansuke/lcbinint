#include "lcbinint/magnification/algebraic_boundary/triple/radial_panel.hpp"
#include <iostream>
using namespace lcbinint::algebraic_boundary::triple;
int main(){Geometry p{.08,.18,.25,.2,.08,1.,-.4,.6};for(auto band:{std::array<double,2>{.9,.95},std::array<double,2>{1.0,1.05},std::array<double,2>{.7,.72}}){for(bool fold:{false,true}){RadialPanel<false> ref(p,band[0],band[1],fold,fold,{},nullptr,0,1e-9,false,false,1);ref.refine(7,9);std::cout<<"BAND "<<band[0]<<" "<<fold<<" ref "<<ref.result().fh<<"\n";RadialPanel<true> f(p,band[0],band[1],fold,fold,{},nullptr,0,1e-7,false,false,1,true);for(int l=2;l<=7;++l){if(!f.refine(l,8)){std::cout<<f.reason<<"\n";break;}std::cout<<l<<" "<<f.result().fh<<" delta "<<f.result().fh-ref.result().fh<<" err "<<f.result().angular_error<<"\n";}}}}
