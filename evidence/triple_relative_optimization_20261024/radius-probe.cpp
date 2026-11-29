#include "triple/radius_terms.hpp"
#include <iostream>
#include <iomanip>
using namespace lcbinint::algebraic_boundary::triple;
int main(){Geometry p{.1,.15,.15,.2,.08,1.,-.4,.6};double R;std::cout<<std::setprecision(17);while(std::cin>>R){RadiusWorkspace<true> w;bool ok=w.initialize(R,p) && w.refine(5);std::cout<<R<<" "<<ok<<" "<<w.reason; if(ok){auto a=w.result();std::cout<<" "<<a.f0<<" "<<a.fh;for(double x:a.df0)std::cout<<" "<<x;for(double x:a.dfh)std::cout<<" "<<x;}std::cout<<"\n";}}
