#include <fstream>
#include <iostream>
#include <chrono>
#include "lcbinint/magnification/binary_caustic_radial_tree.hpp"
#include "lcbinint/magnification/binary_caustic_enclosure.hpp"
using namespace lcbinint;
int main(){double s,q,x,y;std::ifstream in("evidence/algebraic_lom_profile_20261019/geometry.txt");const double rho=.0012494568390355699;long n=0,accept=0;double seconds=0;
while(in>>s>>q>>x>>y){SourcePosition source{x,y};double cheap=std::max(magnification::detail::binary_caustic_strip_clearance(s,q,source),magnification::detail::binary_caustic_radial_clearance(s,q,source));if(cheap>3*rho)continue;auto start=std::chrono::steady_clock::now();double lower=magnification::detail::radial_caustic::clearance(s,q,source,3*rho,std::min(.125*rho,.0005*s));seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();n++;accept+=lower>3*rho;}
std::cout<<"queries "<<n<<" accepts "<<accept<<" seconds "<<seconds<<"\n";}
