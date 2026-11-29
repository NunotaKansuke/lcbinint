#include <fstream>
#include <iostream>
#include <array>
#include "lcbinint/magnification/point_source_magnifier.hpp"
#include "lcbinint/magnification/binary_caustic_enclosure.hpp"
using namespace lcbinint;
int main(){std::ifstream in("evidence/algebraic_lom_profile_20261019/geometry.txt");double s,q,x,y;const double rho=.0012494568390355699;long count[6]{},accept[6][4]{};magnification::PointSourceMagnifier point;
while(in>>s>>q>>x>>y){SourcePosition source{x,y};const double cheap=std::max(magnification::detail::binary_caustic_strip_clearance(s,q,source),magnification::detail::binary_caustic_radial_clearance(s,q,source));if(cheap>10*rho)continue;auto d=point.binary_safety_diagnostic_cached(s,q,source);int b=d.magnification<1.1?0:d.magnification<2?1:d.magnification<5?2:d.magnification<10?3:d.magnification<30?4:5;count[b]++;int j=0;for(double k:{1.,3.,6.,10.}){accept[b][j++]+=point.binary_source_disk_clearance_cached(s,q,source,k*rho)>k*rho;}}
for(int b=0;b<6;++b){std::cout<<b<<" n "<<count[b];for(auto n:accept[b])std::cout<<" "<<n;std::cout<<"\n";}}
