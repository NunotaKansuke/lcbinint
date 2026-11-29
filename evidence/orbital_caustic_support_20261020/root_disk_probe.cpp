#include <bits/stdc++.h>
#include "lcbinint/magnification/point_source_magnifier.hpp"
#include "lcbinint/math/polynomial_roots.hpp"
using namespace lcbinint;
int main(){magnification::PointSourceMagnifier point;math::PolynomialRootSolver solver;std::ifstream in("evidence/algebraic_lom_profile_20261019/geometry.txt");double s,q,x,y;long n=0,counts[3]{};auto start=std::chrono::steady_clock::now();while(in>>s>>q>>x>>y){n++;point.binary_mag0_cached(s,q,{x,y});int k=0;for(double r:{.001249456839,.003748370517,.01249456839})counts[k++]+=point.binary_source_disk_is_regular(s,q,{x,y},r);}std::cout<<"real_n "<<n<<" certified "<<counts[0]<<' '<<counts[1]<<' '<<counts[2]<<" seconds "<<std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()<<'\n';
long negatives=0,positives=0;
for(double s:{.3,.7,1.,1.2,2.,3.})for(double q:{1e-4,.01,1.,10.,1e4}){
 const double a=q<1?-s:s,m1=1/(1+std::min(q,1/q)),m2=1-m1;
 for(int k=0;k<17;++k){const auto phase=std::polar(1.,6.283185307179586*(k+.371)/17);const auto roots=solver.solve({m2*a*a,-2*m2*a,1.-phase*a*a,2.*phase*a,-phase});for(auto z:roots.roots){const auto w=z-m1/(std::conj(z)-a)-m2/std::conj(z)-a*m1;for(double r:{1e-4,.01,.1}){SourcePosition source{w.real()+.7*r,w.imag()+.2*r};if(point.binary_source_disk_is_regular(s,q,source,r)){std::cerr<<"FALSE ACCEPT "<<s<<' '<<q<<' '<<r<<'\n';return 1;}negatives++;}}}
 positives+=point.binary_source_disk_is_regular(s,q,{3.,2.},1e-4);
}
std::cout<<"critical_disk_rejections "<<negatives<<" regular_accepts "<<positives<<'\n';if(positives==0)return 2;
}
