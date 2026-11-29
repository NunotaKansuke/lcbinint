#include "lcbinint/magnification/algebraic_boundary/triple/regular_support.hpp"
#include <iostream>
#include <iomanip>
using namespace lcbinint::algebraic_boundary::triple;
int main(){Geometry p{0,0,.03,.2,.08,1,-.4,.6};std::cout<<std::setprecision(17);for(double phi:{.37,1.13,2.}){std::vector<lcbinint::Complex> roots;auto disks=regular_support_detail::cover(p,phi,0,roots);for(int j:{0,3}){auto d=disks.at(j);auto [k,dk]=regular_support_detail::kappa(d.z,p);auto dz=lcbinint::Complex(0,1)*k/dk;auto dw=dz+std::conj(k*dz);auto normal=lcbinint::Complex(0,1)*dw/std::abs(dw);for(double offset:{-.001,.001}){auto center=d.w+p.rho*(1+offset)*normal;std::cout<<center.real()<<' '<<center.imag()<<' '<<p.rho<<'\n';}}}}
