#include "lcbinint/magnification/algebraic_boundary/triple/critical_pair.hpp"
#include <iostream>
#include <cassert>
using namespace lcbinint::algebraic_boundary::triple;
using namespace root_pair_detail;
int main(){long double wide_error=0;__float128 quad_error=0;int count=0;const Geometry p{.1,.15,.15,.2,.08,1.,-.4,.6};for(double R:{.1,.3,.7,.95,1.,1.1,1.5,2.})for(double theta:{-8.,-3.14159,-1.4,-.1,0.,.7,2.,3.4,8.}){const auto a=precise_harmonic_polynomial(precise_harmonics<long double>(R,p),theta),b=scalar_rotate(scalar_coefficients<long double>(R,p),theta);const auto c=precise_harmonic_polynomial(precise_harmonics<__float128>(R,p),theta),d=scalar_rotate(scalar_coefficients<__float128>(R,p),theta);long double scale=0;__float128 qscale=0;for(int k=0;k<7;++k){scale+=std::abs(a[k]);qscale+=fabsq(c[k]);}for(int k=0;k<7;++k){wide_error=std::max(wide_error,std::abs(a[k]-b[k])/scale);quad_error=fmaxq(quad_error,fabsq(c[k]-d[k])/qscale);++count;}}
std::cout<<count<<" wide/quad rotated coefficients max "<<double(wide_error)<<" / "<<double(quad_error)<<'\n';assert(wide_error<5e-17L&&quad_error<1e-30Q);}
