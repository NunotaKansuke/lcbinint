#include "lens_coefficients.hpp"
#include "lcbinint/magnification/algebraic_boundary/triple/radial_polynomial.hpp"
#include <iostream>
#include <chrono>
using namespace lcbinint::algebraic_boundary::triple;using Clock=std::chrono::steady_clock;
template<class T> void run(){Geometry p{.1,.15,.15,.2,.08,1.,-.4,.6};auto a=Clock::now();point_polynomial_detail::LensCache<T> lens(p);auto b=Clock::now();double querytime=0,directtime=0;int checks=0;volatile double sink=0;
 for(int i=0;i<100;++i){p.X=.1+.001*i;p.Y=.15-.0005*i;p.rho=.02+.001*i;auto c=Clock::now();auto cache=lens.query(p);for(auto& poly:cache.coefficients)for(int k=0;k<=poly.degree;++k)sink+=double(poly.c[k].value+poly.c[k].error);auto d=Clock::now();point_polynomial_detail::Cache<T> direct(p);for(auto& poly:direct.coefficients)for(int k=0;k<=poly.degree;++k)sink+=double(poly.c[k].value+poly.c[k].error);auto e=Clock::now();querytime+=std::chrono::duration<double>(d-c).count();directtime+=std::chrono::duration<double>(e-d).count();double r=.6+.01*i;auto q=cache.at(r);using I=interval_detail::Interval<__float128>;auto exact=boundary_from_radius(I(r),p).coefficients;for(int k=0;k<7;++k){auto v=q.c[k].interval();if(!(__float128(v.lo)<=exact[k].lo && exact[k].hi<=__float128(v.hi)))throw std::logic_error("coefficient enclosure");++checks;sink+=double(q.c[k].value);}}
 std::cout<<sizeof(T)<<" lens="<<std::chrono::duration<double>(b-a).count()<<" query100="<<querytime<<" direct100="<<directtime<<" checks="<<checks<<" sink="<<sink<<"\n";
}
int main(){run<double>();run<long double>();}
