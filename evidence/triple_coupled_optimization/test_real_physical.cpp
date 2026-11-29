#define LCBININT_TRIPLE_REAL_PHYSICAL_KERNEL
#include "lcbinint/magnification/algebraic_boundary/triple/shape_transport.hpp"
#include <cassert>
#include <iostream>
namespace tr=lcbinint::algebraic_boundary::triple;
int main(){std::size_t count=0;double worst=0;for(int i=0;i<720;++i){tr::Geometry p{.1+.02*std::sin(i*.41),.15,.015+.3*(1+std::sin(i*.27)),.2,.08,1.,-.4,.6};double R=.1+1.8*(i+.5)/720,theta=i*.618;tr::shape_gradient_detail::Ray ray(p,R);tr::shape_gradient_detail::Ray::Core a,b;double ea,eb,curvature;auto x=ray.sample<true,true>(theta,ea,nullptr,&a);auto y=ray.sample<true,true>(theta,eb,&curvature,&b);auto check=[&](double v,double w){double e=std::abs(v-w)/(1+std::abs(w));worst=std::max(worst,e);assert(std::isfinite(v)&&e<2e-13);++count;};check(x.phi,y.phi);check(x.dR,y.dR);check(x.dtheta,y.dtheta);check(ray.angular_slope(theta),y.dtheta);check(ea,eb);for(int j=0;j<8;++j)check(x.dp[j],y.dp[j]);}std::cout<<"PASS "<<count<<" scalar/first-order fields; max scaled difference "<<worst<<'\n';}
