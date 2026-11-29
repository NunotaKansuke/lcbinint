#include "lcbinint/magnification/algebraic_boundary/triple/uniform_hermite_transport.hpp"
#include <cassert>
#include <iostream>
using namespace lcbinint::algebraic_boundary::triple;
int main(){Geometry p{.1,.15,.15,.2,.08,1.,-.4,.6};double worst=0;int count=0;
for(double radius:{.75,.89,.9,1.1,1.3}){const auto topology=angular_topology(radius,p);if(!topology.completed)continue;for(const auto& arc:topology.arcs)for(double theta:{arc.lo,arc.hi}){fused_detail::Mixed R(radius);R.r=.13;for(int j=0;j<8;++j){R.p[j]=.01*(j+1);R.rp[j]=-.004*(j+1);}const auto f=fused_detail::Ray<double>(radius,p).sample(theta);if(std::abs(f.t)<1e-5)continue;const auto result=fused_detail::uniform_endpoint_transport(f,R,theta);
for(int j=0;j<8;++j){const auto solve=[&](double d){auto q=p;double* fields[]={&q.X,&q.Y,&q.rho,&q.m1,&q.m2,&q.a,&q.bx,&q.by};*fields[j]+=d;const double r=radius+d*R.p[j],rx=R.r+d*R.rp[j];const fused_detail::Ray<double> ray(r,q);double a=theta;for(int n=0;n<12;++n){const auto v=ray.sample<false>(a);const double step=v.phi/v.t;a-=step;if(std::abs(step)<1e-14)break;}const auto v=ray.sample<false>(a);return std::array<double,2>{a,-v.r/v.t*rx};};const double h=2e-6;const auto hi=solve(h),lo=solve(-h);for(int k=0;k<2;++k){const double fd=(hi[k]-lo[k])/(2*h),actual=k?result.rp[j]:result.p[j];const double e=std::abs(actual-fd)/(1+std::abs(fd));worst=std::max(worst,e);++count;}}}}
std::cout<<count<<" components max "<<worst<<'\n';assert(count>0&&worst<2e-6);}
